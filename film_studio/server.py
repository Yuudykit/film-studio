"""aiohttp REST and Server-Sent Events (SSE) server for Film Studio."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
from pathlib import Path
from typing import Any

from aiohttp import web

from . import __version__
from .config import StudioConfig, save_vlm_config
from .director_copilot import DirectorCopilotRuntime, build_director_context_block
from .engine import PipelineEngine
from .events import EventBus
from .image_studio import ImageStudioRuntime
from .library_store import LibraryStore
from .models import (
    AnchorMode,
    CheckpointRecord,
    DeliveryTarget,
    IntentSpec,
    Phase,
    ProjectStatus,
    RunMode,
    STAGE_ORDER,
    Stage,
    StudioEvent,
    WorkflowMode,
    align_h3_frames,
)
from .resources import ResourceError, ResourceOrchestrator
from .routes_studios import decode_data_url_image, register_studio_routes
from .store import ProjectNotFoundError, ProjectStore, ProjectValidationError
from .vlm_client import VLMClient

logger = logging.getLogger(__name__)
WEB_DIR = Path(__file__).resolve().parent / "web"
ALLOWED_PROJECT_FILE_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".mp4",
    ".srt",
    ".md",
    ".json",
}

CONFIG_KEY = web.AppKey("config", StudioConfig)
STORE_KEY = web.AppKey("store", ProjectStore)
RESOURCES_KEY = web.AppKey("resources", ResourceOrchestrator)
ENGINE_KEY = web.AppKey("engine", PipelineEngine)
EVENT_BUS_KEY = web.AppKey("event_bus", EventBus)


def _json_response(payload: Any, status: int = 200) -> web.Response:
    return web.Response(
        status=status,
        text=json.dumps(payload, ensure_ascii=False),
        content_type="application/json",
        charset="utf-8",
    )


def _format_sse(event_id: int | str, event_type: str, data: Any) -> bytes:
    body = json.dumps(data, ensure_ascii=False)
    msg = f"id: {event_id}\nevent: {event_type}\ndata: {body}\n\n"
    return msg.encode("utf-8")


def _parse_after_id(request: web.Request) -> int:
    raw = request.query.get("after") or request.headers.get("Last-Event-ID") or "0"
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def _mask_vlm_payload(config: StudioConfig) -> dict[str, Any]:
    rv = config.resolved_vlm()
    presets_masked: dict[str, dict[str, Any]] = {}
    for name, raw_p in config.vlm.presets.items():
        p_copy = dict(raw_p)
        raw_key = str(p_copy.get("api_key") or "").strip()
        env_name = str(p_copy.get("api_key_env") or "").strip()
        p_copy["has_api_key"] = bool(raw_key or (env_name and os.environ.get(env_name, "").strip()))
        p_copy["api_key"] = ""
        presets_masked[name] = p_copy
    return {
        "active_preset": config.vlm.active_preset,
        "mode": rv.mode,
        "base_url": rv.base_url,
        "model": rv.model,
        "has_api_key": bool(rv.api_key),
        "supports_vision": rv.supports_vision,
        "response_format_mode": rv.response_format_mode,
        "enable_thinking": rv.enable_thinking,
        "reasoning_budget": rv.reasoning_budget,
        "temperature": rv.temperature,
        "use_system_proxy": rv.use_system_proxy,
        "short_film_direct_plan": config.vlm.short_film_direct_plan,
        "max_direct_clip_sec": config.vlm.max_direct_clip_sec,
        "enable_director_memory": config.vlm.enable_director_memory,
        "enable_keyframe_qa": config.vlm.enable_keyframe_qa,
        "enable_tail_continuity": config.vlm.enable_tail_continuity,
        "enable_clip_qa": config.vlm.enable_clip_qa,
        "max_clip_retries": config.vlm.max_clip_retries,
        "enable_image_studio_qa": config.vlm.enable_image_studio_qa,
        "presets": presets_masked,
    }


def create_app(
    *,
    config: StudioConfig,
    store: ProjectStore,
    resources: ResourceOrchestrator,
    engine: PipelineEngine,
    event_bus: EventBus,
    image_backends: Any | None = None,
    video_backends: Any | None = None,
    vlm_client: Any | None = None,
    library_store: LibraryStore | None = None,
    image_studio: ImageStudioRuntime | None = None,
) -> web.Application:
    """Build the configured aiohttp web.Application."""
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app[CONFIG_KEY] = config
    app[STORE_KEY] = store
    app[RESOURCES_KEY] = resources
    app[ENGINE_KEY] = engine
    app[EVENT_BUS_KEY] = event_bus
    active_vlm_client = vlm_client or VLMClient(config)
    studio_root = store.projects_dir.parent
    active_library = library_store or LibraryStore(studio_root / "library")
    active_image_studio = image_studio or ImageStudioRuntime(
        studio_dir=studio_root / "image_studio",
        resources=resources,
        image_backends=image_backends,
        vlm=active_vlm_client,
        config=config,
    )
    copilot = DirectorCopilotRuntime(
        store=store,
        resources=resources,
        vlm=active_vlm_client,
        config=config,
    )

    async def static_file_handler(request: web.Request) -> web.StreamResponse:
        filename = Path(request.match_info["filename"]).name
        target = (WEB_DIR / filename).resolve()
        if not target.is_relative_to(WEB_DIR.resolve()) or not target.is_file():
            return _json_response({"error": "Static asset not found"}, status=404)
        return web.FileResponse(target, headers={"Cache-Control": "no-store"})

    async def backends_handler(request: web.Request) -> web.Response:
        return _json_response(
            {
                "image": image_backends.describe() if image_backends else {},
                "video": video_backends.describe() if video_backends else {},
            }
        )

    async def get_vlm_handler(request: web.Request) -> web.Response:
        return _json_response(_mask_vlm_payload(config))

    async def update_vlm_handler(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return _json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return _json_response({"error": "JSON body must be an object"}, status=400)

        if "short_film_direct_plan" in body:
            config.vlm.short_film_direct_plan = bool(body["short_film_direct_plan"])
        if "enable_director_memory" in body:
            config.vlm.enable_director_memory = bool(body["enable_director_memory"])
        if "enable_keyframe_qa" in body:
            config.vlm.enable_keyframe_qa = bool(body["enable_keyframe_qa"])
        if "enable_tail_continuity" in body:
            config.vlm.enable_tail_continuity = bool(body["enable_tail_continuity"])
        if "enable_clip_qa" in body:
            config.vlm.enable_clip_qa = bool(body["enable_clip_qa"])
        if "max_clip_retries" in body:
            raw_retries = body["max_clip_retries"]
            if isinstance(raw_retries, bool):
                return _json_response({"error": "Invalid max_clip_retries"}, status=400)
            try:
                config.vlm.max_clip_retries = max(0, min(2, int(raw_retries)))
            except (TypeError, ValueError):
                return _json_response({"error": "Invalid max_clip_retries"}, status=400)
        if "enable_image_studio_qa" in body:
            config.vlm.enable_image_studio_qa = bool(body["enable_image_studio_qa"])
        if "max_direct_clip_sec" in body:
            try:
                config.vlm.max_direct_clip_sec = max(5.0, min(15.0, float(body["max_direct_clip_sec"])))
            except (TypeError, ValueError):
                return _json_response({"error": "Invalid max_direct_clip_sec"}, status=400)

        preset_name = str(body.get("active_preset", config.vlm.active_preset) or "").strip()
        if preset_name:
            config.vlm.active_preset = preset_name
            preset = dict(config.vlm.presets.get(preset_name, {}))
            if "mode" in body and body["mode"] in ("local", "remote"):
                preset["mode"] = body["mode"]
            elif "mode" not in preset:
                preset["mode"] = "remote" if preset_name != "local" else "local"
            for str_key in ("base_url", "model", "response_format_mode"):
                if str_key in body and str(body[str_key]).strip():
                    preset[str_key] = str(body[str_key]).strip()
            new_key = str(body.get("api_key") or "").strip()
            if new_key:
                preset["api_key"] = new_key
            elif body.get("clear_api_key"):
                preset["api_key"] = ""
            if "supports_vision" in body:
                preset["supports_vision"] = bool(body["supports_vision"])
            if "enable_thinking" in body:
                preset["enable_thinking"] = bool(body["enable_thinking"])
            if "reasoning_budget" in body:
                preset["reasoning_budget"] = max(0, int(body["reasoning_budget"]))
            if "temperature" in body:
                preset["temperature"] = None if body["temperature"] is None else float(body["temperature"])
            if "use_system_proxy" in body:
                preset["use_system_proxy"] = bool(body["use_system_proxy"])
            config.vlm.presets[preset_name] = preset
            config.vlm.mode = "remote" if preset.get("mode") == "remote" else "local"
        else:
            if "mode" in body and body["mode"] in ("local", "remote"):
                config.vlm.mode = body["mode"]
            if "base_url" in body and str(body["base_url"]).strip():
                config.vlm.base_url = str(body["base_url"]).strip()
            if "model" in body and str(body["model"]).strip():
                config.vlm.model = str(body["model"]).strip()
            if str(body.get("api_key") or "").strip():
                config.vlm.api_key = str(body["api_key"]).strip()
            if "supports_vision" in body:
                config.vlm.supports_vision = bool(body["supports_vision"])
            if "response_format_mode" in body:
                config.vlm.response_format_mode = body["response_format_mode"]
            if "enable_thinking" in body:
                config.vlm.enable_thinking = bool(body["enable_thinking"])
            if "reasoning_budget" in body:
                config.vlm.default_reasoning_budget = max(0, int(body["reasoning_budget"]))
            if "temperature" in body:
                config.vlm.temperature = None if body["temperature"] is None else float(body["temperature"])

        if config.resolved_vlm().mode == "remote":
            await asyncio.to_thread(resources.stop_vlm)
        await asyncio.to_thread(save_vlm_config, config)
        return _json_response(_mask_vlm_payload(config))

    async def test_vlm_handler(request: web.Request) -> web.Response:
        try:
            await asyncio.to_thread(resources.ensure_vlm_phase, "text")
            res = await asyncio.to_thread(active_vlm_client.test_connection)
            return _json_response(res)
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)}, status=502)

    async def index_handler(request: web.Request) -> web.Response:
        index_path = WEB_DIR / "index.html"
        if not index_path.is_file():
            return web.Response(text="Film Studio Milestone 1 API Ready", content_type="text/plain")
        return web.Response(
            text=index_path.read_text(encoding="utf-8"),
            content_type="text/html",
            charset="utf-8",
            headers={"Cache-Control": "no-store"},
        )

    async def health_handler(request: web.Request) -> web.Response:
        return _json_response(
            {
                "status": "ok",
                "version": __version__,
                "milestone": 1,
            }
        )

    async def resources_status_handler(request: web.Request) -> web.Response:
        snap = await asyncio.to_thread(resources.snapshot)
        return _json_response(snap.model_dump())

    async def resources_phase_handler(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return _json_response({"error": "Invalid JSON body"}, status=400)

        phase = str(body.get("phase", "")).strip().lower()
        try:
            if phase == "vlm_vision":
                snap = await asyncio.to_thread(resources.ensure_vlm_phase, "vision")
            elif phase == "vlm_text":
                snap = await asyncio.to_thread(resources.ensure_vlm_phase, "text")
            elif phase == "comfy_image":
                snap = await asyncio.to_thread(resources.ensure_comfy_phase, "image")
            elif phase == "comfy_video":
                snap = await asyncio.to_thread(resources.ensure_comfy_phase, "video")
            elif phase == "cpu":
                snap = await asyncio.to_thread(resources.ensure_cpu_phase)
            else:
                return _json_response(
                    {"error": f"Unknown phase '{phase}'. Expected vlm_vision|vlm_text|comfy_image|comfy_video|cpu."},
                    status=400,
                )
        except ResourceError as exc:
            return _json_response({"error": str(exc)}, status=503)
        return _json_response(snap.model_dump())

    async def list_projects_handler(request: web.Request) -> web.Response:
        states = await asyncio.to_thread(store.list_projects)
        return _json_response({"projects": [s.model_dump() for s in states]})

    async def create_project_handler(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return _json_response({"error": "Invalid JSON body"}, status=400)

        user_prompt = str(body.get("user_prompt", "")).strip()
        title = str(body.get("title", "")).strip()
        raw_mode = str(body.get("run_mode", RunMode.INTERACTIVE.value)).strip()
        raw_wf_mode = str(body.get("workflow_mode", WorkflowMode.STANDARD.value)).strip()
        raw_delivery = str(body.get("delivery_target", DeliveryTarget.VIDEO.value)).strip()
        project_id = body.get("project_id")
        if project_id is not None:
            project_id = str(project_id).strip()

        try:
            run_mode = RunMode(raw_mode)
        except ValueError:
            return _json_response({"error": f"Invalid run_mode '{raw_mode}'"}, status=400)
        try:
            workflow_mode = WorkflowMode(raw_wf_mode)
        except ValueError:
            return _json_response({"error": f"Invalid workflow_mode '{raw_wf_mode}'"}, status=400)
        try:
            delivery_target = DeliveryTarget(raw_delivery)
        except ValueError:
            return _json_response({"error": f"Invalid delivery_target '{raw_delivery}'"}, status=400)

        try:
            state = await asyncio.to_thread(
                store.create_project,
                user_prompt=user_prompt,
                title=title,
                run_mode=run_mode,
                workflow_mode=workflow_mode,
                delivery_target=delivery_target,
                project_id=project_id,
            )
            lib_ids = [str(x).strip() for x in (body.get("library_asset_ids") or []) if str(x).strip()]
            for aid in lib_ids[:9]:
                src_path = await asyncio.to_thread(active_library.resolve_file, aid)
                await asyncio.to_thread(store.add_uploaded_ref, state.project_id, src_path)
            ref_images = body.get("ref_images") or []
            if isinstance(ref_images, list) and ref_images:
                await asyncio.to_thread(_save_base64_uploads, store, state.project_id, ref_images)
        except FileNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        except (ProjectValidationError, ValueError) as exc:
            return _json_response({"error": str(exc)}, status=400)
        return _json_response(state.model_dump(), status=201)

    async def upload_refs_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        try:
            await asyncio.to_thread(store.load_state, project_id)
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)

        try:
            body = await request.json()
            items = body.get("images") or []
            if not isinstance(items, list):
                return _json_response({"error": "images must be a list"}, status=400)
            saved = await asyncio.to_thread(_save_base64_uploads, store, project_id, items)
        except ValueError as exc:
            return _json_response({"error": str(exc)}, status=400)
        return _json_response({"uploaded": [p.name for p in saved]}, status=201)

    async def update_intent_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        try:
            await asyncio.to_thread(store.load_state, project_id)
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)

        try:
            body = await request.json()
            existing = await asyncio.to_thread(store.load_intent, project_id)
            merged = existing.model_dump() if existing else {}
            if isinstance(body, dict) and isinstance(body.get("constraints"), dict):
                merged_constraints = dict(merged.get("constraints") or {})
                merged_constraints.update(body["constraints"])
                body = {**body, "constraints": merged_constraints}
            merged.update(body)
            updated = IntentSpec.model_validate(merged)
            await asyncio.to_thread(store.save_intent, project_id, updated)
            await asyncio.to_thread(
                store.record_event,
                project_id,
                "intent.updated",
                {"title": updated.title, "aspect_ratio": updated.aspect_ratio},
            )
        except Exception as exc:
            return _json_response({"error": f"Invalid IntentSpec payload: {exc}"}, status=400)
        return _json_response(updated.model_dump())

    async def get_artifacts_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        try:
            await asyncio.to_thread(store.load_state, project_id)
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)

        def _gather() -> dict[str, Any]:
            intent = store.load_intent(project_id)
            dag = store.load_task_dag(project_id)
            bible = store.load_asset_bible(project_id)
            script = store.load_script(project_id)
            sb = store.load_storyboard(project_id)
            sb_md = store.load_storyboard_markdown(project_id)
            refs = store.list_uploaded_refs(project_id)
            dmem = store.load_director_memory(project_id)
            return {
                "intent_spec": intent.model_dump() if intent else None,
                "task_dag": dag.model_dump() if dag else None,
                "asset_bible": bible.model_dump() if bible else None,
                "script_md": script,
                "storyboard": sb.model_dump() if sb else None,
                "storyboard_md": sb_md,
                "uploaded_refs": [p.name for p in refs],
                "director_memory": dmem.model_dump(),
            }

        data = await asyncio.to_thread(_gather)
        return _json_response(data)

    async def plan_storyboard_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        try:
            await asyncio.to_thread(store.load_state, project_id)
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)

        if not engine.tools.has("split_storyboard_shots"):
            return _json_response({"error": "split_storyboard_shots tool not registered"}, status=501)

        def _run_split() -> dict[str, Any]:
            res = engine.tools.invoke(
                "split_storyboard_shots",
                {"project_id": project_id},
                allowed_phase=Phase.PHASE_C,
                project_store=store,
                project_id=project_id,
                stage=Stage.PHASE_C_SCRIPT_SHOTS,
                thought="Manual/API storyboard split trigger.",
            )
            if not res.ok:
                raise RuntimeError(res.error or "split_storyboard_shots failed")
            return res.output

        try:
            out = await asyncio.to_thread(_run_split)
        except Exception as exc:
            return _json_response({"error": str(exc)}, status=500)
        return _json_response(out)

    async def get_project_file_handler(request: web.Request) -> web.StreamResponse:
        project_id = request.match_info["project_id"]
        rel_path = request.match_info["rel_path"].lstrip("/\\")
        try:
            pdir = await asyncio.to_thread(store.project_dir, project_id)
            if not (pdir / "project_state.json").is_file():
                raise ProjectNotFoundError(f"Project '{project_id}' not found.")
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)

        target = (pdir / rel_path).resolve()
        if not target.is_relative_to(pdir) or target == pdir:
            return _json_response({"error": "Invalid file path"}, status=400)
        if target.suffix.lower() not in ALLOWED_PROJECT_FILE_SUFFIXES:
            return _json_response({"error": "File type not allowed"}, status=403)
        if not target.is_file():
            return _json_response({"error": "File not found"}, status=404)
        return web.FileResponse(target)

    async def reroll_asset_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        try:
            await asyncio.to_thread(store.load_state, project_id)
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)

        if engine.is_running(project_id):
            return _json_response({"error": "Cannot reroll while project is running."}, status=409)

        try:
            body = await request.json()
        except Exception:
            return _json_response({"error": "Invalid JSON body"}, status=400)

        kind = str(body.get("kind", "")).strip().lower()
        if kind == "character":
            tool_name = "generate_character_assets"
            aid = str(body.get("asset_id", "")).strip()
            args: dict[str, Any] = {"project_id": project_id, "force": True}
            if aid:
                args["asset_ids"] = [aid]
            stage = Stage.PHASE_B_ASSETS
        elif kind == "scene":
            tool_name = "generate_scene_assets"
            aid = str(body.get("asset_id", "")).strip()
            args = {"project_id": project_id, "force": True}
            if aid:
                args["asset_ids"] = [aid]
            stage = Stage.PHASE_B_ASSETS
        elif kind == "prop":
            tool_name = "generate_prop_assets"
            aid = str(body.get("asset_id", "")).strip()
            args = {"project_id": project_id, "force": True}
            if aid:
                args["asset_ids"] = [aid]
            stage = Stage.PHASE_B_ASSETS
        elif kind == "keyframe":
            tool_name = "compose_shot_keyframe"
            sid = body.get("shot_id")
            args = {"project_id": project_id, "force": True}
            if sid is not None:
                args["shot_ids"] = [int(sid)]
            stage = Stage.PHASE_B_KEYFRAMES
        else:
            return _json_response(
                {"error": "Invalid kind. Expected 'character', 'scene', 'prop', or 'keyframe'."},
                status=400,
            )

        if not engine.tools.has(tool_name):
            return _json_response({"error": f"Tool '{tool_name}' not registered"}, status=501)

        def _exec() -> dict[str, Any]:
            res = engine.tools.invoke(
                tool_name,
                args,
                allowed_phase=Phase.PHASE_B,
                project_store=store,
                project_id=project_id,
                stage=stage,
                thought=f"Manual reroll ({kind})",
            )
            if not res.ok:
                raise RuntimeError(res.error or f"{tool_name} failed")
            return res.output

        try:
            out = await asyncio.to_thread(_exec)
        except Exception as exc:
            return _json_response({"error": str(exc)}, status=500)
        return _json_response(out)

    async def reroll_shot_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        try:
            shot_id = int(request.match_info["shot_id"])
            await asyncio.to_thread(store.load_state, project_id)
        except ValueError:
            return _json_response({"error": "Invalid shot_id"}, status=400)
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)

        if engine.is_running(project_id):
            return _json_response({"error": "Cannot reroll shot while project is running."}, status=409)
        if not engine.tools.has("render_h3_shot"):
            return _json_response({"error": "render_h3_shot tool not registered"}, status=501)

        try:
            body = await request.json() if request.can_read_body else {}
        except Exception:
            body = {}
        reassemble = bool(body.get("reassemble", True))
        reason = str(body.get("reason", "Director single-shot reroll")).strip()

        def _exec() -> dict[str, Any]:
            store.invalidate_shot(project_id, shot_id, reason=reason)
            r_res = engine.tools.invoke(
                "render_h3_shot",
                {"project_id": project_id, "shot_ids": [shot_id], "force": True},
                allowed_phase=Phase.PHASE_D,
                project_store=store,
                project_id=project_id,
                stage=Stage.PHASE_D_RENDER,
                thought=f"Single-shot reroll for shot #{shot_id}",
            )
            if not r_res.ok:
                raise RuntimeError(r_res.error or "render_h3_shot failed")
            out: dict[str, Any] = {"render": r_res.output}

            final_exists = (store.project_dir(project_id) / "final" / "final_merged.mp4").is_file()
            if reassemble and final_exists and engine.tools.has("assemble_final_film"):
                a_res = engine.tools.invoke(
                    "assemble_final_film",
                    {"project_id": project_id},
                    allowed_phase=Phase.PHASE_E,
                    project_store=store,
                    project_id=project_id,
                    stage=Stage.PHASE_E_ASSEMBLE,
                    thought=f"Re-assemble final film after shot #{shot_id} reroll",
                )
                if not a_res.ok:
                    raise RuntimeError(a_res.error or "assemble_final_film failed")
                out["assemble"] = a_res.output
            return out

        try:
            out = await asyncio.to_thread(_exec)
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            return _json_response({"error": str(exc)}, status=500)
        return _json_response(out)

    async def assemble_project_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        try:
            await asyncio.to_thread(store.load_state, project_id)
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)

        if engine.is_running(project_id):
            return _json_response({"error": "Cannot assemble while project is running."}, status=409)
        if not engine.tools.has("assemble_final_film"):
            return _json_response({"error": "assemble_final_film tool not registered"}, status=501)

        try:
            body = await request.json() if request.can_read_body else {}
        except Exception:
            body = {}
        enable_loudnorm = bool(body.get("enable_loudnorm", True))

        def _exec() -> dict[str, Any]:
            res = engine.tools.invoke(
                "assemble_final_film",
                {"project_id": project_id, "enable_loudnorm": enable_loudnorm},
                allowed_phase=Phase.PHASE_E,
                project_store=store,
                project_id=project_id,
                stage=Stage.PHASE_E_ASSEMBLE,
                thought="Manual/API final film assembly",
            )
            if not res.ok:
                raise RuntimeError(res.error or "assemble_final_film failed")
            return res.output

        try:
            out = await asyncio.to_thread(_exec)
        except Exception as exc:
            return _json_response({"error": str(exc)}, status=500)
        return _json_response(out)

    async def get_project_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        try:
            state = await asyncio.to_thread(store.load_state, project_id)
            artifacts = await asyncio.to_thread(store.artifact_summary, project_id)
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)

        payload = state.model_dump()
        payload["artifacts"] = artifacts
        payload["is_running"] = engine.is_running(project_id)
        return _json_response(payload)

    async def delete_project_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        if engine.is_running(project_id):
            return _json_response({"error": "Cannot delete while project is running."}, status=409)
        try:
            await asyncio.to_thread(store.delete_project, project_id)
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        return _json_response({"deleted": project_id})

    async def update_script_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        if engine.is_running(project_id):
            return _json_response({"error": "Cannot edit script while project is running."}, status=409)
        try:
            await asyncio.to_thread(store.load_state, project_id)
            body = await request.json()
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        except Exception:
            return _json_response({"error": "Invalid JSON body"}, status=400)

        script_md = str(body.get("script_md", ""))
        await asyncio.to_thread(store.save_script, project_id, script_md)
        await asyncio.to_thread(
            store.record_event,
            project_id,
            "script.updated",
            {"script_chars": len(script_md)},
        )
        return _json_response({"script_chars": len(script_md)})

    async def update_asset_bible_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        if engine.is_running(project_id):
            return _json_response({"error": "Cannot edit asset bible while project is running."}, status=409)
        try:
            await asyncio.to_thread(store.load_state, project_id)
            body = await request.json()
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        except Exception:
            return _json_response({"error": "Invalid JSON body"}, status=400)

        kind = str(body.get("kind", "")).strip().lower()
        asset_id = str(body.get("asset_id", "")).strip()

        def _update_bible() -> dict[str, Any]:
            bible = store.load_asset_bible(project_id)
            if bible is None:
                raise FileNotFoundError("asset_bible.json does not exist yet.")
            if kind == "character":
                items = bible.characters
            elif kind == "scene":
                items = bible.scenes
            elif kind == "prop":
                items = bible.props
            else:
                items = []
            target = next((a for a in items if a.asset_id == asset_id), None)
            if target is None:
                raise KeyError(f"Asset '{kind}:{asset_id}' not found.")
            if "generation_prompt" in body:
                target.generation_prompt = str(body["generation_prompt"]).strip()
            if kind in ("character", "prop") and "description" in body:
                target.description = str(body["description"]).strip()
            if kind == "prop" and "owner_or_scene" in body:
                target.owner_or_scene = str(body["owner_or_scene"]).strip()
            if kind == "scene":
                if "location_desc" in body:
                    target.location_desc = str(body["location_desc"]).strip()
                if "lighting_time" in body:
                    target.lighting_time = str(body["lighting_time"]).strip()
            store.save_asset_bible(project_id, bible)
            store.record_event(project_id, "asset_bible.updated", {"kind": kind, "asset_id": asset_id})
            return target.model_dump()

        try:
            updated = await asyncio.to_thread(_update_bible)
        except FileNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        except KeyError as exc:
            return _json_response({"error": str(exc)}, status=404)
        return _json_response(updated)

    async def inspect_asset_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        if engine.is_running(project_id):
            return _json_response({"error": "Cannot inspect asset while project is running."}, status=409)
        try:
            await asyncio.to_thread(store.load_state, project_id)
            body = await request.json() if request.can_read_body else {}
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}

        aid = str(body.get("asset_id") or "").strip() or None

        def _exec_inspect() -> dict[str, Any]:
            if engine.tools.has("inspect_visual_asset"):
                args: dict[str, Any] = {"project_id": project_id}
                if aid:
                    args["asset_id"] = aid
                res = engine.tools.invoke(
                    "inspect_visual_asset",
                    args,
                    allowed_phase=Phase.PHASE_C,
                    project_store=store,
                    project_id=project_id,
                    stage=Stage.PHASE_C_ASSET_QA,
                    thought=f"Manual director visual QA for {aid or 'all assets'}",
                )
                if not res.ok:
                    raise RuntimeError(res.error or "inspect_visual_asset failed")
                return res.output
            from .backends.base import ImageBackendRegistry
            from .phase_bc import PhaseBCRuntime

            rt = PhaseBCRuntime(
                store=store,
                resources=resources,
                image_backends=image_backends or ImageBackendRegistry(),
                vlm=active_vlm_client,
                config=config,
            )
            return rt.inspect_visual_asset(project_id, asset_id=aid)

        try:
            out = await asyncio.to_thread(_exec_inspect)
        except FileNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        except ValueError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            return _json_response({"error": f"Asset visual QA failed: {exc}"}, status=502)
        return _json_response(out)

    async def inspect_shot_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        if engine.is_running(project_id):
            return _json_response({"error": "Cannot inspect shot while project is running."}, status=409)
        try:
            shot_id = int(request.match_info["shot_id"])
            await asyncio.to_thread(store.load_state, project_id)
            body = await request.json() if request.can_read_body else {}
        except ValueError:
            return _json_response({"error": "Invalid shot_id"}, status=400)
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}

        target_mode = str(body.get("target") or "auto").strip().lower()

        def _exec_shot_inspect() -> dict[str, Any]:
            sb = store.load_storyboard(project_id)
            if sb is None:
                raise FileNotFoundError("shots.json not found.")
            sh = next((s for s in sb.shots if s.shot_id == shot_id), None)
            if sh is None:
                raise KeyError(f"Shot #{shot_id} not found.")

            has_clip = bool(sh.clip_path and Path(sh.clip_path).is_file())
            has_kf = bool(sh.keyframe_path and Path(sh.keyframe_path).is_file())
            inspect_clip = (target_mode == "clip") or (target_mode == "auto" and has_clip)
            if inspect_clip and (has_clip or (sh.last_frame_path and Path(sh.last_frame_path).is_file())):
                if engine.tools.has("inspect_rendered_clip"):
                    res = engine.tools.invoke(
                        "inspect_rendered_clip",
                        {"project_id": project_id, "shot_id": shot_id},
                        allowed_phase=Phase.PHASE_D,
                        project_store=store,
                        project_id=project_id,
                        stage=Stage.PHASE_D_RENDER,
                        thought=f"Manual director clip QA for shot #{shot_id}",
                    )
                    if not res.ok:
                        raise RuntimeError(res.error or "inspect_rendered_clip failed")
                    return res.output
                from .backends.base import VideoBackendRegistry
                from .phase_de import PhaseDERuntime

                rt_de = PhaseDERuntime(
                    store=store,
                    resources=resources,
                    video_backends=video_backends or VideoBackendRegistry(),
                    config=config,
                    vlm_client=active_vlm_client,
                )
                return rt_de.inspect_rendered_clip(project_id, shot_id)

            if has_kf:
                if engine.tools.has("inspect_shot_keyframe"):
                    res = engine.tools.invoke(
                        "inspect_shot_keyframe",
                        {"project_id": project_id, "shot_id": shot_id},
                        allowed_phase=Phase.PHASE_C,
                        project_store=store,
                        project_id=project_id,
                        stage=Stage.PHASE_C_ASSET_QA,
                        thought=f"Manual director keyframe QA for shot #{shot_id}",
                    )
                    if not res.ok:
                        raise RuntimeError(res.error or "inspect_shot_keyframe failed")
                    return res.output
                from .backends.base import ImageBackendRegistry
                from .phase_bc import PhaseBCRuntime

                rt_bc = PhaseBCRuntime(
                    store=store,
                    resources=resources,
                    image_backends=image_backends or ImageBackendRegistry(),
                    vlm=active_vlm_client,
                    config=config,
                )
                return rt_bc.inspect_shot_keyframe(project_id, shot_id)

            raise FileNotFoundError(f"Shot #{shot_id} has neither keyframe image nor rendered clip yet.")

        try:
            out = await asyncio.to_thread(_exec_shot_inspect)
        except (FileNotFoundError, KeyError) as exc:
            return _json_response({"error": str(exc)}, status=404)
        except ValueError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            return _json_response({"error": f"Shot visual QA failed: {exc}"}, status=502)
        return _json_response(out)

    def _apply_shot_fields(target: Any, payload: dict[str, Any], *, max_dur: float = 10.0) -> None:
        for txt_key in (
            "shot_title_zh",
            "start_state_zh",
            "action_zh",
            "end_state_zh",
            "camera_and_audio_zh",
            "dialogue",
            "h3_prompt",
            "keyframe_prompt",
        ):
            if txt_key in payload:
                setattr(target, txt_key, str(payload[txt_key]).strip())
        if "anchor_mode" in payload:
            target.anchor_mode = AnchorMode(str(payload["anchor_mode"]).strip())
        if "duration_sec" in payload:
            dur = float(max(4.0, min(max_dur, round(float(payload["duration_sec"])))))
            target.duration_sec = dur
            target.aligned_frames = align_h3_frames(dur)

    async def update_workflow_mode_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        if engine.is_running(project_id):
            return _json_response({"error": "Cannot switch workflow_mode while project is running."}, status=409)
        try:
            state = await asyncio.to_thread(store.load_state, project_id)
            body = await request.json()
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        except Exception:
            return _json_response({"error": "Invalid JSON body"}, status=400)

        raw_wf = str((body or {}).get("workflow_mode", "")).strip()
        try:
            wf_mode = WorkflowMode(raw_wf)
        except ValueError:
            return _json_response({"error": f"Invalid workflow_mode '{raw_wf}'"}, status=400)

        def _save_mode() -> dict[str, Any]:
            state.workflow_mode = wf_mode
            saved = store.save_state(state)
            store.record_event(project_id, "project.workflow_mode_updated", {"workflow_mode": wf_mode.value})
            return saved.model_dump()

        return _json_response(await asyncio.to_thread(_save_mode))

    async def update_delivery_target_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        if engine.is_running(project_id):
            return _json_response({"error": "Cannot change delivery_target while project is running."}, status=409)
        try:
            state = await asyncio.to_thread(store.load_state, project_id)
            body = await request.json()
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        except Exception:
            return _json_response({"error": "Invalid JSON body"}, status=400)

        raw_target = str((body or {}).get("delivery_target", "")).strip()
        try:
            new_target = DeliveryTarget(raw_target)
        except ValueError:
            return _json_response({"error": f"Invalid delivery_target '{raw_target}'"}, status=400)

        def _save_target() -> dict[str, Any]:
            state.delivery_target = new_target
            if state.status == ProjectStatus.COMPLETED:
                completed_set = {Stage(s) for s in state.completed_stages if Stage(s) != Stage.COMPLETED}
                first_pending = next((st for st in STAGE_ORDER if st not in completed_set), Stage.COMPLETED)
                if first_pending != Stage.COMPLETED:
                    state.completed_stages = [s for s in state.completed_stages if Stage(s) != Stage.COMPLETED]
                    state.status = ProjectStatus.CREATED
                    state.current_stage = first_pending
                    state.active_gate = None
            saved = store.save_state(state)
            store.record_event(project_id, "project.delivery_target_updated", {"delivery_target": new_target.value})
            return saved.model_dump()

        return _json_response(await asyncio.to_thread(_save_target))

    async def update_shot_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        if engine.is_running(project_id):
            return _json_response({"error": "Cannot edit shot while project is running."}, status=409)
        try:
            shot_id = int(request.match_info["shot_id"])
            state = await asyncio.to_thread(store.load_state, project_id)
            body = await request.json()
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        except Exception:
            return _json_response({"error": "Invalid shot_id or JSON body"}, status=400)

        max_dur = 15.0 if WorkflowMode(state.workflow_mode) == WorkflowMode.H3_DIRECT else 10.0

        def _update_shot() -> dict[str, Any]:
            sb = store.load_storyboard(project_id)
            if sb is None:
                raise FileNotFoundError("shots.json does not exist yet.")
            target = next((s for s in sb.shots if s.shot_id == shot_id), None)
            if target is None:
                raise KeyError(f"Shot #{shot_id} not found.")
            _apply_shot_fields(target, body, max_dur=max_dur)
            sb.estimated_total_sec = sum(s.duration_sec for s in sb.shots)
            store.save_storyboard(project_id, sb)
            bible = store.load_asset_bible(project_id)
            if bible is not None:
                from .phase_a import render_storyboard_markdown
                store.save_storyboard_markdown(project_id, render_storyboard_markdown(sb, bible))
            store.record_event(project_id, "shot.updated", {"shot_id": shot_id})
            return target.model_dump()

        try:
            updated = await asyncio.to_thread(_update_shot)
        except (FileNotFoundError, KeyError) as exc:
            return _json_response({"error": str(exc)}, status=404)
        except ValueError as exc:
            return _json_response({"error": str(exc)}, status=400)
        return _json_response(updated)

    async def rewrite_shot_h3_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        if engine.is_running(project_id):
            return _json_response({"error": "Cannot rewrite shot while project is running."}, status=409)
        try:
            shot_id = int(request.match_info["shot_id"])
            state = await asyncio.to_thread(store.load_state, project_id)
            body = await request.json()
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        except Exception:
            body = {}

        if not isinstance(body, dict):
            return _json_response({"error": "JSON body must be an object"}, status=400)

        max_dur = 15.0 if WorkflowMode(state.workflow_mode) == WorkflowMode.H3_DIRECT else 10.0

        def _exec_rewrite() -> dict[str, Any]:
            sb = store.load_storyboard(project_id)
            bible = store.load_asset_bible(project_id)
            if sb is None or bible is None:
                raise FileNotFoundError("shots.json and asset_bible.json are required.")
            target = next((s for s in sb.shots if s.shot_id == shot_id), None)
            if target is None:
                raise KeyError(f"Shot #{shot_id} not found.")
            _apply_shot_fields(target, body, max_dur=max_dur)
            sb.estimated_total_sec = sum(s.duration_sec for s in sb.shots)

            intent = store.load_intent(project_id)
            resources.ensure_vlm_phase("text")
            from .h3_prompt_compiler import rewrite_single_shot_h3_en
            target.h3_prompt = rewrite_single_shot_h3_en(active_vlm_client, target, bible, intent)

            store.save_storyboard(project_id, sb)
            from .phase_a import render_storyboard_markdown
            store.save_storyboard_markdown(project_id, render_storyboard_markdown(sb, bible))
            store.record_event(project_id, "shot.rewritten", {"shot_id": shot_id})
            return target.model_dump()

        try:
            updated = await asyncio.to_thread(_exec_rewrite)
        except (FileNotFoundError, KeyError) as exc:
            return _json_response({"error": str(exc)}, status=404)
        except ValueError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            return _json_response({"error": f"H3 rewrite failed: {exc}"}, status=502)
        return _json_response(updated)

    async def revise_shot_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        if engine.is_running(project_id):
            return _json_response({"error": "Cannot revise shot while project is running."}, status=409)
        try:
            shot_id = int(request.match_info["shot_id"])
            state = await asyncio.to_thread(store.load_state, project_id)
            body = await request.json()
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        except Exception:
            return _json_response({"error": "Invalid shot_id or JSON body"}, status=400)

        if not isinstance(body, dict):
            return _json_response({"error": "JSON body must be an object"}, status=400)

        feedback = str(body.get("feedback") or "").strip()
        if not feedback:
            return _json_response({"error": "feedback cannot be empty"}, status=400)

        max_dur = 15.0 if WorkflowMode(state.workflow_mode) == WorkflowMode.H3_DIRECT else 10.0

        def _exec_revise() -> dict[str, Any]:
            sb = store.load_storyboard(project_id)
            bible = store.load_asset_bible(project_id)
            if sb is None or bible is None:
                raise FileNotFoundError("shots.json and asset_bible.json are required.")
            target = next((s for s in sb.shots if s.shot_id == shot_id), None)
            if target is None:
                raise KeyError(f"Shot #{shot_id} not found.")
            _apply_shot_fields(target, body, max_dur=max_dur)
            sb.estimated_total_sec = sum(s.duration_sec for s in sb.shots)

            intent = store.load_intent(project_id)
            resources.ensure_vlm_phase("text")
            from .h3_prompt_compiler import revise_single_shot_with_feedback

            dir_ctx = build_director_context_block(
                store,
                project_id,
                enabled=config.vlm.enable_director_memory,
            )
            revised_fields = revise_single_shot_with_feedback(
                active_vlm_client,
                target,
                bible,
                intent,
                feedback,
                director_context=dir_ctx,
            )
            _apply_shot_fields(target, revised_fields, max_dur=max_dur)

            store.save_storyboard(project_id, sb)
            from .phase_a import render_storyboard_markdown

            store.save_storyboard_markdown(project_id, render_storyboard_markdown(sb, bible))
            if config.vlm.enable_director_memory:
                store.record_director_note(project_id, f"[第 #{shot_id} 镜修改] {feedback}")
            store.record_event(project_id, "shot.revised", {"shot_id": shot_id, "feedback": feedback})
            return target.model_dump()

        try:
            updated = await asyncio.to_thread(_exec_revise)
        except (FileNotFoundError, KeyError) as exc:
            return _json_response({"error": str(exc)}, status=404)
        except ValueError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            return _json_response({"error": f"Shot revision failed: {exc}"}, status=502)
        return _json_response(updated)

    async def run_project_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        try:
            started = await asyncio.to_thread(engine.start_project_async, project_id)
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)

        if not started:
            return _json_response(
                {"error": f"Project '{project_id}' is already running."},
                status=409,
            )
        return _json_response({"status": "accepted", "project_id": project_id}, status=202)

    async def gate_project_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        try:
            body = await request.json()
        except Exception:
            return _json_response({"error": "Invalid JSON body"}, status=400)

        action = str(body.get("action", "")).strip().lower()
        feedback = str(body.get("feedback", "")).strip()
        resume = bool(body.get("resume", True))

        try:
            if action == "approve":
                state = await asyncio.to_thread(
                    engine.approve_gate,
                    project_id,
                    feedback=feedback,
                    auto_resume=False,
                )
                if feedback and config.vlm.enable_director_memory:
                    raw_gate = state.checkpoints[-1].gate if state.checkpoints else "GATE"
                    gate_lbl = getattr(raw_gate, "value", raw_gate)
                    await asyncio.to_thread(
                        store.record_director_note,
                        project_id,
                        f"[{gate_lbl}] {feedback}",
                    )
                resumed = False
                if resume:
                    resumed = await asyncio.to_thread(engine.start_project_async, project_id)
                return _json_response({"state": state.model_dump(), "resumed": resumed})

            if action == "reject":
                raw_target = str(body.get("rollback_to", "")).strip()
                try:
                    target_stage = Stage(raw_target)
                except ValueError:
                    return _json_response(
                        {"error": f"Invalid rollback_to stage '{raw_target}'"},
                        status=400,
                    )
                state = await asyncio.to_thread(
                    engine.reject_gate,
                    project_id,
                    rollback_to=target_stage,
                    feedback=feedback,
                )
                if feedback and config.vlm.enable_director_memory:
                    raw_gate = state.checkpoints[-1].gate if state.checkpoints else "GATE"
                    gate_lbl = getattr(raw_gate, "value", raw_gate)
                    await asyncio.to_thread(
                        store.record_director_note,
                        project_id,
                        f"[{gate_lbl}驳回] {feedback}",
                    )
                resumed = False
                if body.get("resume", False):
                    resumed = await asyncio.to_thread(engine.start_project_async, project_id)
                return _json_response({"state": state.model_dump(), "resumed": resumed})

            return _json_response(
                {"error": "Invalid action. Expected 'approve' or 'reject'."},
                status=400,
            )
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)

    async def rollback_project_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        try:
            body = await request.json()
        except Exception:
            return _json_response({"error": "Invalid JSON body"}, status=400)

        raw_target = str(body.get("target_stage", "")).strip()
        reason = str(body.get("reason", "")).strip()
        reset_artifacts = bool(body.get("reset_artifacts", False))
        resume = bool(body.get("resume", False))
        try:
            target_stage = Stage(raw_target)
        except ValueError:
            return _json_response({"error": f"Invalid target_stage '{raw_target}'"}, status=400)

        if engine.is_running(project_id):
            return _json_response({"error": "Cannot rollback while project is running."}, status=409)

        def _do_rollback() -> dict[str, Any]:
            st = store.rollback_to_stage(
                project_id,
                target_stage,
                reason=reason,
                reset_artifacts=reset_artifacts,
            )
            if reason:
                gate_ref = (
                    Stage.GATE_INTENT
                    if target_stage in (Stage.PHASE_A_INTENT, Stage.PHASE_A_PLAN)
                    else (Stage.GATE_ASSETS if target_stage == Stage.PHASE_B_ASSETS else Stage.GATE_SHOTS)
                )
                st.checkpoints.append(
                    CheckpointRecord(
                        gate=gate_ref,
                        status="rejected",
                        message=f"Director rollback to {target_stage.value}",
                        feedback=reason,
                    )
                )
                st = store.save_state(st)
                if config.vlm.enable_director_memory:
                    store.record_director_note(project_id, f"[回退重改] {reason}")
            return st.model_dump()

        try:
            payload = await asyncio.to_thread(_do_rollback)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)

        if resume:
            resumed = await asyncio.to_thread(engine.start_project_async, project_id)
            payload["resumed"] = resumed
        return _json_response(payload)

    async def project_events_sse_handler(request: web.Request) -> web.StreamResponse:
        project_id = request.match_info["project_id"]
        try:
            await asyncio.to_thread(store.load_state, project_id)
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)

        after_id = _parse_after_id(request)
        loop = asyncio.get_running_loop()
        queue, unsubscribe = event_bus.subscribe_async(loop, project_id=project_id)

        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(request)

        try:
            last_sent_id = after_id
            history: list[StudioEvent] = await asyncio.to_thread(
                store.read_events, project_id, after_id
            )
            for ev in history:
                await resp.write(_format_sse(ev.event_id, ev.event_type, ev.model_dump()))
                last_sent_id = max(last_sent_id, ev.event_id)

            if request.query.get("once") == "1":
                await resp.write_eof()
                return resp

            while True:
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    await resp.write(b": keepalive\n\n")
                    continue
                if ev.event_id <= last_sent_id:
                    continue
                await resp.write(_format_sse(ev.event_id, ev.event_type, ev.model_dump()))
                last_sent_id = ev.event_id
        except (asyncio.CancelledError, ConnectionResetError, BrokenPipeError):
            pass
        finally:
            unsubscribe()
        return resp

    async def global_events_sse_handler(request: web.Request) -> web.StreamResponse:
        after_id = _parse_after_id(request)
        loop = asyncio.get_running_loop()
        queue, unsubscribe = event_bus.subscribe_async(loop, project_id=None)

        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(request)

        try:
            snap = await asyncio.to_thread(resources.snapshot)
            await resp.write(_format_sse(0, "resource.snapshot", snap.model_dump()))

            last_sent_id = after_id
            for ev in event_bus.recent_events(after_id=after_id):
                await resp.write(_format_sse(ev.event_id, ev.event_type, ev.model_dump()))
                last_sent_id = max(last_sent_id, ev.event_id)

            if request.query.get("once") == "1":
                await resp.write_eof()
                return resp

            while True:
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    await resp.write(b": keepalive\n\n")
                    continue
                if ev.event_id <= last_sent_id:
                    continue
                await resp.write(_format_sse(ev.event_id, ev.event_type, ev.model_dump()))
                last_sent_id = ev.event_id
        except (asyncio.CancelledError, ConnectionResetError, BrokenPipeError):
            pass
        finally:
            unsubscribe()
        return resp

    async def get_copilot_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        try:
            mem = await asyncio.to_thread(copilot.get_memory, project_id)
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        return _json_response({"memory": mem.model_dump()})

    async def chat_copilot_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        if engine.is_running(project_id):
            return _json_response({"error": "当前项目正在执行阶段任务，请等待该步完成或暂停后再对话改稿。"}, status=409)
        try:
            body = await request.json()
        except Exception:
            return _json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return _json_response({"error": "JSON body must be an object"}, status=400)

        msg = str(body.get("message") or "").strip()
        attach_ids = [int(x) for x in (body.get("attach_shot_ids") or []) if str(x).isdigit()]
        try:
            res = await asyncio.to_thread(
                copilot.chat,
                project_id,
                msg,
                attach_shot_ids=attach_ids or None,
            )
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except (ProjectNotFoundError, FileNotFoundError) as exc:
            return _json_response({"error": str(exc)}, status=404)
        except ValueError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            return _json_response({"error": f"AI 导演副手请求失败: {exc}"}, status=502)
        return _json_response(res)

    async def clear_copilot_memory_handler(request: web.Request) -> web.Response:
        project_id = request.match_info["project_id"]
        scope = request.query.get("scope", "chat")
        note = request.query.get("note")
        try:
            if request.can_read_body:
                body = await request.json()
                if isinstance(body, dict):
                    scope = str(body.get("scope") or scope)
                    note = body.get("note", note)
        except Exception:
            pass
        try:
            mem = await asyncio.to_thread(
                copilot.clear_memory,
                project_id,
                scope=scope,
                note=str(note) if note is not None else None,
            )
        except ProjectValidationError as exc:
            return _json_response({"error": str(exc)}, status=400)
        except ProjectNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        return _json_response({"memory": mem.model_dump()})

    app.add_routes(
        [
            web.get("/", index_handler),
            web.get("/static/{filename}", static_file_handler),
            web.get("/api/health", health_handler),
            web.get("/api/backends", backends_handler),
            web.get("/api/vlm", get_vlm_handler),
            web.put("/api/vlm", update_vlm_handler),
            web.post("/api/vlm/test", test_vlm_handler),
            web.get("/api/resources/status", resources_status_handler),
            web.post("/api/resources/phase", resources_phase_handler),
            web.get("/api/events", global_events_sse_handler),
            web.get("/api/projects", list_projects_handler),
            web.post("/api/projects", create_project_handler),
            web.get("/api/projects/{project_id}", get_project_handler),
            web.delete("/api/projects/{project_id}", delete_project_handler),
            web.put("/api/projects/{project_id}/workflow-mode", update_workflow_mode_handler),
            web.put("/api/projects/{project_id}/delivery-target", update_delivery_target_handler),
            web.post("/api/projects/{project_id}/uploads", upload_refs_handler),
            web.put("/api/projects/{project_id}/intent", update_intent_handler),
            web.put("/api/projects/{project_id}/script", update_script_handler),
            web.put("/api/projects/{project_id}/asset-bible", update_asset_bible_handler),
            web.get("/api/projects/{project_id}/artifacts", get_artifacts_handler),
            web.get("/api/projects/{project_id}/files/{rel_path:.+}", get_project_file_handler),
            web.post("/api/projects/{project_id}/assets/reroll", reroll_asset_handler),
            web.post("/api/projects/{project_id}/assets/inspect", inspect_asset_handler),
            web.put("/api/projects/{project_id}/shots/{shot_id}", update_shot_handler),
            web.post("/api/projects/{project_id}/shots/{shot_id}/rewrite-h3", rewrite_shot_h3_handler),
            web.post("/api/projects/{project_id}/shots/{shot_id}/revise", revise_shot_handler),
            web.post("/api/projects/{project_id}/shots/{shot_id}/inspect", inspect_shot_handler),
            web.post("/api/projects/{project_id}/shots/{shot_id}/reroll", reroll_shot_handler),
            web.post("/api/projects/{project_id}/assemble", assemble_project_handler),
            web.post("/api/projects/{project_id}/plan-storyboard", plan_storyboard_handler),
            web.post("/api/projects/{project_id}/run", run_project_handler),
            web.post("/api/projects/{project_id}/gate", gate_project_handler),
            web.post("/api/projects/{project_id}/rollback", rollback_project_handler),
            web.get("/api/projects/{project_id}/events", project_events_sse_handler),
            web.get("/api/projects/{project_id}/copilot", get_copilot_handler),
            web.post("/api/projects/{project_id}/copilot/chat", chat_copilot_handler),
            web.delete("/api/projects/{project_id}/copilot/memory", clear_copilot_memory_handler),
        ]
    )

    register_studio_routes(
        app,
        config=config,
        store=store,
        library_store=active_library,
        image_studio=active_image_studio,
        engine=engine,
    )

    async def on_shutdown(_app: web.Application) -> None:
        await asyncio.to_thread(resources.shutdown_all)

    app.on_shutdown.append(on_shutdown)
    return app


def _save_base64_uploads(
    store: ProjectStore,
    project_id: str,
    items: list[dict[str, Any]],
) -> list[Path]:
    saved: list[Path] = []
    for idx, item in enumerate(items[:9], 1):
        if not isinstance(item, dict):
            continue
        if not str(item.get("data_url") or "").strip():
            continue
        filename, raw_bytes = decode_data_url_image(
            str(item.get("data_url", "")),
            str(item.get("filename") or ""),
            default_stem=f"ref_{idx:02d}",
        )
        saved.append(store.save_uploaded_ref_bytes(project_id, filename, raw_bytes))
    return saved
