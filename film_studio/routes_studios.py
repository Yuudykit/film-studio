"""Modular REST route handlers for Shared Asset Library and Standalone Image Studio."""
from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

from aiohttp import web

from .backends.base import BackendConfigError
from .config import StudioConfig
from .engine import PipelineEngine
from .image_studio import ImageStudioRuntime
from .library_store import LibraryStore
from .store import ProjectNotFoundError, ProjectStore, ProjectValidationError


def _json_response(payload: Any, status: int = 200) -> web.Response:
    return web.Response(
        status=status,
        text=json.dumps(payload, ensure_ascii=False),
        content_type="application/json",
        charset="utf-8",
    )


def decode_data_url_image(data_url: str, filename: str = "", default_stem: str = "upload") -> tuple[str, bytes]:
    """Decode an image data URL or raw base64 string into (filename, bytes)."""
    raw = str(data_url or "").strip()
    if "," in raw:
        header, b64 = raw.split(",", 1)
    else:
        header, b64 = "", raw
    if not b64.strip():
        raise ValueError("Empty image data_url")
    ext = ".png"
    low_h = header.lower()
    if "jpeg" in low_h or "jpg" in low_h:
        ext = ".jpg"
    elif "webp" in low_h:
        ext = ".webp"
    name = (filename or "").strip() or f"{default_stem}{ext}"
    return name, base64.b64decode(b64)


def register_studio_routes(
    app: web.Application,
    *,
    config: StudioConfig,
    store: ProjectStore,
    library_store: LibraryStore,
    image_studio: ImageStudioRuntime,
    engine: PipelineEngine,
) -> None:
    """Attach /api/library/* and /api/image-studio/* routes onto the aiohttp Application."""

    # --- Shared Asset Library ---

    async def list_library_handler(request: web.Request) -> web.Response:
        category = request.query.get("category")
        query = request.query.get("q")
        items = await asyncio.to_thread(library_store.list_assets, category=category, query=query)
        return _json_response({"assets": [a.model_dump() for a in items]})

    async def upload_library_handler(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return _json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return _json_response({"error": "JSON body must be an object"}, status=400)

        try:
            fname, data = decode_data_url_image(
                str(body.get("data_url") or ""),
                str(body.get("filename") or ""),
                default_stem="lib_asset",
            )
            asset = await asyncio.to_thread(
                library_store.add_from_bytes,
                name=str(body.get("name") or ""),
                filename=fname,
                data=data,
                category=str(body.get("category") or "character"),
                description=str(body.get("description") or ""),
                prompt=str(body.get("prompt") or ""),
                tags=body.get("tags"),
                source_kind="upload",
            )
        except ValueError as exc:
            return _json_response({"error": str(exc)}, status=400)
        return _json_response(asset.model_dump(), status=201)

    async def import_library_handler(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return _json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return _json_response({"error": "JSON body must be an object"}, status=400)

        source_kind = str(body.get("source_kind") or "").strip()

        def _do_import() -> dict[str, Any]:
            if source_kind == "image_studio":
                item = image_studio.get_item(str(body.get("item_id") or "").strip())
                src = image_studio.resolve_image(item.filename)
                asset = library_store.add_from_file(
                    src_path=src,
                    name=str(body.get("name") or item.user_idea[:24] or item.item_id),
                    category=str(body.get("category") or "character"),
                    description=str(body.get("description") or item.user_idea),
                    prompt=str(body.get("prompt") or item.prompt),
                    tags=body.get("tags"),
                    source_kind="image_studio",
                )
                return asset.model_dump()

            if source_kind == "project_file":
                pid = str(body.get("project_id") or "").strip()
                rel = str(body.get("rel_path") or "").lstrip("/\\")
                pdir = store.project_dir(pid)
                if not (pdir / "project_state.json").is_file():
                    raise ProjectNotFoundError(f"Project '{pid}' not found.")
                target = (pdir / rel).resolve()
                if not target.is_relative_to(pdir) or not target.is_file():
                    raise FileNotFoundError(f"Project file '{rel}' not found.")
                asset = library_store.add_from_file(
                    src_path=target,
                    name=str(body.get("name") or target.stem),
                    category=str(body.get("category") or "character"),
                    description=str(body.get("description") or ""),
                    prompt=str(body.get("prompt") or ""),
                    tags=body.get("tags"),
                    source_kind="project_asset",
                )
                return asset.model_dump()

            raise ValueError(f"Unsupported source_kind '{source_kind}'.")

        try:
            created = await asyncio.to_thread(_do_import)
        except (ProjectNotFoundError, FileNotFoundError) as exc:
            return _json_response({"error": str(exc)}, status=404)
        except (ProjectValidationError, ValueError) as exc:
            return _json_response({"error": str(exc)}, status=400)
        return _json_response(created, status=201)

    async def update_library_handler(request: web.Request) -> web.Response:
        asset_id = request.match_info["asset_id"]
        try:
            body = await request.json()
        except Exception:
            return _json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return _json_response({"error": "JSON body must be an object"}, status=400)
        try:
            updated = await asyncio.to_thread(
                library_store.update_asset,
                asset_id,
                name=body.get("name"),
                category=body.get("category"),
                description=body.get("description"),
                prompt=body.get("prompt"),
                tags=body.get("tags"),
            )
        except FileNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        return _json_response(updated.model_dump())

    async def delete_library_handler(request: web.Request) -> web.Response:
        asset_id = request.match_info["asset_id"]
        try:
            await asyncio.to_thread(library_store.delete_asset, asset_id)
        except FileNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        return _json_response({"deleted": asset_id})

    async def get_library_file_handler(request: web.Request) -> web.StreamResponse:
        asset_id = request.match_info["asset_id"]
        try:
            target = await asyncio.to_thread(library_store.resolve_file, asset_id)
        except FileNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        return web.FileResponse(target, headers={"Cache-Control": "no-store"})

    # --- Standalone Image Studio ---

    def _collect_studio_refs(body: dict[str, Any]) -> tuple[list[Path], list[str]]:
        ref_paths: list[Path] = []
        used_lib_ids: list[str] = []

        parent_id = str(body.get("parent_item_id") or "").strip()
        if parent_id:
            parent_item = image_studio.get_item(parent_id)
            ref_paths.append(image_studio.resolve_image(parent_item.filename))

        for aid in body.get("library_asset_ids") or []:
            aid_str = str(aid).strip()
            if not aid_str or aid_str in used_lib_ids:
                continue
            ref_paths.append(library_store.resolve_file(aid_str))
            used_lib_ids.append(aid_str)

        for idx, item in enumerate((body.get("ref_images") or [])[:4], 1):
            if not isinstance(item, dict):
                continue
            if not str(item.get("data_url") or "").strip():
                continue
            fname, raw_bytes = decode_data_url_image(
                str(item.get("data_url") or ""),
                str(item.get("filename") or ""),
                default_stem=f"studio_ref_{idx}",
            )
            ref_paths.append(image_studio.save_temp_ref_bytes(fname, raw_bytes))

        return ref_paths[:4], used_lib_ids

    async def list_image_history_handler(request: web.Request) -> web.Response:
        items = await asyncio.to_thread(image_studio.list_history)
        return _json_response({"items": [i.model_dump() for i in items]})

    async def polish_image_prompt_handler(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return _json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return _json_response({"error": "JSON body must be an object"}, status=400)

        def _exec_polish() -> dict[str, str]:
            ref_paths, _ = _collect_studio_refs(body)
            return image_studio.polish_prompt(
                user_idea=str(body.get("user_idea") or ""),
                task_type=str(body.get("task_type") or "t2i"),
                current_prompt=str(body.get("current_prompt") or ""),
                feedback=str(body.get("feedback") or ""),
                ref_paths=ref_paths or None,
            )

        try:
            res = await asyncio.to_thread(_exec_polish)
        except FileNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        except Exception as exc:
            return _json_response({"error": f"Prompt polish failed: {exc}"}, status=502)
        return _json_response(res)

    async def generate_image_handler(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return _json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return _json_response({"error": "JSON body must be an object"}, status=400)

        seed_raw = body.get("seed")
        seed: int | None = None
        if seed_raw is not None and str(seed_raw).strip() != "":
            try:
                seed = int(seed_raw)
            except (TypeError, ValueError):
                return _json_response({"error": "Invalid seed"}, status=400)

        def _exec_gen() -> dict[str, Any]:
            ref_paths, lib_ids = _collect_studio_refs(body)
            item = image_studio.generate(
                prompt=str(body.get("prompt") or ""),
                negative_prompt=str(body.get("negative_prompt") or ""),
                aspect_ratio=str(body.get("aspect_ratio") or "3:4"),
                backend_override=(str(body.get("backend") or "").strip() or None),
                task_type=str(body.get("task_type") or "t2i"),
                user_idea=str(body.get("user_idea") or ""),
                ref_paths=ref_paths or None,
                ref_asset_ids=lib_ids,
                seed=seed,
                parent_item_id=(str(body.get("parent_item_id") or "").strip() or None),
                revision_note=str(body.get("revision_note") or ""),
            )
            return item.model_dump()

        try:
            created = await asyncio.to_thread(_exec_gen)
        except FileNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        except (ValueError, BackendConfigError) as exc:
            return _json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            return _json_response({"error": f"Image generation failed: {exc}"}, status=502)
        return _json_response(created, status=201)

    async def delete_image_item_handler(request: web.Request) -> web.Response:
        item_id = request.match_info["item_id"]
        try:
            await asyncio.to_thread(image_studio.delete_item, item_id)
        except FileNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        return _json_response({"deleted": item_id})

    async def inspect_image_item_handler(request: web.Request) -> web.Response:
        item_id = request.match_info["item_id"]
        try:
            updated = await asyncio.to_thread(image_studio.inspect_item, item_id)
        except FileNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        except Exception as exc:
            return _json_response({"error": f"Image QA failed: {exc}"}, status=502)
        return _json_response(updated.model_dump())

    async def get_image_file_handler(request: web.Request) -> web.StreamResponse:
        filename = request.match_info["filename"]
        try:
            target = await asyncio.to_thread(image_studio.resolve_image, filename)
        except FileNotFoundError as exc:
            return _json_response({"error": str(exc)}, status=404)
        return web.FileResponse(target, headers={"Cache-Control": "no-store"})

    app.add_routes(
        [
            web.get("/api/library", list_library_handler),
            web.post("/api/library/upload", upload_library_handler),
            web.post("/api/library/import", import_library_handler),
            web.put("/api/library/{asset_id}", update_library_handler),
            web.delete("/api/library/{asset_id}", delete_library_handler),
            web.get("/api/library/{asset_id}/file", get_library_file_handler),
            web.get("/api/image-studio/history", list_image_history_handler),
            web.post("/api/image-studio/polish", polish_image_prompt_handler),
            web.post("/api/image-studio/generate", generate_image_handler),
            web.post("/api/image-studio/items/{item_id}/inspect", inspect_image_item_handler),
            web.delete("/api/image-studio/items/{item_id}", delete_image_item_handler),
            web.get("/api/image-studio/files/{filename}", get_image_file_handler),
        ]
    )
