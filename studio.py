"""CLI entrypoint for Film Studio (status check, project init, REST/SSE server)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aiohttp import web

from film_studio.backends import build_backend_registries
from film_studio.comfy_client import ComfyClient
from film_studio.config import load_config
from film_studio.engine import PipelineEngine
from film_studio.events import EventBus
from film_studio.models import RunMode
from film_studio.phase_a import register_phase_a_runtime, run_milestone2_planning
from film_studio.phase_bc import register_phase_bc_runtime, run_milestone3_assets_and_keyframes
from film_studio.phase_de import register_phase_de_runtime, run_milestone4_render_and_assemble
from film_studio.resources import ResourceOrchestrator
from film_studio.server import create_app
from film_studio.store import ProjectStore
from film_studio.tools import ToolRegistry
from film_studio.vlm_client import VLMClient


def build_runtime(config_path: Path | None = None):
    config = load_config(config_path)
    event_bus = EventBus()
    store = ProjectStore(config.projects_dir, event_bus=event_bus)
    resources = ResourceOrchestrator(config, event_bus=event_bus)
    tools = ToolRegistry()
    engine = PipelineEngine(store, resources, tools, event_bus)
    vlm_client = VLMClient(config)
    comfy_client = ComfyClient(config)
    image_backends, video_backends = build_backend_registries(config, comfy_client)
    register_phase_a_runtime(engine, tools, vlm_client)
    register_phase_bc_runtime(engine, tools, image_backends, vlm_client, config)
    register_phase_de_runtime(engine, tools, video_backends, config, vlm_client=vlm_client)
    return config, event_bus, store, resources, tools, engine, image_backends, video_backends


def cmd_status(config_path: Path | None) -> int:
    config, _, _, resources, _, _, image_backends, video_backends = build_runtime(config_path)
    snap = resources.snapshot()
    report = {
        "snapshot": snap.model_dump(),
        "backends": {
            "image": image_backends.describe(),
            "video": video_backends.describe(),
        },
        "paths": {
            "projects_dir": str(config.projects_dir),
            "logs_dir": str(config.logs_dir),
            "llama_server_exists": config.llama_server_bin.is_file(),
            "comfy_main_exists": config.comfy_main.is_file(),
            "ffmpeg_exists": config.paths.ffmpeg_bin.is_file(),
            "ffprobe_exists": config.paths.ffprobe_bin.is_file(),
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_projects(config_path: Path | None) -> int:
    _, _, store, _, _, _, _, _ = build_runtime(config_path)
    projects = [p.model_dump() for p in store.list_projects()]
    print(json.dumps({"projects": projects}, ensure_ascii=False, indent=2))
    return 0


def cmd_init_project(
    config_path: Path | None,
    *,
    prompt: str,
    title: str,
    mode: str,
    project_id: str | None,
    refs: list[str] | None = None,
) -> int:
    _, _, store, _, _, _, _, _ = build_runtime(config_path)
    state = store.create_project(
        user_prompt=prompt,
        title=title,
        run_mode=RunMode(mode),
        project_id=project_id,
    )
    for rpath in refs or []:
        store.add_uploaded_ref(state.project_id, Path(rpath))
    print(state.model_dump_json(indent=2))
    return 0


def cmd_plan_film(
    config_path: Path | None,
    *,
    prompt: str,
    title: str,
    mode: str,
    project_id: str | None,
    refs: list[str] | None,
    stop_vlm_after: bool,
) -> int:
    _, _, store, resources, tools, engine, _, _ = build_runtime(config_path)
    if project_id and store.exists(project_id):
        pid = project_id
    else:
        state = store.create_project(
            user_prompt=prompt,
            title=title,
            run_mode=RunMode(mode),
            project_id=project_id,
        )
        pid = state.project_id
        for rpath in refs or []:
            store.add_uploaded_ref(pid, Path(rpath))

    result = run_milestone2_planning(
        pid,
        store=store,
        resources=resources,
        tools=tools,
        engine=engine,
        stop_vlm_after=stop_vlm_after,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_gen_assets(
    config_path: Path | None,
    *,
    project_id: str,
    stop_after: bool,
    refresh_shots: bool,
) -> int:
    if not project_id:
        raise SystemExit("--gen-assets requires --project-id")
    _, _, store, resources, _, engine, _, _ = build_runtime(config_path)
    result = run_milestone3_assets_and_keyframes(
        project_id,
        store=store,
        resources=resources,
        engine=engine,
        stop_all_after=stop_after,
        refresh_shots=refresh_shots,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_render_film(
    config_path: Path | None,
    *,
    project_id: str,
    max_shots: int,
    stop_after: bool,
    enable_loudnorm: bool,
) -> int:
    if not project_id:
        raise SystemExit("--render-film requires --project-id")
    _, _, store, resources, tools, engine, _, _ = build_runtime(config_path)
    result = run_milestone4_render_and_assemble(
        project_id,
        store=store,
        resources=resources,
        tools=tools,
        engine=engine,
        max_shots=max_shots,
        stop_all_after=stop_after,
        enable_loudnorm=enable_loudnorm,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_serve(config_path: Path | None, host: str | None, port: int | None) -> int:
    config, event_bus, store, resources, _, engine, image_backends, video_backends = build_runtime(
        config_path
    )
    bind_host = host or config.server.host
    bind_port = port or config.server.port
    app = create_app(
        config=config,
        store=store,
        resources=resources,
        engine=engine,
        event_bus=event_bus,
        image_backends=image_backends,
        video_backends=video_backends,
        vlm_client=VLMClient(config),
    )
    print(f"[Film Studio] 服务启动: http://{bind_host}:{bind_port}", flush=True)
    web.run_app(app, host=bind_host, port=bind_port, print=None)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Film Studio CLI & Server")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.json")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--serve", action="store_true", help="Run HTTP + SSE server")
    group.add_argument("--status", action="store_true", help="Print hardware & service status")
    group.add_argument("--projects", action="store_true", help="List persisted projects")
    group.add_argument("--init-project", action="store_true", help="Create a new project")
    group.add_argument("--plan-film", action="store_true", help="Run Milestone 2 Phase A + Storyboard planning")
    group.add_argument("--gen-assets", action="store_true", help="Run Milestone 3 asset/QA/keyframe pipeline")
    group.add_argument("--render-film", action="store_true", help="Run Milestone 4 video render + FFmpeg assembly")

    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--prompt", default="", help="User creative prompt for --init-project / --plan-film")
    parser.add_argument("--title", default="", help="Optional project title")
    parser.add_argument("--refs", nargs="*", default=[], help="Reference image paths to upload")
    parser.add_argument(
        "--mode",
        default="interactive",
        choices=["interactive", "auto"],
        help="Execution mode",
    )
    parser.add_argument("--project-id", default=None, help="Optional explicit project_id")
    parser.add_argument("--stop-vlm-after", action="store_true", help="Stop local VLM after planning finishes")
    parser.add_argument("--stop-after", action="store_true", help="Shut down ComfyUI & VLM after --gen-assets / --render-film")
    parser.add_argument("--refresh-shots", action="store_true", help="Re-split shots after asset QA")
    parser.add_argument("--max-shots", type=int, default=0, help="Limit rendered shots count for --render-film")
    parser.add_argument("--no-loudnorm", action="store_true", help="Disable FFmpeg loudnorm filter")

    args = parser.parse_args(argv)
    if args.status:
        return cmd_status(args.config)
    if args.projects:
        return cmd_projects(args.config)
    if args.init_project:
        return cmd_init_project(
            args.config,
            prompt=args.prompt,
            title=args.title,
            mode=args.mode,
            project_id=args.project_id,
            refs=args.refs,
        )
    if args.plan_film:
        return cmd_plan_film(
            args.config,
            prompt=args.prompt,
            title=args.title,
            mode=args.mode,
            project_id=args.project_id,
            refs=args.refs,
            stop_vlm_after=args.stop_vlm_after,
        )
    if args.gen_assets:
        return cmd_gen_assets(
            args.config,
            project_id=args.project_id or "",
            stop_after=args.stop_after,
            refresh_shots=args.refresh_shots,
        )
    if args.render_film:
        return cmd_render_film(
            args.config,
            project_id=args.project_id or "",
            max_shots=args.max_shots,
            stop_after=args.stop_after,
            enable_loudnorm=not args.no_loudnorm,
        )
    return cmd_serve(args.config, args.host, args.port)


if __name__ == "__main__":
    sys.exit(main())
