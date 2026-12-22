"""Unit and integration tests for LibraryStore, ImageStudioRuntime, DeliveryTarget, and studio routes."""
from __future__ import annotations

import asyncio
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from aiohttp.test_utils import AioHTTPTestCase
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from film_studio.backends import build_backend_registries
from film_studio.backends.base import ImageBackendRegistry, ImageGenRequest
from film_studio.comfy_client import ComfyClient
from film_studio.config import FILM_STUDIO_ROOT, PathsConfig, StudioConfig, load_config
from film_studio.engine import PipelineEngine, StageOutcome
from film_studio.events import EventBus
from film_studio.image_studio import ImageStudioRuntime
from film_studio.library_store import LibraryStore
from film_studio.models import (
    AnchorMode,
    AssetBible,
    CharacterAsset,
    DeliveryTarget,
    IntentSpec,
    ProjectStatus,
    RunMode,
    SceneAsset,
    Stage,
    WorkflowMode,
)
from film_studio.phase_a import validate_and_repair_storyboard
from film_studio.resources import ResourceOrchestrator
from film_studio.server import create_app
from film_studio.store import ProjectStore
from film_studio.tools import ToolRegistry
from film_studio.vlm_client import VLMClient


def _png_bytes(color=(120, 150, 200), size=(64, 64)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _png_data_url(color=(120, 150, 200), size=(64, 64)) -> str:
    b64 = base64.b64encode(_png_bytes(color=color, size=size)).decode("ascii")
    return f"data:image/png;base64,{b64}"


class _MockHTTPResp:
    def __init__(self, payload: dict) -> None:
        self.status_code = 200
        self.ok = True
        self._payload = payload
        self.text = json.dumps(payload, ensure_ascii=False)

    def json(self) -> dict:
        return self._payload


class _FakePolishVLM:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def post(self, url: str, headers=None, json=None, timeout=None):
        self.calls.append(json or {})
        return _MockHTTPResp(
            {
                "choices": [
                    {
                        "message": {
                            "content": json_dumps(
                                {
                                    "prompt": "Medium eye-level shot in a sunlit room, subject looks toward lens --ar 3:4",
                                    "negative_prompt": "watermark, blurry --style raw",
                                    "notes_zh": "平视中景构图，突出人物姿态与光线",
                                }
                            )
                        }
                    }
                ]
            }
        )


def json_dumps(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False)


class _StubImageBackend:
    name = "stub_qwen"
    backend_type = "qwen21"

    def __init__(self) -> None:
        self.requests: list[ImageGenRequest] = []

    def generate(self, req: ImageGenRequest) -> Path:
        self.requests.append(req)
        req.dest_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (req.width, req.height), color=(80, 140, 200)).save(req.dest_path)
        return req.dest_path


class _StubResources(ResourceOrchestrator):
    def __init__(self, cfg: StudioConfig, bus: EventBus) -> None:
        super().__init__(
            cfg,
            event_bus=bus,
            auto_cleanup=False,
            ram_probe_fn=lambda: 18.0,
            gpu_probe_fn=lambda: (16303, 14500, 1803),
        )
        self.phases: list[str] = []

    def ensure_vlm_phase(self, profile="text", **kwargs):
        self.phases.append(f"vlm:{profile}")
        return self.snapshot()

    def ensure_comfy_phase(self, workload="image", **kwargs):
        self.phases.append(f"comfy:{workload}")
        return self.snapshot()

    def guard_resources(self, **kwargs):
        return self.snapshot()


class TestStudiosUnit(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cfg = StudioConfig(root_dir=self.root, paths=PathsConfig(projects_dir=self.root / "projects"))
        self.bus = EventBus()
        self.resources = _StubResources(self.cfg, self.bus)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_vlm_base_url_strips_chat_completions_suffix(self) -> None:
        self.cfg.vlm.mode = "remote"
        self.cfg.vlm.active_preset = "remote_openai"
        self.cfg.vlm.presets["remote_openai"] = {
            "mode": "remote",
            "base_url": "https://api.example.com/v1/chat/completions/",
            "api_key": "sk-test",
            "model": "grok-4.7",
        }
        rv = self.cfg.resolved_vlm()
        self.assertEqual(rv.base_url, "https://api.example.com/v1")

    def test_library_store_crud_and_search(self) -> None:
        lib = LibraryStore(self.root / "library")
        a1 = lib.add_from_bytes(
            name="银发女剑士",
            filename="hero.png",
            data=_png_bytes(),
            category="character",
            description="silver hair knight",
            tags=["骑士", "女主"],
        )
        src_scene = self.root / "cafe.png"
        src_scene.write_bytes(_png_bytes(color=(20, 40, 60)))
        a2 = lib.add_from_file(
            src_path=src_scene,
            name="黄昏天台",
            category="scene",
            description="rooftop at sunset",
        )

        self.assertEqual(len(lib.list_assets()), 2)
        self.assertEqual([x.asset_id for x in lib.list_assets(category="scene")], [a2.asset_id])
        self.assertEqual([x.asset_id for x in lib.list_assets(query="knight")], [a1.asset_id])
        self.assertTrue(lib.resolve_file(a1.asset_id).is_file())

        updated = lib.update_asset(a1.asset_id, name="银发骑士V2", tags="骑士, 铠甲")
        self.assertEqual(updated.name, "银发骑士V2")
        self.assertEqual(updated.tags, ["骑士", "铠甲"])

        lib.delete_asset(a1.asset_id)
        self.assertEqual(len(lib.list_assets()), 1)
        with self.assertRaises(FileNotFoundError):
            lib.resolve_file(a1.asset_id)

    def test_image_studio_polish_generate_and_edit_chain(self) -> None:
        reg = ImageBackendRegistry()
        stub_backend = _StubImageBackend()
        reg.register("qwen21", stub_backend)
        reg.set_routing({"character_t2i": "qwen21", "character_ref": "qwen21", "scene_t2i": "qwen21", "keyframe_compose": "qwen21"})

        vlm_http = _FakePolishVLM()
        vlm = VLMClient(self.cfg, http_session=vlm_http)
        studio = ImageStudioRuntime(
            studio_dir=self.root / "image_studio",
            resources=self.resources,
            image_backends=reg,
            vlm=vlm,
            config=self.cfg,
        )

        polished = studio.polish_prompt(user_idea="阳光房间少女转身看镜头", task_type="t2i")
        self.assertNotIn("--ar", polished["prompt"])
        self.assertNotIn("--style", polished["negative_prompt"])
        self.assertEqual(self.resources.phases[-1], "vlm:text")

        item1 = studio.generate(
            prompt=polished["prompt"],
            negative_prompt=polished["negative_prompt"],
            aspect_ratio="3:4",
            task_type="t2i",
            user_idea="阳光房间少女",
        )
        self.assertTrue(studio.resolve_image(item1.filename).is_file())
        self.assertEqual(stub_backend.requests[0].task_type, "character_t2i")

        item2 = studio.generate(
            prompt="Change angle to eye-level close-up smiling",
            aspect_ratio="3:4",
            task_type="edit",
            ref_paths=[studio.resolve_image(item1.filename)],
            parent_item_id=item1.item_id,
            revision_note="改成微笑特写",
        )
        self.assertEqual(stub_backend.requests[1].task_type, "keyframe_compose")
        self.assertEqual(item2.parent_item_id, item1.item_id)
        self.assertEqual(len(studio.list_history()), 2)

        # T2I ignores/strips any passed ref_paths & ref_asset_ids
        t2i_item = studio.generate(
            prompt="bamboo forest morning fog",
            task_type="t2i",
            ref_paths=[studio.resolve_image(item1.filename)],
            ref_asset_ids=["lib_ignored"],
        )
        self.assertEqual(stub_backend.requests[2].ref_image_paths, [])
        self.assertEqual(t2i_item.ref_filenames, [])
        self.assertEqual(t2i_item.ref_asset_ids, [])

        # Registry capability reporting distinguishes qwen21 vs moss
        real_img_reg, _ = build_backend_registries(self.cfg, ComfyClient(self.cfg))
        caps = real_img_reg.describe()["capabilities"]
        self.assertFalse(caps["moss"]["supports_ref_images"])
        self.assertEqual(caps["moss"]["supported_tasks"], ["t2i"])
        self.assertTrue(caps["qwen21"]["supports_ref_images"])
        self.assertIn("multi_fusion", caps["qwen21"]["supported_tasks"])

        studio.delete_item(item1.item_id)
        self.assertEqual([i.item_id for i in studio.list_history()], [t2i_item.item_id, item2.item_id])

    def test_delivery_target_prompts_and_keyframes_behavior(self) -> None:
        bible = AssetBible(
            style_anchor="warm film",
            characters=[CharacterAsset(asset_id="char_01", name="Hero", description="hero", generation_prompt="hero")],
            scenes=[SceneAsset(asset_id="scene_01", name="Room", location_desc="room", lighting_time="noon")],
        )
        intent = IntentSpec(aspect_ratio="16:9", default_shot_sec=5, target_duration_sec=10)
        raw_shots = [
            {"shot_title_zh": "镜1", "scene_id": "scene_01", "duration_sec": 5, "characters": ["char_01"], "anchor_mode": "keyframe", "action_zh": "站立挥手"},
            {"shot_title_zh": "镜2", "scene_id": "scene_01", "duration_sec": 5, "characters": ["char_01"], "anchor_mode": "prev_tail", "action_zh": "微笑转身"},
        ]
        sb_kf = validate_and_repair_storyboard(raw_shots, bible, intent, delivery_target=DeliveryTarget.KEYFRAMES)
        self.assertTrue(all(s.anchor_mode == AnchorMode.KEYFRAME.value for s in sb_kf.shots))
        self.assertTrue(all(bool(s.keyframe_prompt) for s in sb_kf.shots))

        store = ProjectStore(self.root / "projects", event_bus=self.bus)
        tools = ToolRegistry()
        engine = PipelineEngine(store, self.resources, tools, self.bus)
        executed: list[Stage] = []
        for st in (
            Stage.PHASE_A_INTENT,
            Stage.PHASE_A_PLAN,
            Stage.PHASE_B_ASSETS,
            Stage.PHASE_C_ASSET_QA,
            Stage.PHASE_C_SCRIPT_SHOTS,
            Stage.PHASE_B_KEYFRAMES,
            Stage.PHASE_D_RENDER,
            Stage.PHASE_E_ASSEMBLE,
        ):
            engine.register_stage(st, lambda _ctx, _s=st: executed.append(_s) or StageOutcome(status="completed"))

        store.create_project(
            user_prompt="prompts only test",
            run_mode=RunMode.AUTO,
            delivery_target=DeliveryTarget.PROMPTS,
            project_id="dt_prompts",
        )
        st_prompts = engine.run_project("dt_prompts")
        self.assertEqual(st_prompts.status, ProjectStatus.COMPLETED.value)
        self.assertEqual(executed, [Stage.PHASE_A_INTENT, Stage.PHASE_A_PLAN, Stage.PHASE_C_SCRIPT_SHOTS])

        executed.clear()
        store.create_project(
            user_prompt="keyframes only test",
            run_mode=RunMode.AUTO,
            delivery_target=DeliveryTarget.KEYFRAMES,
            project_id="dt_keyframes",
        )
        st_kf = engine.run_project("dt_keyframes")
        self.assertEqual(st_kf.status, ProjectStatus.COMPLETED.value)
        self.assertNotIn(Stage.PHASE_D_RENDER, executed)
        self.assertNotIn(Stage.PHASE_E_ASSEMBLE, executed)
        self.assertIn(Stage.PHASE_B_KEYFRAMES, executed)


class TestStudiosServer(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.bus = EventBus()
        self.cfg = StudioConfig(root_dir=root)
        self.store = ProjectStore(root / "projects", event_bus=self.bus)
        self.resources = _StubResources(self.cfg, self.bus)
        self.tools = ToolRegistry()
        self.engine = PipelineEngine(self.store, self.resources, self.tools, self.bus)
        for st in (
            Stage.PHASE_A_INTENT,
            Stage.PHASE_A_PLAN,
            Stage.PHASE_B_ASSETS,
            Stage.PHASE_C_ASSET_QA,
            Stage.PHASE_C_SCRIPT_SHOTS,
            Stage.PHASE_B_KEYFRAMES,
            Stage.PHASE_D_RENDER,
            Stage.PHASE_E_ASSEMBLE,
        ):
            self.engine.register_stage(st, lambda _ctx, _s=st: StageOutcome(status="completed", message=_s.value))

        self.image_backends = ImageBackendRegistry()
        self.stub_backend = _StubImageBackend()

        class _StubMossBackend(_StubImageBackend):
            name = "moss"
            backend_type = "moss"
            supports_ref_images = False
            max_ref_images = 0
            supported_studio_tasks = ("t2i",)

        self.image_backends.register("qwen21", self.stub_backend)
        self.image_backends.register("moss", _StubMossBackend())
        self.image_backends.set_routing(
            {"character_t2i": "qwen21", "character_ref": "qwen21", "scene_t2i": "qwen21", "keyframe_compose": "qwen21"}
        )
        self.vlm_client = VLMClient(self.cfg, http_session=_FakePolishVLM())
        self.library_store = LibraryStore(root / "library")
        self.image_studio = ImageStudioRuntime(
            studio_dir=root / "image_studio",
            resources=self.resources,
            image_backends=self.image_backends,
            vlm=self.vlm_client,
            config=self.cfg,
        )
        return create_app(
            config=self.cfg,
            store=self.store,
            resources=self.resources,
            engine=self.engine,
            event_bus=self.bus,
            image_backends=self.image_backends,
            vlm_client=self.vlm_client,
            library_store=self.library_store,
            image_studio=self.image_studio,
        )

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def test_library_image_studio_and_delivery_upgrade_routes(self) -> None:
        # 1. Library upload, list, update, file download
        r_up = await self.client.post(
            "/api/library/upload",
            json={
                "name": "测试角色A",
                "filename": "char_a.png",
                "data_url": _png_data_url(),
                "category": "character",
                "tags": ["都市", "女主"],
            },
        )
        self.assertEqual(r_up.status, 201)
        lib_asset = await r_up.json()
        r_list = await self.client.get("/api/library?category=character")
        self.assertEqual(r_list.status, 200)
        self.assertEqual(len((await r_list.json())["assets"]), 1)
        r_file = await self.client.get(f"/api/library/{lib_asset['asset_id']}/file")
        self.assertEqual(r_file.status, 200)

        # 2. Image Studio polish + generate + iterative edit + import to library
        r_pol = await self.client.post(
            "/api/image-studio/polish",
            json={
                "user_idea": "站姿定妆照",
                "task_type": "character_ref",
                "library_asset_ids": [lib_asset["asset_id"]],
            },
        )
        self.assertEqual(r_pol.status, 200)
        pol = await r_pol.json()
        self.assertNotIn("--ar", pol["prompt"])

        r_gen = await self.client.post(
            "/api/image-studio/generate",
            json={
                "prompt": pol["prompt"],
                "negative_prompt": pol["negative_prompt"],
                "aspect_ratio": "3:4",
                "task_type": "character_ref",
                "library_asset_ids": [lib_asset["asset_id"]],
            },
        )
        self.assertEqual(r_gen.status, 201)
        item1 = await r_gen.json()

        # Backend capability guard: moss rejects ref-based tasks with HTTP 400
        r_bad_moss = await self.client.post(
            "/api/image-studio/generate",
            json={
                "prompt": "maid portrait",
                "backend": "moss",
                "task_type": "character_ref",
                "library_asset_ids": [lib_asset["asset_id"]],
            },
        )
        self.assertEqual(r_bad_moss.status, 400)

        # Edit/Fusion/CharacterRef without references rejected with HTTP 400
        r_no_ref = await self.client.post(
            "/api/image-studio/generate",
            json={"prompt": "change outfit", "task_type": "edit"},
        )
        self.assertEqual(r_no_ref.status, 400)

        r_edit = await self.client.post(
            "/api/image-studio/generate",
            json={
                "prompt": "Smile and raise right hand waving",
                "task_type": "edit",
                "parent_item_id": item1["item_id"],
                "revision_note": "举手微笑",
            },
        )
        self.assertEqual(r_edit.status, 201)
        item2 = await r_edit.json()
        self.assertEqual(item2["parent_item_id"], item1["item_id"])

        r_hist = await self.client.get("/api/image-studio/history")
        self.assertEqual(len((await r_hist.json())["items"]), 2)

        r_imp = await self.client.post(
            "/api/library/import",
            json={"source_kind": "image_studio", "item_id": item2["item_id"], "name": "精修角色A", "category": "character"},
        )
        self.assertEqual(r_imp.status, 201)

        # 3. Project created with delivery_target="prompts" and library_asset_ids, then upgraded to "video"
        r_proj = await self.client.post(
            "/api/projects",
            json={
                "user_prompt": "仅出剧本提示词测验",
                "run_mode": "auto",
                "delivery_target": "prompts",
                "library_asset_ids": [lib_asset["asset_id"]],
                "project_id": "up_proj",
            },
        )
        self.assertEqual(r_proj.status, 201)
        proj = await r_proj.json()
        self.assertEqual(proj["delivery_target"], "prompts")
        self.assertEqual(len(self.store.list_uploaded_refs("up_proj")), 1)

        await self.client.post("/api/projects/up_proj/run")
        for _ in range(40):
            st_data = await (await self.client.get("/api/projects/up_proj")).json()
            if st_data["status"] == ProjectStatus.COMPLETED.value:
                break
            await asyncio.sleep(0.05)
        self.assertEqual(st_data["status"], ProjectStatus.COMPLETED.value)
        self.assertNotIn(Stage.PHASE_B_ASSETS.value, st_data["completed_stages"])

        r_upg = await self.client.put(
            "/api/projects/up_proj/delivery-target",
            json={"delivery_target": "video"},
        )
        self.assertEqual(r_upg.status, 200)
        upg_state = await r_upg.json()
        self.assertEqual(upg_state["delivery_target"], "video")
        self.assertEqual(upg_state["status"], ProjectStatus.CREATED.value)
        self.assertEqual(upg_state["current_stage"], Stage.PHASE_B_ASSETS.value)


class ConfigIsolationTests(unittest.TestCase):
    """Tests for data/code isolation env override and sanitized config template."""

    def test_load_config_respects_data_dir_env_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            cfg_file = tmp_root / "cfg.json"
            cfg_file.write_text('{"paths": {"projects_dir": "output/projects"}}', encoding="utf-8")
            data_dir = (tmp_root / "isolated_data").resolve()
            old_val = os.environ.get("FILM_STUDIO_DATA_DIR")
            os.environ["FILM_STUDIO_DATA_DIR"] = str(data_dir)
            try:
                cfg = load_config(cfg_file)
            finally:
                if old_val is None:
                    os.environ.pop("FILM_STUDIO_DATA_DIR", None)
                else:
                    os.environ["FILM_STUDIO_DATA_DIR"] = old_val

            self.assertEqual(cfg.projects_dir, data_dir / "projects")
            self.assertEqual(cfg.logs_dir, data_dir / "logs")
            self.assertEqual(cfg.library_dir, data_dir / "library")
            self.assertEqual(cfg.image_studio_dir, data_dir / "image_studio")

    def test_config_example_loads_cleanly_without_secrets(self) -> None:
        example_path = FILM_STUDIO_ROOT / "config.example.json"
        self.assertTrue(example_path.is_file())
        cfg = load_config(example_path)
        rv = cfg.resolved_vlm()
        self.assertEqual(rv.api_key, "")
        self.assertNotIn("ruoli", rv.base_url.lower())
