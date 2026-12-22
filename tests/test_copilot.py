"""Tests for project-wide Director Memory, remote Keyframe QA, Tail Continuity, and AI Director Copilot."""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import unittest

from aiohttp.test_utils import AioHTTPTestCase
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from film_studio.backends.base import (
    ImageBackendRegistry,
    ImageGenRequest,
    VideoBackendRegistry,
    VideoGenRequest,
)
from film_studio.config import ImageGenConfig, PathsConfig, StudioConfig, VLMConfig
from film_studio.director_copilot import DirectorCopilotRuntime, build_director_context_block
from film_studio.engine import PipelineEngine
from film_studio.events import EventBus
from film_studio.models import (
    AnchorMode,
    AssetBible,
    CharacterAsset,
    IntentSpec,
    PictureBinding,
    SceneAsset,
    ShotSpec,
    ShotStatus,
    Storyboard,
)
from film_studio.phase_bc import PhaseBCRuntime
from film_studio.phase_de import PhaseDERuntime
from film_studio.resources import ResourceOrchestrator
from film_studio.server import create_app
from film_studio.store import ProjectStore
from film_studio.tools import ToolRegistry
from film_studio.vlm_client import VLMClient


def _save_png(dest: Path, color=(90, 140, 210), size=(64, 64)) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(dest, format="PNG")
    return dest


class _MockHTTPResp:
    def __init__(self, payload: dict) -> None:
        self.status_code = 200
        self.ok = True
        self._payload = payload
        self.text = json.dumps(payload, ensure_ascii=False)

    def json(self) -> dict:
        return self._payload


class _ScriptedSession:
    def __init__(self, contents: list[dict]) -> None:
        self.contents = list(contents)
        self.calls: list[dict] = []

    def post(self, url: str, headers=None, json=None, timeout=None):
        self.calls.append(json or {})
        obj = self.contents.pop(0) if self.contents else {}
        return _MockHTTPResp(
            {"choices": [{"message": {"content": __import__("json").dumps(obj, ensure_ascii=False)}}]}
        )


class _FakeResources(ResourceOrchestrator):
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


class _FakeImageBackend:
    name = "qwen21"
    backend_type = "qwen21"
    supports_ref_images = True
    max_ref_images = 4
    supported_studio_tasks = ("t2i", "character_ref", "multi_fusion", "edit")

    def __init__(self) -> None:
        self.requests: list[ImageGenRequest] = []

    def generate(self, req: ImageGenRequest) -> Path:
        self.requests.append(req)
        return _save_png(req.dest_path, color=(120, 180, 140), size=(req.width, req.height))


class _FakeVideoBackend:
    name = "minimax_h3"
    backend_type = "minimax_h3"

    def __init__(self) -> None:
        self.requests: list[VideoGenRequest] = []

    def generate(self, req: VideoGenRequest) -> Path:
        self.requests.append(req)
        req.dest_path.parent.mkdir(parents=True, exist_ok=True)
        req.dest_path.write_bytes(b"FAKE_MP4")
        return req.dest_path


class TestDirectorMemoryAndSupervision(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.bus = EventBus()
        self.store = ProjectStore(self.root / "projects", event_bus=self.bus)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _remote_cfg(self) -> StudioConfig:
        return StudioConfig(
            root_dir=self.root,
            paths=PathsConfig(projects_dir=self.root / "projects"),
            vlm=VLMConfig(
                mode="remote",
                active_preset="remote_openai",
                presets={
                    "remote_openai": {
                        "mode": "remote",
                        "base_url": "https://api.example.invalid/v1",
                        "api_key": "sk-test",
                        "model": "grok-4.7",
                        "supports_vision": True,
                        "response_format_mode": "json_object",
                    }
                },
            ),
            image_gen=ImageGenConfig(qa_pass_score=7),
        )

    def _seed_project(self, pid: str = "p_ctx") -> Path:
        self.store.create_project(user_prompt="竹林剑客清晨练剑", title="竹林剑影", project_id=pid)
        pdir = self.store.project_dir(pid)
        char_img = _save_png(pdir / "assets" / "characters" / "char_01.png")
        scene_img = _save_png(pdir / "assets" / "scenes" / "scene_01.png")
        bible = AssetBible(
            style_anchor="natural daylight live action",
            characters=[
                CharacterAsset(
                    asset_id="char_01",
                    name="林清",
                    description="身着月白长衫的年轻剑客",
                    generation_prompt="young swordsman in white robe",
                    image_path=str(char_img),
                )
            ],
            scenes=[
                SceneAsset(
                    asset_id="scene_01",
                    name="晨雾竹林",
                    location_desc="青石阶与翠竹小径",
                    lighting_time="morning mist sunlight",
                    generation_prompt="bamboo forest stone path, empty scene, no people, no characters",
                    image_path=str(scene_img),
                )
            ],
        )
        self.store.save_asset_bible(pid, bible)
        self.store.save_intent(
            pid,
            IntentSpec(title="竹林剑影", summary="青年在晨雾竹林缓步持剑起身", aspect_ratio="16:9", target_duration_sec=10.0),
        )
        sb = Storyboard(
            aspect_ratio="16:9",
            estimated_total_sec=10.0,
            shots=[
                ShotSpec(
                    shot_id=1,
                    shot_title_zh="竹林起势",
                    scene_id="scene_01",
                    characters=["char_01"],
                    duration_sec=5.0,
                    anchor_mode=AnchorMode.KEYFRAME,
                    keyframe_prompt="Eye-level medium shot of <char_01> standing in <scene_01>",
                    start_state_zh="char_01立于青石阶",
                    action_zh="双手提剑缓步向前",
                    end_state_zh="持剑停步凝视前方",
                    camera_and_audio_zh="平视中景缓推，风吹竹叶沙沙声",
                    h3_prompt="Shot 1 prompt",
                    picture_bindings=[
                        PictureBinding(slot=1, asset_id="scene_01", role="scene"),
                        PictureBinding(slot=2, asset_id="char_01", role="character"),
                    ],
                ),
                ShotSpec(
                    shot_id=2,
                    shot_title_zh="接力出剑",
                    scene_id="scene_01",
                    characters=["char_01"],
                    duration_sec=5.0,
                    anchor_mode=AnchorMode.PREV_TAIL,
                    start_state_zh="双手持剑立于阶前",
                    action_zh="右手顺势平推剑锋向前迈步",
                    end_state_zh="定格侧身持剑",
                    camera_and_audio_zh="侧面跟拍，风声与衣袂声",
                    h3_prompt="subject_definitions:\n<Subject 1> is char_01\ndetailed_description:\n[Shot 1] <Subject 1> stands straight and thrusts forward.",
                    picture_bindings=[PictureBinding(slot=1, asset_id="char_01", role="character")],
                ),
            ],
        )
        self.store.save_storyboard(pid, sb)
        return pdir

    def test_director_memory_dedup_context_and_vlm_history_messages(self) -> None:
        self._seed_project("p_mem")
        self.store.record_director_note("p_mem", "始终保持平视中景")
        self.store.record_director_note("p_mem", "始终保持平视中景")
        self.store.record_director_note("p_mem", "统一冷调晨光", category="style")
        self.store.record_continuity_note("p_mem", "shot_01_tail", "右手已抬至胸前持剑")

        mem = self.store.load_director_memory("p_mem")
        self.assertEqual(mem.user_preferences, ["始终保持平视中景"])
        self.assertEqual(mem.style_rules, ["统一冷调晨光"])

        ctx = build_director_context_block(self.store, "p_mem", enabled=True)
        self.assertIn("始终保持平视中景", ctx)
        self.assertIn("统一冷调晨光", ctx)
        self.assertIn("右手已抬至胸前持剑", ctx)
        self.assertEqual(build_director_context_block(self.store, "p_mem", enabled=False), "")

        sess = _ScriptedSession([{"ok": True}])
        client = VLMClient(self._remote_cfg(), http_session=sess)
        client.chat_json(
            system_prompt="sys",
            user_text="latest turn",
            schema_name="demo",
            json_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
            history_messages=[
                {"role": "user", "content": "turn 1 user"},
                {"role": "assistant", "content": "turn 1 assistant"},
            ],
        )
        msgs = sess.calls[0]["messages"]
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "user"])
        self.assertEqual(msgs[1]["content"], "turn 1 user")
        self.assertEqual(msgs[2]["content"], "turn 1 assistant")

    def test_remote_keyframe_qa_retries_and_skips_in_local_mode(self) -> None:
        self._seed_project("p_kf")
        cfg = self._remote_cfg()
        cfg.vlm.enable_clip_qa = False
        sess = _ScriptedSession(
            [
                {
                    "passed": False,
                    "score": 4,
                    "issues": ["人物握剑手势歪斜"],
                    "fix_prompt": "Medium eye-level shot of 图2 holding sword steadily inside 图1 misty bamboo path",
                    "observation_zh": "图2穿白袍站在青石阶右侧，双手握剑。",
                }
            ]
        )
        res = _FakeResources(cfg, self.bus)
        img_reg = ImageBackendRegistry()
        fake_img = _FakeImageBackend()
        img_reg.register("qwen21", fake_img)
        img_reg.set_routing({"keyframe_compose": "qwen21"})

        rt = PhaseBCRuntime(
            store=self.store,
            resources=res,
            image_backends=img_reg,
            vlm=VLMClient(cfg, http_session=sess),
            config=cfg,
        )
        out = rt.compose_shot_keyframe("p_kf", shot_ids=[1], force=True)
        self.assertEqual(out["composed"], [1])
        self.assertEqual(len(sess.calls), 1)
        # First compose + 1 QA-triggered retry compose
        self.assertEqual(len(fake_img.requests), 2)
        sb = self.store.load_storyboard("p_kf")
        assert sb is not None
        self.assertIn("holding sword steadily", sb.shots[0].keyframe_prompt)
        self.assertIn("自动修正重绘", sb.shots[0].qa_notes)
        mem = self.store.load_director_memory("p_kf")
        self.assertIn("shot_01_keyframe", mem.continuity_notes)

        # In local mode, keyframe QA is skipped completely
        local_cfg = StudioConfig(root_dir=self.root, paths=PathsConfig(projects_dir=self.root / "projects"))
        sess_local = _ScriptedSession([])
        fake_img2 = _FakeImageBackend()
        img_reg2 = ImageBackendRegistry()
        img_reg2.register("qwen21", fake_img2)
        img_reg2.set_routing({"keyframe_compose": "qwen21"})
        rt_local = PhaseBCRuntime(
            store=self.store,
            resources=_FakeResources(local_cfg, self.bus),
            image_backends=img_reg2,
            vlm=VLMClient(local_cfg, http_session=sess_local),
            config=local_cfg,
        )
        rt_local.compose_shot_keyframe("p_kf", shot_ids=[1], force=True)
        self.assertEqual(len(sess_local.calls), 0)
        self.assertEqual(len(fake_img2.requests), 1)

    def test_remote_tail_continuity_adjusts_h3_prompt(self) -> None:
        pdir = self._seed_project("p_tail")
        sb = self.store.load_storyboard("p_tail")
        assert sb is not None
        tail_png = _save_png(pdir / "keyframes" / "last_frame_01.png")
        sb.shots[0].last_frame_path = str(tail_png)
        sb.shots[0].status = ShotStatus.RENDERED
        self.store.save_storyboard("p_tail", sb)

        cfg = self._remote_cfg()
        cfg.vlm.enable_clip_qa = False
        sess = _ScriptedSession(
            [
                {
                    "tail_observation_zh": "char_01在上一镜末尾已向右转身半步并举剑齐眉。",
                    "needs_adjustment": True,
                    "adjusted_h3_prompt": "subject_definitions:\n<Subject 1> is char_01\ndetailed_description:\n[Shot 1] Starting with sword raised at brow level from the previous frame, <Subject 1> turns smoothly and steps forward.",
                    "adjustment_note_zh": "将起势从站立改为举剑齐眉衔接。",
                }
            ]
        )
        vid_reg = VideoBackendRegistry()
        fake_vid = _FakeVideoBackend()
        vid_reg.register("minimax_h3", fake_vid)

        # Patch extract_last_frame inside phase_de so fake MP4 bytes succeed cleanly
        import film_studio.phase_de as phase_de_mod

        orig_extract = phase_de_mod.extract_last_frame
        phase_de_mod.extract_last_frame = lambda _mp4, out_png, _ff: _save_png(out_png)
        try:
            rt = PhaseDERuntime(
                store=self.store,
                resources=_FakeResources(cfg, self.bus),
                video_backends=vid_reg,
                config=cfg,
                vlm_client=VLMClient(cfg, http_session=sess),
            )
            rt.render_h3_shot("p_tail", shot_ids=[2], force=True)
        finally:
            phase_de_mod.extract_last_frame = orig_extract

        self.assertEqual(len(sess.calls), 1)
        self.assertIn("sword raised at brow level", fake_vid.requests[0].prompt)
        sb_after = self.store.load_storyboard("p_tail")
        assert sb_after is not None
        self.assertIn("尾帧接力微调", sb_after.shots[1].qa_notes)
        mem = self.store.load_director_memory("p_tail")
        self.assertIn("已向右转身半步", mem.continuity_notes.get("shot_01_tail", ""))


class TestCopilotServerRoutes(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.bus = EventBus()
        self.cfg = StudioConfig(
            root_dir=root,
            paths=PathsConfig(projects_dir=root / "projects"),
            vlm=VLMConfig(
                mode="remote",
                active_preset="remote_openai",
                presets={
                    "remote_openai": {
                        "mode": "remote",
                        "base_url": "https://api.example.invalid/v1",
                        "api_key": "sk-test",
                        "model": "grok-4.7",
                        "supports_vision": True,
                        "response_format_mode": "json_object",
                    }
                },
            ),
        )
        self.store = ProjectStore(root / "projects", event_bus=self.bus)
        self.resources = _FakeResources(self.cfg, self.bus)
        self.engine = PipelineEngine(self.store, self.resources, ToolRegistry(), self.bus)
        self.vlm_sess = _ScriptedSession(
            [
                {
                    "reply_zh": "已为你把第 1 镜改为低机位仰拍，并记住了全片保留自然侧光。",
                    "memory_notes": ["全片保持自然侧光，避免正平打光"],
                    "shot_updates": [
                        {
                            "shot_id": 1,
                            "shot_title_zh": "低机位竹林举剑",
                            "start_state_zh": "",
                            "action_zh": "低机位仰拍下char_01迈步抬剑指向前方",
                            "end_state_zh": "",
                            "camera_and_audio_zh": "低角度仰拍缓推，风吹竹叶沙沙声",
                            "keyframe_prompt": "Low-angle upward shot of <char_01> stepping onto <scene_01> stone path",
                            "h3_body_en": "Low-angle upward shot inside <scene_01> as <char_01> steps forward and raises the sword smoothly.",
                            "soundscape_en": "Wind rustling bamboo leaves and footsteps on stone.",
                            "music_en": "N/A",
                        }
                    ],
                    "asset_updates": [
                        {
                            "asset_id": "char_01",
                            "description": "身着月白暗纹长衫的年轻剑客",
                            "generation_prompt": "young swordsman in white textured robe --ar 3:4",
                        }
                    ],
                    "script_update_md": "",
                }
            ]
        )
        self.vlm_client = VLMClient(self.cfg, http_session=self.vlm_sess)
        return create_app(
            config=self.cfg,
            store=self.store,
            resources=self.resources,
            engine=self.engine,
            event_bus=self.bus,
            vlm_client=self.vlm_client,
        )

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def test_copilot_chat_batch_updates_memory_and_vlm_toggles(self) -> None:
        # 1. Seed project with bible and shot
        self.store.create_project(user_prompt="竹林剑客", title="测试片", project_id="cp_01")
        self.store.save_asset_bible(
            "cp_01",
            AssetBible(
                style_anchor="natural daylight",
                characters=[CharacterAsset(asset_id="char_01", name="林清", description="白衫剑客", generation_prompt="white robe")],
                scenes=[SceneAsset(asset_id="scene_01", name="竹林", location_desc="青石阶", lighting_time="morning", generation_prompt="bamboo")],
            ),
        )
        self.store.save_storyboard(
            "cp_01",
            Storyboard(
                aspect_ratio="16:9",
                shots=[
                    ShotSpec(
                        shot_id=1,
                        shot_title_zh="初始镜头",
                        scene_id="scene_01",
                        characters=["char_01"],
                        duration_sec=5.0,
                        anchor_mode=AnchorMode.KEYFRAME,
                        keyframe_prompt="initial kf",
                        h3_prompt="initial h3",
                        picture_bindings=[
                            PictureBinding(slot=1, asset_id="scene_01", role="scene"),
                            PictureBinding(slot=2, asset_id="char_01", role="character"),
                        ],
                    )
                ],
            ),
        )

        # 2. Chat with copilot
        r_chat = await self.client.post(
            "/api/projects/cp_01/copilot/chat",
            json={"message": "把第1镜改成低机位仰拍，并且记住全片用自然侧光"},
        )
        self.assertEqual(r_chat.status, 200)
        body = await r_chat.json()
        self.assertEqual(body["updated_shots"], [1])
        self.assertEqual(body["updated_assets"], ["char_01"])
        self.assertIn("全片保持自然侧光，避免正平打光", body["memory"]["user_preferences"])
        self.assertEqual(len(body["memory"]["chat_history"]), 2)

        # Verify H3 6-section compiled & asset sanitized
        sb = self.store.load_storyboard("cp_01")
        assert sb is not None
        self.assertEqual(sb.shots[0].shot_title_zh, "低机位竹林举剑")
        self.assertIn("subject_definitions:", sb.shots[0].h3_prompt)
        self.assertIn("Low-angle upward shot", sb.shots[0].h3_prompt)
        bible = self.store.load_asset_bible("cp_01")
        assert bible is not None
        self.assertNotIn("--ar", bible.characters[0].generation_prompt)

        # 3. GET /copilot & DELETE memory scope=chat preserves preferences
        r_get = await self.client.get("/api/projects/cp_01/copilot")
        self.assertEqual(r_get.status, 200)
        r_del = await self.client.delete("/api/projects/cp_01/copilot/memory?scope=chat")
        self.assertEqual(r_del.status, 200)
        del_mem = (await r_del.json())["memory"]
        self.assertEqual(del_mem["chat_history"], [])
        self.assertIn("全片保持自然侧光，避免正平打光", del_mem["user_preferences"])

        # 4. Toggle persistence in PUT /api/vlm
        r_vlm = await self.client.put(
            "/api/vlm",
            json={
                "enable_director_memory": False,
                "enable_keyframe_qa": False,
                "enable_tail_continuity": True,
            },
        )
        self.assertEqual(r_vlm.status, 200)
        vlm_data = await r_vlm.json()
        self.assertFalse(vlm_data["enable_director_memory"])
        self.assertFalse(vlm_data["enable_keyframe_qa"])
        self.assertTrue(vlm_data["enable_tail_continuity"])
