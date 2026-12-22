"""Tests for plot-important PropAsset workflow and extended VLM visual QA (props, keyframes, clips, image studio)."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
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
from film_studio.engine import PipelineEngine
from film_studio.events import EventBus
from film_studio.image_studio import ImageStudioRuntime
from film_studio.models import (
    AnchorMode,
    AssetBible,
    AssetStatus,
    CharacterAsset,
    IntentSpec,
    PictureBinding,
    PropAsset,
    SceneAsset,
    ShotSpec,
    ShotStatus,
    Stage,
    Storyboard,
)
from film_studio.phase_a import PhaseARuntime, validate_and_repair_storyboard
from film_studio.phase_bc import PhaseBCRuntime, normalize_qa_score, register_phase_bc_runtime
from film_studio.prompts import PROP_QA_SYSTEM_PROMPT
from film_studio.phase_de import PhaseDERuntime, extract_clip_sample_frames
from film_studio.resources import ResourceOrchestrator
from film_studio.server import create_app
from film_studio.store import ProjectStore
from film_studio.tools import ToolRegistry
from film_studio.vlm_client import VLMClient

def _find_ffmpeg() -> Path:
    local = Path(__file__).resolve().parents[2] / "runtime" / "ffmpeg" / "bin" / "ffmpeg.exe"
    if local.is_file():
        return local
    found = shutil.which("ffmpeg")
    return Path(found) if found else local


REAL_FFMPEG = _find_ffmpeg()


def _save_png(dest: Path, color=(120, 160, 200), size=(64, 64)) -> Path:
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
            {"choices": [{"message": {"content": json_dumps(obj)}}]}
        )


def json_dumps(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False)


class _StubResources(ResourceOrchestrator):
    def __init__(self, cfg: StudioConfig, bus: EventBus) -> None:
        super().__init__(
            cfg,
            event_bus=bus,
            auto_cleanup=False,
            ram_probe_fn=lambda: 18.0,
            gpu_probe_fn=lambda: (16303, 14500, 1803),
        )

    def ensure_vlm_phase(self, profile="text", **kwargs):
        return self.snapshot()

    def ensure_comfy_phase(self, workload="image", **kwargs):
        return self.snapshot()

    def guard_resources(self, **kwargs):
        return self.snapshot()


class _StubImageBackend:
    name = "qwen21"
    backend_type = "qwen21"
    supports_ref_images = True
    max_ref_images = 4
    supported_studio_tasks = ("t2i", "character_ref", "multi_fusion", "edit")

    def __init__(self) -> None:
        self.requests: list[ImageGenRequest] = []

    def generate(self, req: ImageGenRequest) -> Path:
        self.requests.append(req)
        return _save_png(req.dest_path, size=(min(req.width, 128), min(req.height, 128)))


class _StubVideoBackend:
    name = "minimax_h3"
    backend_type = "minimax_h3"

    def __init__(self, ffmpeg_bin: Path | None = None, colors: list[str] | None = None) -> None:
        self.requests: list[VideoGenRequest] = []
        self.ffmpeg_bin = ffmpeg_bin
        self.colors = list(colors) if colors else ["green"]

    def generate(self, req: VideoGenRequest) -> Path:
        idx = len(self.requests)
        self.requests.append(req)
        req.dest_path.parent.mkdir(parents=True, exist_ok=True)
        color = self.colors[min(idx, len(self.colors) - 1)]
        if self.ffmpeg_bin and self.ffmpeg_bin.is_file():
            subprocess.run(
                [
                    str(self.ffmpeg_bin),
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    f"color=c={color}:s=160x90:d=0.8:r=24",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(req.dest_path),
                ],
                check=True,
                capture_output=True,
            )
        else:
            req.dest_path.write_bytes(f"FAKE_MP4_{color}_{idx}".encode("utf-8"))
        return req.dest_path


class TestPropsAndExtendedVisualQA(unittest.TestCase):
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
            paths=PathsConfig(
                projects_dir=self.root / "projects",
                ffmpeg_bin=REAL_FFMPEG,
            ),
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

    def test_prop_extraction_binding_generation_qa_and_h3_compile(self) -> None:
        cfg = StudioConfig(root_dir=self.root, paths=PathsConfig(projects_dir=self.root / "projects"))
        res = _StubResources(cfg, self.bus)
        state = self.store.create_project(user_prompt="侦探拿起铜制怀表查看刻度", title="怀表谜案", project_id="p_prop")
        self.store.save_intent(
            "p_prop",
            IntentSpec(title="怀表谜案", aspect_ratio="16:9", target_duration_sec=5.0),
        )

        # Phase A extracts prop_01 with isolated studio prompt suffix
        sess = _ScriptedSession(
            [
                {
                    "style_anchor": "warm daylight live action",
                    "characters": [
                        {
                            "asset_id": "char_01",
                            "name": "陈墨",
                            "description": "穿深灰风衣的侦探",
                            "visual_traits": "短发，深灰风衣",
                            "generation_prompt": "detective in dark grey trench coat",
                            "uses_upload_index": 0,
                        }
                    ],
                    "scenes": [
                        {
                            "asset_id": "scene_01",
                            "name": "书房",
                            "location_desc": "木桌与台灯的书房",
                            "lighting_time": "warm evening lamp light",
                            "spatial_layout": "wooden desk foreground",
                            "fixed_props": ["desk lamp"],
                            "generation_prompt": "study room interior with desk lamp",
                        }
                    ],
                    "props": [
                        {
                            "asset_id": "prop_01",
                            "name": "雕花铜怀表",
                            "description": "金色做旧雕花黄铜怀表，罗马数字白色表盘",
                            "owner_or_scene": "char_01",
                            "generation_prompt": "antique engraved brass pocket watch with Roman numerals --ar 1:1",
                            "uses_upload_index": 0,
                        }
                    ],
                    "audios": [],
                    "script_markdown": "## Scene 1 [scene_01]\n[char_01] 拿起怀表。",
                }
            ]
        )
        phase_a = PhaseARuntime(store=self.store, resources=res, vlm=VLMClient(cfg, http_session=sess), tools=ToolRegistry())
        phase_a.write_script_and_bibles("p_prop")
        bible = self.store.load_asset_bible("p_prop")
        assert bible is not None
        self.assertEqual(len(bible.props), 1)
        self.assertEqual(bible.props[0].asset_id, "prop_01")
        self.assertIn("isolated single object", bible.props[0].generation_prompt)
        self.assertNotIn("--ar", bible.props[0].generation_prompt)

        # Validate storyboard binds prop_01 into PictureBinding(role="prop") & 6-section H3 prompt
        intent = self.store.load_intent("p_prop")
        assert intent is not None
        sb = validate_and_repair_storyboard(
            [
                {
                    "shot_title_zh": "拿起怀表",
                    "scene_id": "scene_01",
                    "duration_sec": 5,
                    "characters": ["char_01"],
                    "props": ["prop_01"],
                    "anchor_mode": "keyframe",
                    "keyframe_prompt": "Medium shot in <scene_01> of <char_01> reaching for <prop_01> on wooden desk",
                    "start_state_zh": "char_01坐在桌前，桌上放着prop_01",
                    "action_zh": "char_01伸手拿起prop_01翻开表盖",
                    "end_state_zh": "手持打开的prop_01注视表盘",
                    "dialogue": "",
                    "speaker": "",
                    "audio_mode": "ambient_only",
                    "camera_and_audio_zh": "平视中景缓推，清脆金属弹开声",
                    "h3_prompt": "In <scene_01>, <char_01> picks up <prop_01> and flips open its brass lid.",
                    "soundscape_en": "Crisp metallic click of the pocket watch.",
                    "music_en": "N/A",
                }
            ],
            bible,
            intent,
        )
        self.store.save_storyboard("p_prop", sb)
        roles = [(b.asset_id, b.role) for b in sb.shots[0].picture_bindings]
        self.assertEqual(roles, [("char_01", "character"), ("prop_01", "prop"), ("scene_01", "scene")])
        self.assertEqual(sb.shots[0].props, ["prop_01"])
        self.assertIn("is the key prop (雕花铜怀表)", sb.shots[0].h3_prompt)

        # Phase B/C prop generation -> Prop QA fails once with unwanted hand -> regenerates -> passes!
        fake_img = _StubImageBackend()
        img_reg = ImageBackendRegistry()
        for t in ("character_t2i", "character_ref", "scene_t2i", "keyframe_compose"):
            img_reg.register(t, fake_img)
        qa_sess = _ScriptedSession(
            [
                # char_01 pass, scene_01 pass, prop_01 fail (has hand)
                {"passed": True, "score": 9, "consistency_score": 9, "quality_score": 9, "has_unwanted_people": False, "issues": [], "fix_prompt": ""},
                {"passed": True, "score": 9, "consistency_score": 9, "quality_score": 9, "has_unwanted_people": False, "issues": [], "fix_prompt": ""},
                {"passed": False, "score": 4, "consistency_score": 6, "quality_score": 4, "has_unwanted_people": True, "issues": ["出现人手握持"], "fix_prompt": "antique engraved brass pocket watch"},
                # bounce-back prop_01 re-QA passes
                {"passed": True, "score": 9, "consistency_score": 9, "quality_score": 9, "has_unwanted_people": False, "issues": [], "fix_prompt": ""},
            ]
        )
        rt_bc = PhaseBCRuntime(
            store=self.store,
            resources=res,
            image_backends=img_reg,
            vlm=VLMClient(cfg, http_session=qa_sess),
            config=cfg,
        )
        rt_bc.generate_character_assets("p_prop")
        rt_bc.generate_scene_assets("p_prop")
        rt_bc.generate_prop_assets("p_prop")
        qa1 = rt_bc.inspect_visual_asset("p_prop")
        self.assertEqual(qa1["failed_ids"], ["prop_01"])
        bible_mid = self.store.load_asset_bible("p_prop")
        assert bible_mid is not None
        self.assertEqual(bible_mid.props[0].status, AssetStatus.QA_FAILED.value)
        self.assertIn("isolated single object", bible_mid.props[0].generation_prompt)

        rt_bc.generate_prop_assets("p_prop")
        qa2 = rt_bc.inspect_visual_asset("p_prop")
        self.assertTrue(qa2["all_passed"])
        bible_done = self.store.load_asset_bible("p_prop")
        assert bible_done is not None
        self.assertEqual(bible_done.props[0].qa_score, 9)

        # Keyframe compose receives scene + char + prop (3 ref images)
        rt_bc.compose_shot_keyframe("p_prop", shot_ids=[1], force=True)
        last_kf_req = fake_img.requests[-1]
        self.assertEqual(last_kf_req.task_type, "keyframe_compose")
        self.assertEqual(len(last_kf_req.ref_image_paths), 3)
        self.assertTrue(any("prop_01" in str(p) for p in last_kf_req.ref_image_paths))

        # Phase D render receives char + prop + scene (3 ref images)
        fake_vid = _StubVideoBackend()
        vid_reg = VideoBackendRegistry()
        vid_reg.register("minimax_h3", fake_vid)
        import film_studio.phase_de as pde_mod

        orig_ex = pde_mod.extract_last_frame
        pde_mod.extract_last_frame = lambda _m, out_png, _f: _save_png(out_png)
        try:
            rt_de = PhaseDERuntime(store=self.store, resources=res, video_backends=vid_reg, config=cfg)
            rt_de.render_h3_shot("p_prop", shot_ids=[1], force=True)
        finally:
            pde_mod.extract_last_frame = orig_ex
        self.assertEqual(len(fake_vid.requests[0].ref_image_paths), 3)
        self.assertTrue(any("prop_01" in str(p) for p in fake_vid.requests[0].ref_image_paths))

    @unittest.skipUnless(REAL_FFMPEG.is_file(), "Real FFmpeg required for multi-frame clip sampling test")
    def test_remote_clip_qa_samples_frames_and_scores_shot(self) -> None:
        cfg = self._remote_cfg()
        res = _StubResources(cfg, self.bus)
        self.store.create_project(user_prompt="剑客挥剑", title="ClipQA", project_id="p_clip")
        self.store.save_asset_bible(
            "p_clip",
            AssetBible(
                characters=[CharacterAsset(asset_id="char_01", name="林", description="剑客")],
                scenes=[SceneAsset(asset_id="scene_01", name="竹林", location_desc="竹径")],
            ),
        )
        self.store.save_storyboard(
            "p_clip",
            Storyboard(
                aspect_ratio="16:9",
                shots=[
                    ShotSpec(
                        shot_id=1,
                        shot_title_zh="挥剑",
                        scene_id="scene_01",
                        characters=["char_01"],
                        duration_sec=5.0,
                        anchor_mode=AnchorMode.REF_ONLY,
                        action_zh="拔剑横扫",
                        h3_prompt="h3",
                    )
                ],
            ),
        )
        sess = _ScriptedSession(
            [
                {
                    "passed": True,
                    "score": 8,
                    "issues": ["收势略有余晃"],
                    "fix_hint_zh": "结尾定格手臂更稳",
                    "observation_zh": "角色在中段完成横扫挥剑并在末尾站稳收剑。",
                }
            ]
        )
        vid_reg = VideoBackendRegistry()
        vid_reg.register("minimax_h3", _StubVideoBackend(ffmpeg_bin=REAL_FFMPEG))
        rt_de = PhaseDERuntime(
            store=self.store,
            resources=res,
            video_backends=vid_reg,
            config=cfg,
            vlm_client=VLMClient(cfg, http_session=sess),
        )
        rt_de.render_h3_shot("p_clip", shot_ids=[1], force=True)

        self.assertEqual(len(sess.calls), 1)
        # Ensure up to 3 sampled frames were sent as multimodal image parts
        msg_content = sess.calls[0]["messages"][-1]["content"]
        img_parts = [c for c in msg_content if isinstance(c, dict) and c.get("type") == "image_url"]
        self.assertGreaterEqual(len(img_parts), 2)

        sb = self.store.load_storyboard("p_clip")
        assert sb is not None
        self.assertEqual(sb.shots[0].qa_score, 8)
        self.assertIn("视频QA", sb.shots[0].qa_notes)
        mem = self.store.load_director_memory("p_clip")
        self.assertIn("shot_01_clip_qa", mem.continuity_notes)

    @unittest.skipUnless(REAL_FFMPEG.is_file(), "Real FFmpeg required for clip retry tests")
    def test_clip_qa_default_zero_retries_does_not_rerender(self) -> None:
        cfg = self._remote_cfg()
        self.assertEqual(cfg.vlm.max_clip_retries, 0)
        res = _StubResources(cfg, self.bus)
        self.store.create_project(user_prompt="单次质检不重抽", title="NoRetry", project_id="p_noretry")
        self.store.save_asset_bible(
            "p_noretry",
            AssetBible(
                characters=[CharacterAsset(asset_id="char_01", name="林", description="角色")],
                scenes=[SceneAsset(asset_id="scene_01", name="房间", location_desc="室内")],
            ),
        )
        self.store.save_storyboard(
            "p_noretry",
            Storyboard(
                aspect_ratio="16:9",
                shots=[
                    ShotSpec(
                        shot_id=1,
                        shot_title_zh="动作镜头",
                        scene_id="scene_01",
                        characters=["char_01"],
                        duration_sec=5.0,
                        anchor_mode=AnchorMode.REF_ONLY,
                        action_zh="推门",
                        h3_prompt="Initial prompt",
                        seed=10,
                    )
                ],
            ),
        )
        sess = _ScriptedSession(
            [
                {
                    "passed": False,
                    "score": 5,
                    "issues": ["动作未完成"],
                    "fix_hint_zh": "补全推门动作",
                    "observation_zh": "手停在门把。",
                }
            ]
        )
        fake_vid = _StubVideoBackend(ffmpeg_bin=REAL_FFMPEG)
        vid_reg = VideoBackendRegistry()
        vid_reg.register("minimax_h3", fake_vid)
        rt_de = PhaseDERuntime(
            store=self.store,
            resources=res,
            video_backends=vid_reg,
            config=cfg,
            vlm_client=VLMClient(cfg, http_session=sess),
        )
        rt_de.render_h3_shot("p_noretry", shot_ids=[1], force=True)
        self.assertEqual(len(fake_vid.requests), 1)
        self.assertEqual(len(sess.calls), 1)
        sb = self.store.load_storyboard("p_noretry")
        assert sb is not None
        self.assertEqual(sb.shots[0].qa_score, 5)

    @unittest.skipUnless(REAL_FFMPEG.is_file(), "Real FFmpeg required for clip retry tests")
    def test_clip_qa_bounded_retry_improves_and_stops_on_pass(self) -> None:
        cfg = self._remote_cfg()
        cfg.vlm.max_clip_retries = 2
        res = _StubResources(cfg, self.bus)
        events: list = []
        unsub = self.bus.subscribe_sync(lambda ev: events.append(ev), project_id="p_retry_ok")
        self.addCleanup(unsub)
        self.store.create_project(user_prompt="有界重试达标停机", title="RetryPass", project_id="p_retry_ok")
        self.store.save_asset_bible(
            "p_retry_ok",
            AssetBible(
                characters=[CharacterAsset(asset_id="char_01", name="林", description="角色")],
                scenes=[SceneAsset(asset_id="scene_01", name="房间", location_desc="室内")],
            ),
        )
        self.store.save_storyboard(
            "p_retry_ok",
            Storyboard(
                aspect_ratio="16:9",
                shots=[
                    ShotSpec(
                        shot_id=1,
                        shot_title_zh="举杯",
                        scene_id="scene_01",
                        characters=["char_01"],
                        duration_sec=5.0,
                        anchor_mode=AnchorMode.REF_ONLY,
                        action_zh="举杯微笑",
                        h3_prompt="Original H3 prompt",
                        seed=100,
                    )
                ],
            ),
        )
        sess = _ScriptedSession(
            [
                {
                    "passed": False,
                    "score": 5,
                    "issues": ["杯子未抬高"],
                    "fix_hint_zh": "让人物明确把杯子抬到胸口高度",
                    "observation_zh": "第1版杯子停在桌面。",
                },
                {
                    "passed": True,
                    "score": 8,
                    "issues": [],
                    "fix_hint_zh": "",
                    "observation_zh": "第2版举杯到位。",
                },
            ]
        )
        fake_vid = _StubVideoBackend(ffmpeg_bin=REAL_FFMPEG, colors=["green", "blue"])
        vid_reg = VideoBackendRegistry()
        vid_reg.register("minimax_h3", fake_vid)
        rt_de = PhaseDERuntime(
            store=self.store,
            resources=res,
            video_backends=vid_reg,
            config=cfg,
            vlm_client=VLMClient(cfg, http_session=sess),
        )
        rt_de.render_h3_shot("p_retry_ok", shot_ids=[1], force=True)

        self.assertEqual(len(fake_vid.requests), 2)
        self.assertEqual(fake_vid.requests[0].seed, 100)
        self.assertEqual(fake_vid.requests[1].seed, 101)
        self.assertIn("[QA Retry #1 Corrections]: 让人物明确把杯子抬到胸口高度", fake_vid.requests[1].prompt)

        sb = self.store.load_storyboard("p_retry_ok")
        assert sb is not None
        self.assertEqual(sb.shots[0].qa_score, 8)
        self.assertEqual(sb.shots[0].seed, 101)
        retry_events = [
            e for e in self.store.read_events("p_retry_ok")
            if e.event_type == "shot.qa_retry"
        ]
        self.assertEqual(len(retry_events), 1)
        self.assertTrue(any(e.event_type == "shot.qa_retry" for e in events))

    @unittest.skipUnless(REAL_FFMPEG.is_file(), "Real FFmpeg required for clip retry tests")
    def test_clip_qa_retry_restores_best_scoring_clip_when_later_attempt_regresses(self) -> None:
        cfg = self._remote_cfg()
        cfg.vlm.max_clip_retries = 1
        res = _StubResources(cfg, self.bus)
        self.store.create_project(user_prompt="重试变差回退最优", title="RetryBest", project_id="p_retry_best")
        self.store.save_asset_bible(
            "p_retry_best",
            AssetBible(
                characters=[CharacterAsset(asset_id="char_01", name="林", description="角色")],
                scenes=[SceneAsset(asset_id="scene_01", name="街道", location_desc="室外")],
            ),
        )
        self.store.save_storyboard(
            "p_retry_best",
            Storyboard(
                aspect_ratio="16:9",
                shots=[
                    ShotSpec(
                        shot_id=1,
                        shot_title_zh="回头",
                        scene_id="scene_01",
                        characters=["char_01"],
                        duration_sec=5.0,
                        anchor_mode=AnchorMode.REF_ONLY,
                        action_zh="缓慢回头",
                        h3_prompt="Walk and look back",
                        seed=42,
                    )
                ],
            ),
        )
        sess = _ScriptedSession(
            [
                {
                    "passed": False,
                    "score": 6,
                    "issues": ["回头略快"],
                    "fix_hint_zh": "放慢转身速度",
                    "observation_zh": "第1版主体清晰。",
                },
                {
                    "passed": False,
                    "score": 4,
                    "issues": ["人物背对镜头"],
                    "fix_hint_zh": "正脸朝镜头",
                    "observation_zh": "第2版退化。",
                },
            ]
        )
        # Produce two visually distinct clips so we can verify exact file bytes were restored!
        captured_attempt0: dict[str, bytes] = {}

        class _CapturingVid(_StubVideoBackend):
            def generate(self, req: VideoGenRequest) -> Path:
                out = super().generate(req)
                if len(self.requests) == 1:
                    captured_attempt0["bytes"] = out.read_bytes()
                else:
                    captured_attempt0["attempt1_bytes"] = out.read_bytes()
                return out

        fake_vid = _CapturingVid(ffmpeg_bin=REAL_FFMPEG, colors=["green", "red"])
        vid_reg = VideoBackendRegistry()
        vid_reg.register("minimax_h3", fake_vid)
        rt_de = PhaseDERuntime(
            store=self.store,
            resources=res,
            video_backends=vid_reg,
            config=cfg,
            vlm_client=VLMClient(cfg, http_session=sess),
        )
        rt_de.render_h3_shot("p_retry_best", shot_ids=[1], force=True)

        self.assertEqual(len(fake_vid.requests), 2)
        self.assertNotEqual(captured_attempt0["bytes"], captured_attempt0["attempt1_bytes"])
        sb = self.store.load_storyboard("p_retry_best")
        assert sb is not None
        self.assertEqual(sb.shots[0].qa_score, 6)
        self.assertIn("已保留最高分版本", sb.shots[0].qa_notes)
        self.assertEqual(sb.shots[0].seed, 42)
        self.assertEqual(sb.shots[0].h3_prompt, "Walk and look back")
        self.assertEqual(Path(sb.shots[0].clip_path).read_bytes(), captured_attempt0["bytes"])
        restored_events = [
            e for e in self.store.read_events("p_retry_best")
            if e.event_type == "shot.qa_best_restored"
        ]
        self.assertEqual(len(restored_events), 1)

    def test_image_studio_auto_and_manual_qa_scoring(self) -> None:
        cfg = self._remote_cfg()
        res = _StubResources(cfg, self.bus)
        fake_img = _StubImageBackend()
        img_reg = ImageBackendRegistry()
        img_reg.register("qwen21", fake_img)
        img_reg.set_routing({"character_t2i": "qwen21", "scene_t2i": "qwen21"})

        sess = _ScriptedSession(
            [
                {
                    "passed": False,
                    "score": 5,
                    "issues": ["左手手指略显僵硬"],
                    "fix_prompt": "Medium eye-level shot with relaxed natural fingers resting on table",
                    "summary_zh": "光影不错但左手手指细节需修。",
                }
            ]
        )
        ist = ImageStudioRuntime(
            studio_dir=self.root / "image_studio",
            resources=res,
            image_backends=img_reg,
            vlm=VLMClient(cfg, http_session=sess),
            config=cfg,
        )
        item = ist.generate(prompt="Medium shot in sunlit room", task_type="t2i", aspect_ratio="16:9")
        self.assertEqual(item.qa_score, 5)
        self.assertFalse(item.qa_passed)
        self.assertIn("relaxed natural fingers", item.qa_fix_prompt)
        self.assertIn("5/10", item.qa_notes)


class TestExtendedQARoutes(AioHTTPTestCase):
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
        self.res = _StubResources(self.cfg, self.bus)
        self.engine = PipelineEngine(self.store, self.res, ToolRegistry(), self.bus)
        self.fake_img = _StubImageBackend()
        img_reg = ImageBackendRegistry()
        for t in ("character_t2i", "character_ref", "scene_t2i", "keyframe_compose"):
            img_reg.register(t, self.fake_img)

        self.vlm_sess = _ScriptedSession(
            [
                # 1) POST /api/projects/qa_01/assets/inspect (prop_01)
                {"passed": True, "score": 9, "consistency_score": 9, "quality_score": 9, "has_unwanted_people": False, "issues": [], "fix_prompt": ""},
                # 2) POST /api/projects/qa_01/shots/1/inspect (keyframe)
                {"passed": True, "score": 8, "issues": [], "fix_prompt": "", "observation_zh": "char_01手持prop_01正对镜头。"},
                # 3) auto QA during POST /api/image-studio/generate
                {"passed": True, "score": 9, "issues": [], "fix_prompt": "", "summary_zh": "整体构图自然清晰"},
                # 4) manual POST /api/image-studio/items/{id}/inspect
                {"passed": True, "score": 10, "issues": [], "fix_prompt": "", "summary_zh": "复检满分"},
            ]
        )
        self.vlm_client = VLMClient(self.cfg, http_session=self.vlm_sess)
        return create_app(
            config=self.cfg,
            store=self.store,
            resources=self.res,
            engine=self.engine,
            event_bus=self.bus,
            image_backends=img_reg,
            vlm_client=self.vlm_client,
        )

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def test_manual_asset_shot_and_image_studio_qa_endpoints(self) -> None:
        self.store.create_project(user_prompt="道具与质检测试", title="QA测试", project_id="qa_01")
        pdir = self.store.project_dir("qa_01")
        prop_img = _save_png(pdir / "assets" / "props" / "prop_01.png")
        kf_img = _save_png(pdir / "keyframes" / "shot_01.png")
        self.store.save_asset_bible(
            "qa_01",
            AssetBible(
                characters=[CharacterAsset(asset_id="char_01", name="主角", description="少年")],
                scenes=[SceneAsset(asset_id="scene_01", name="客厅", location_desc="室内")],
                props=[
                    PropAsset(
                        asset_id="prop_01",
                        name="玉佩",
                        description="青白温润圆环玉佩",
                        generation_prompt="jade pendant isolated",
                        image_path=str(prop_img),
                        status=AssetStatus.GENERATED,
                    )
                ],
            ),
        )
        self.store.save_storyboard(
            "qa_01",
            Storyboard(
                aspect_ratio="16:9",
                shots=[
                    ShotSpec(
                        shot_id=1,
                        shot_title_zh="展示玉佩",
                        scene_id="scene_01",
                        characters=["char_01"],
                        props=["prop_01"],
                        duration_sec=5.0,
                        anchor_mode=AnchorMode.KEYFRAME,
                        keyframe_prompt="show prop_01",
                        keyframe_path=str(kf_img),
                        h3_prompt="h3",
                        status=ShotStatus.KEYFRAME_READY,
                    )
                ],
            ),
        )

        # 1. Inspect prop_01
        r_asset = await self.client.post("/api/projects/qa_01/assets/inspect", json={"asset_id": "prop_01"})
        self.assertEqual(r_asset.status, 200)
        d_asset = await r_asset.json()
        self.assertEqual(d_asset["passed_ids"], ["prop_01"])
        bible = self.store.load_asset_bible("qa_01")
        assert bible is not None
        self.assertEqual(bible.props[0].qa_score, 9)

        # 2. Inspect shot #1 keyframe
        r_shot = await self.client.post("/api/projects/qa_01/shots/1/inspect", json={"target": "keyframe"})
        self.assertEqual(r_shot.status, 200)
        d_shot = await r_shot.json()
        self.assertEqual(d_shot["score"], 8)
        sb = self.store.load_storyboard("qa_01")
        assert sb is not None
        self.assertEqual(sb.shots[0].qa_score, 8)

        # 3 & 4. Image Studio auto QA + manual re-inspect
        r_gen = await self.client.post(
            "/api/image-studio/generate",
            json={"prompt": "jade pendant product shot", "task_type": "t2i", "aspect_ratio": "1:1"},
        )
        self.assertEqual(r_gen.status, 201)
        item = await r_gen.json()
        self.assertEqual(item["qa_score"], 9)

        r_ins = await self.client.post(f"/api/image-studio/items/{item['item_id']}/inspect")
        self.assertEqual(r_ins.status, 200)
        inspected = await r_ins.json()
        self.assertEqual(inspected["qa_score"], 10)
        self.assertTrue(inspected["qa_passed"])

        # 5. PUT /api/vlm exposes new clip/image_studio QA toggles & bounded max_clip_retries
        r_vlm = await self.client.put(
            "/api/vlm",
            json={"enable_clip_qa": False, "enable_image_studio_qa": False, "max_clip_retries": 2},
        )
        self.assertEqual(r_vlm.status, 200)
        vdata = await r_vlm.json()
        self.assertFalse(vdata["enable_clip_qa"])
        self.assertFalse(vdata["enable_image_studio_qa"])
        self.assertEqual(vdata["max_clip_retries"], 2)

        r_bad = await self.client.put("/api/vlm", json={"max_clip_retries": True})
        self.assertEqual(r_bad.status, 400)


class TestQAScoreNormalization(unittest.TestCase):
    def test_prop_prompt_specifies_zero_to_ten_scale(self) -> None:
        self.assertIn("0~10 分制", PROP_QA_SYSTEM_PROMPT)
        self.assertIn("严禁输出百分制", PROP_QA_SYSTEM_PROMPT)

    def test_normalize_qa_score_handles_scale_drift_and_edge_cases(self) -> None:
        # Canonical 0..10 passthrough
        self.assertEqual(normalize_qa_score(0), 0)
        self.assertEqual(normalize_qa_score(7), 7)
        self.assertEqual(normalize_qa_score(10), 10)
        # Observed 0..100 drift from real project 20261123-235635-99080a logs
        self.assertEqual(normalize_qa_score(80, context_label="prop:prop_01"), 8)
        self.assertEqual(normalize_qa_score(76, context_label="prop:prop_01"), 8)
        self.assertEqual(normalize_qa_score(90, context_label="prop:prop_01"), 9)
        self.assertEqual(normalize_qa_score(64, context_label="prop:prop_01"), 6)
        self.assertEqual(normalize_qa_score(100), 10)
        # Invalid / out-of-range guards
        self.assertEqual(normalize_qa_score(None), 0)
        self.assertEqual(normalize_qa_score(True), 0)
        self.assertEqual(normalize_qa_score("bad"), 0)
        self.assertEqual(normalize_qa_score(float("nan")), 0)
        self.assertEqual(normalize_qa_score(-5), 0)
        self.assertEqual(normalize_qa_score(150), 10)

    def test_inspect_prop_normalizes_hundred_scale_score(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bus = EventBus()
            store = ProjectStore(root / "projects", event_bus=bus)
            cfg = StudioConfig(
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
                            "model": "mock-vlm",
                            "supports_vision": True,
                            "response_format_mode": "json_object",
                        }
                    },
                ),
                image_gen=ImageGenConfig(qa_pass_score=7),
            )
            prop_img = _save_png(root / "prop.png")
            store.create_project(user_prompt="测试道具评分归一化", title="PropQA", project_id="p_norm")
            store.save_asset_bible(
                "p_norm",
                AssetBible(
                    props=[
                        PropAsset(
                            asset_id="prop_01",
                            name="便当盒",
                            description="不锈钢便当盒配深棕色细皮筋",
                            generation_prompt="stainless steel lunchbox isolated",
                            image_path=str(prop_img),
                            status=AssetStatus.GENERATED,
                        )
                    ]
                ),
            )
            sess = _ScriptedSession(
                [
                    {
                        "passed": False,
                        "score": 64,
                        "consistency_score": 60,
                        "quality_score": 70,
                        "has_unwanted_people": False,
                        "issues": ["皮筋过短"],
                        "fix_prompt": "stainless steel lunchbox with long thin brown rubber band",
                    }
                ]
            )
            runtime = PhaseBCRuntime(
                store=store,
                resources=_StubResources(cfg, bus),
                image_backends=ImageBackendRegistry(),
                vlm=VLMClient(cfg, http_session=sess),
                config=cfg,
            )
            res = runtime.inspect_visual_asset("p_norm", asset_id="prop_01")
            self.assertFalse(res["all_passed"])
            self.assertEqual(res["results"][0]["score"], 6)
            bible = store.load_asset_bible("p_norm")
            assert bible is not None
            self.assertEqual(bible.props[0].qa_score, 6)
