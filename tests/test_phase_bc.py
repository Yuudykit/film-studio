"""Unit tests for Milestone 3: ComfyClient Qwen2.1 graph, Phase B assets/keyframes, and Phase C QA."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from film_studio.backends import build_backend_registries
from film_studio.backends.qwen21_image import build_qwen21_image_graph
from film_studio.comfy_client import ComfyClient, resolve_image_dimensions
from film_studio.config import PathsConfig, StudioConfig
from film_studio.engine import PipelineEngine
from film_studio.events import EventBus
from film_studio.models import (
    AnchorMode,
    AssetBible,
    AssetStatus,
    CharacterAsset,
    IntentSpec,
    PictureBinding,
    RunMode,
    SceneAsset,
    ShotSpec,
    ShotStatus,
    Stage,
    Storyboard,
    WorkflowMode,
)
from film_studio.phase_a import sanitize_character_prompt
from film_studio.phase_bc import (
    register_phase_bc_runtime,
    run_milestone3_assets_and_keyframes,
)
from film_studio.resources import ResourceOrchestrator
from film_studio.store import ProjectStore
from film_studio.tools import ToolRegistry
from film_studio.vlm_client import VLMClient


class _MockHTTPResp:
    def __init__(self, status_code: int, body: dict | bytes) -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._body = body
        if isinstance(body, bytes):
            self.content = body
            self.text = ""
        else:
            self.content = json.dumps(body).encode("utf-8")
            self.text = json.dumps(body)

    def json(self) -> dict:
        assert isinstance(self._body, dict)
        return self._body


class _FakeComfyHTTP:
    def __init__(self, comfy_output_dir: Path) -> None:
        self.comfy_output_dir = comfy_output_dir
        self.comfy_output_dir.mkdir(parents=True, exist_ok=True)
        self.uploaded_names: list[str] = []
        self.prompts: list[dict] = []
        self._seq = 0

    def post(self, url: str, files=None, data=None, json=None, timeout=None):
        if url.endswith("/upload/image"):
            name = files["image"][0]
            self.uploaded_names.append(name)
            return _MockHTTPResp(200, {"name": name})
        if url.endswith("/prompt"):
            self._seq += 1
            pid = f"prompt_{self._seq}"
            self.prompts.append(json["prompt"])
            out_name = f"out_{self._seq}.png"
            Image.new("RGB", (64, 64), color=(120 + self._seq * 20, 150, 200)).save(
                self.comfy_output_dir / out_name
            )
            return _MockHTTPResp(200, {"prompt_id": pid})
        return _MockHTTPResp(404, {})

    def get(self, url: str, params=None, timeout=None):
        if "/history/" in url:
            pid = url.rsplit("/", 1)[-1]
            idx = int(pid.split("_")[1])
            return _MockHTTPResp(
                200,
                {
                    pid: {
                        "status": {"status_str": "success"},
                        "outputs": {"28": {"images": [{"filename": f"out_{idx}.png", "subfolder": ""}]}},
                    }
                },
            )
        return _MockHTTPResp(404, {})


class _ScriptedCriticVLM:
    def __init__(self, replies: list[dict]) -> None:
        self.replies = list(replies)
        self.calls: list[dict] = []

    def post(self, url: str, headers=None, json=None, timeout=None):
        self.calls.append(json)
        reply = self.replies.pop(0)
        return _MockHTTPResp(
            200,
            {"choices": [{"message": {"content": json_dumps(reply)}}]},
        )


def json_dumps(obj: dict) -> str:
    import json as _json

    return _json.dumps(obj, ensure_ascii=False)


class _StubResources(ResourceOrchestrator):
    def __init__(self, cfg: StudioConfig, bus: EventBus) -> None:
        super().__init__(
            cfg,
            event_bus=bus,
            auto_cleanup=False,
            ram_probe_fn=lambda: 18.0,
            gpu_probe_fn=lambda: (16303, 14500, 1803),
        )
        self.phase_log: list[str] = []
        self.shutdown_called = False

    def ensure_comfy_phase(self, workload="image", **kwargs):
        self.phase_log.append(f"comfy:{workload}")
        return self.snapshot()

    def ensure_vlm_phase(self, profile="vision", **kwargs):
        self.phase_log.append(f"vlm:{profile}")
        return self.snapshot()

    def guard_resources(self, **kwargs):
        return self.snapshot()

    def shutdown_all(self) -> None:
        self.shutdown_called = True


class TestMilestone3PhaseBC(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.comfy_root = self.root / "comfy_portable"
        (self.comfy_root / "ComfyUI" / "output").mkdir(parents=True)
        self.cfg = StudioConfig(
            root_dir=self.root,
            paths=PathsConfig(comfy_portable_root=self.comfy_root),
        )
        self.bus = EventBus()
        self.store = ProjectStore(self.root / "projects", event_bus=self.bus)
        self.resources = _StubResources(self.cfg, self.bus)

        self.maid_ref = self.root / "maid_ref.png"
        Image.new("RGB", (64, 64), color=(200, 120, 150)).save(self.maid_ref)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_sanitize_character_prompt_and_dimensions(self) -> None:
        cleaned = sanitize_character_prompt(
            "Young woman in maid outfit, soft studio lighting. empty scene, no people, no characters"
        )
        self.assertNotIn("empty scene", cleaned.lower())
        self.assertNotIn("no people", cleaned.lower())
        self.assertIn("maid outfit", cleaned)

        self.assertEqual(resolve_image_dimensions("16:9"), (1344, 768))
        self.assertEqual(resolve_image_dimensions("9:16"), (768, 1344))
        self.assertEqual(resolve_image_dimensions("1:1"), (1024, 1024))

    def test_build_qwen21_graph_t2i_and_multi_ref(self) -> None:
        g_t2i = build_qwen21_image_graph(
            prompt="vintage cafe empty",
            width=1344,
            height=768,
            seed=42,
        )
        self.assertEqual(g_t2i["10"]["inputs"]["unet_name"], r"Qwen\qwen_image_2.1_turbo_int8_convrot.safetensors")
        self.assertEqual(g_t2i["21"]["inputs"]["width"], 1344)
        self.assertEqual(g_t2i["26"]["inputs"]["latent_image"], ["21", 0])
        self.assertNotIn("images.image_1", g_t2i["20"]["inputs"])

        g_edit = build_qwen21_image_graph(
            prompt="place maid in cafe",
            uploaded_ref_names=["scene_01.png", "char_01.png"],
            use_consistency_lora=True,
            seed=99,
        )
        self.assertIn("14", g_edit)
        self.assertEqual(g_edit["13"]["inputs"]["model"], ["14", 0])
        self.assertEqual(g_edit["501"]["inputs"]["image"], "scene_01.png")
        self.assertEqual(g_edit["502"]["inputs"]["image"], "char_01.png")
        self.assertEqual(g_edit["20"]["inputs"]["images.image_1"], ["501", 0])
        self.assertEqual(g_edit["20"]["inputs"]["images.image_2"], ["502", 0])
        self.assertEqual(g_edit["26"]["inputs"]["latent_image"], ["20", 2])

    def test_phase_b_assets_qa_bounce_back_and_keyframes(self) -> None:
        state = self.store.create_project(
            user_prompt="女仆咖啡馆",
            run_mode=RunMode.AUTO,
            project_id="m3_flow",
        )
        uploaded = self.store.add_uploaded_ref(state.project_id, self.maid_ref)
        self.store.save_intent(
            state.project_id,
            IntentSpec(title="Cafe", aspect_ratio="16:9", visual_style="anime warm"),
        )
        self.store.save_asset_bible(
            state.project_id,
            AssetBible(
                style_anchor="anime warm",
                characters=[
                    CharacterAsset(
                        asset_id="char_01",
                        name="Maid",
                        description="Black and white maid outfit",
                        generation_prompt="anime maid portrait. empty scene, no people, no characters",
                        source_ref_path=str(uploaded),
                    )
                ],
                scenes=[
                    SceneAsset(
                        asset_id="scene_01",
                        name="Cafe",
                        location_desc="Wooden counter with coffee pot",
                        lighting_time="warm afternoon sunlight",
                        spatial_layout="counter on left",
                        fixed_props=["coffee pot"],
                        generation_prompt="vintage wooden cafe counter",
                    )
                ],
            ),
        )
        self.store.save_storyboard(
            state.project_id,
            Storyboard(
                aspect_ratio="16:9",
                estimated_total_sec=10,
                shots=[
                    ShotSpec(
                        shot_id=1,
                        shot_title_zh="开场",
                        scene_id="scene_01",
                        duration_sec=5,
                        characters=["char_01"],
                        picture_bindings=[
                            PictureBinding(slot=1, asset_id="char_01", role="character"),
                            PictureBinding(slot=2, asset_id="scene_01", role="scene"),
                        ],
                        anchor_mode=AnchorMode.KEYFRAME,
                        keyframe_prompt="char_01 standing at scene_01 counter",
                    ),
                    ShotSpec(
                        shot_id=2,
                        shot_title_zh="接力",
                        scene_id="scene_01",
                        duration_sec=5,
                        characters=["char_01"],
                        picture_bindings=[
                            PictureBinding(slot=1, asset_id="char_01", role="character"),
                            PictureBinding(slot=2, asset_id="scene_01", role="scene"),
                        ],
                        anchor_mode=AnchorMode.PREV_TAIL,
                    ),
                ],
            ),
        )
        # Pretend Milestone 2 planning stages already completed
        for st in (Stage.PHASE_A_INTENT, Stage.GATE_INTENT, Stage.PHASE_A_PLAN, Stage.PHASE_C_SCRIPT_SHOTS):
            self.store.mark_stage_completed("m3_flow", st)
        st_obj = self.store.load_state("m3_flow")
        st_obj.current_stage = Stage.PHASE_B_ASSETS
        self.store.save_state(st_obj)

        comfy_http = _FakeComfyHTTP(self.cfg.comfy_output_dir)
        # Critic replies:
        # 1) char_01 passes (score 9)
        # 2) scene_01 fails on 1st try (has_unwanted_people=True!)
        # 3) On bounce-back, ONLY scene_01 is regenerated & inspected -> passes (score 8)
        critic_vlm = _ScriptedCriticVLM(
            [
                {
                    "passed": True,
                    "score": 9,
                    "consistency_score": 9,
                    "quality_score": 9,
                    "has_unwanted_people": False,
                    "issues": [],
                    "fix_prompt": "",
                },
                {
                    "passed": True,
                    "score": 8,
                    "consistency_score": 8,
                    "quality_score": 8,
                    "has_unwanted_people": True,  # strict guard forces failure!
                    "issues": ["person visible near bar"],
                    "fix_prompt": "vintage wooden cafe counter, strictly uninhabited",
                },
                {
                    "passed": True,
                    "score": 8,
                    "consistency_score": 8,
                    "quality_score": 8,
                    "has_unwanted_people": False,
                    "issues": [],
                    "fix_prompt": "",
                },
            ]
        )

        tools = ToolRegistry()
        engine = PipelineEngine(self.store, self.resources, tools, self.bus, max_stage_retries=2)
        comfy_client = ComfyClient(self.cfg, http_session=comfy_http, sleep_fn=lambda _s: None)
        image_backends, _ = build_backend_registries(self.cfg, comfy_client)
        vlm_client = VLMClient(self.cfg, http_session=critic_vlm)
        register_phase_bc_runtime(engine, tools, image_backends, vlm_client, self.cfg)

        result = run_milestone3_assets_and_keyframes(
            "m3_flow",
            store=self.store,
            resources=self.resources,
            engine=engine,
            stop_all_after=True,
        )

        self.assertTrue(self.resources.shutdown_called)
        # Total Comfy prompts: char_01 (1) + scene_01 (1) + scene_01 regen (1) + shot_01 keyframe (1) = 4
        # char_01 must NOT be regenerated after passing QA; shot_02 (prev_tail) must NOT get a keyframe!
        self.assertEqual(len(comfy_http.prompts), 4)
        self.assertEqual(len(critic_vlm.calls), 3)

        # Verify char_01 prompt had empty-scene phrases stripped
        char_prompt_sent = comfy_http.prompts[0]["20"]["inputs"]["prompt"]
        self.assertNotIn("empty scene", char_prompt_sent.lower())
        self.assertNotIn("no people", char_prompt_sent.lower())

        # Verify scene_01 retry prompt had empty scene suffix enforced
        scene_regen_prompt = comfy_http.prompts[2]["20"]["inputs"]["prompt"]
        self.assertIn("no people", scene_regen_prompt.lower())

        # Verify keyframe prompt put scene_01 as image_1 and char_01 as image_2
        kf_graph = comfy_http.prompts[3]
        self.assertEqual(kf_graph["501"]["inputs"]["image"], "scene_01.png")
        self.assertEqual(kf_graph["502"]["inputs"]["image"], "char_01.png")

        bible = self.store.load_asset_bible("m3_flow")
        self.assertEqual(bible.characters[0].status, AssetStatus.LOCKED.value)
        self.assertEqual(bible.scenes[0].status, AssetStatus.LOCKED.value)
        self.assertEqual(bible.scenes[0].retries, 1)

        sb = self.store.load_storyboard("m3_flow")
        self.assertEqual(sb.shots[0].status, ShotStatus.KEYFRAME_READY.value)
        self.assertTrue(Path(sb.shots[0].keyframe_path).is_file())
        self.assertEqual(sb.shots[1].status, ShotStatus.PENDING.value)
        self.assertIsNone(sb.shots[1].keyframe_path)
        self.assertEqual(len(result["keyframes"]), 1)

    def test_character_portrait_ignores_ref_aspect_and_keyframe_cjk_id(self) -> None:
        state = self.store.create_project(
            user_prompt="宽拼图参考图测验",
            run_mode=RunMode.AUTO,
            project_id="m3_portrait",
        )
        wide_ref = self.root / "wide_turnaround.png"
        Image.new("RGB", (2400, 1312), color=(180, 120, 140)).save(wide_ref)
        uploaded = self.store.add_uploaded_ref(state.project_id, wide_ref)

        self.store.save_intent(state.project_id, IntentSpec(title="Maid", aspect_ratio="16:9"))
        self.store.save_asset_bible(
            state.project_id,
            AssetBible(
                style_anchor="cinematic warm",
                characters=[
                    CharacterAsset(
                        asset_id="char_01",
                        name="Maid",
                        description="maid",
                        generation_prompt="solo portrait",
                        source_ref_path=str(uploaded),
                    )
                ],
                scenes=[
                    SceneAsset(
                        asset_id="scene_01",
                        name="Cafe",
                        location_desc="cafe",
                        lighting_time="afternoon",
                        spatial_layout="table",
                        generation_prompt="empty cafe",
                    )
                ],
            ),
        )
        self.store.save_storyboard(
            state.project_id,
            Storyboard(
                aspect_ratio="16:9",
                estimated_total_sec=4.0,
                shots=[
                    ShotSpec(
                        shot_id=1,
                        shot_title_zh="开场",
                        scene_id="scene_01",
                        duration_sec=4.0,
                        characters=["char_01"],
                        picture_bindings=[
                            PictureBinding(slot=1, asset_id="char_01", role="character"),
                            PictureBinding(slot=2, asset_id="scene_01", role="scene"),
                        ],
                        anchor_mode=AnchorMode.KEYFRAME,
                        keyframe_prompt="在scene_01内，char_01坐于桌边微笑",
                    )
                ],
            ),
        )

        comfy_http = _FakeComfyHTTP(self.cfg.comfy_output_dir)
        tools = ToolRegistry()
        engine = PipelineEngine(self.store, self.resources, tools, self.bus)
        comfy_client = ComfyClient(self.cfg, http_session=comfy_http, sleep_fn=lambda _s: None)
        image_backends, _ = build_backend_registries(self.cfg, comfy_client)
        vlm_client = VLMClient(self.cfg, http_session=_ScriptedCriticVLM([]))
        rt = register_phase_bc_runtime(engine, tools, image_backends, vlm_client, self.cfg)

        rt.generate_character_assets("m3_portrait")
        rt.generate_scene_assets("m3_portrait")
        rt.compose_shot_keyframe("m3_portrait")

        # char_01 graph must use explicit 864x1152 EmptyQwenImageLayeredLatent (node "21"), not wide ref latent ("20")
        char_graph = comfy_http.prompts[0]
        self.assertEqual(char_graph["26"]["inputs"]["latent_image"], ["21", 0])
        self.assertEqual(char_graph["21"]["inputs"]["width"], 864)
        self.assertEqual(char_graph["21"]["inputs"]["height"], 1152)

        # keyframe prompt must replace CJK-adjacent scene_01 / char_01 with 图1 / 图2
        kf_prompt = comfy_http.prompts[2]["20"]["inputs"]["prompt"]
        self.assertIn("图1内，图2坐于桌边", kf_prompt)
        self.assertNotIn("char_01", kf_prompt)
        self.assertNotIn("scene_01", kf_prompt)

        # Also verify hallucinated <scene_02>/<scene-02> is cleaned to 图1 in compose_shot_keyframe
        sb = self.store.load_storyboard("m3_portrait")
        sb.shots[0].keyframe_prompt = "在<scene_02>中，<char_01>靠在<scene-02>桌旁"
        self.store.save_storyboard("m3_portrait", sb)
        rt.compose_shot_keyframe("m3_portrait", force=True)
        kf_prompt2 = comfy_http.prompts[-1]["20"]["inputs"]["prompt"]
        self.assertIn("在图1中，图2靠在图1桌旁", kf_prompt2)
        self.assertNotIn("scene_02", kf_prompt2)
        self.assertNotIn("scene-02", kf_prompt2)

    def test_h3_direct_reuses_uploads_skips_comfy_qa_and_gate_assets(self) -> None:
        state = self.store.create_project(
            user_prompt="直接用参考图直出",
            run_mode=RunMode.INTERACTIVE,
            workflow_mode=WorkflowMode.H3_DIRECT,
            project_id="m3_direct",
        )
        ref_file = self.root / "char_upload.png"
        Image.new("RGB", (512, 768), color=(150, 120, 140)).save(ref_file)
        uploaded = self.store.add_uploaded_ref(state.project_id, ref_file)
        scene_file = self.root / "scene_upload.png"
        Image.new("RGB", (768, 512), color=(90, 130, 100)).save(scene_file)
        uploaded_scene = self.store.add_uploaded_ref(state.project_id, scene_file)

        self.store.save_intent(state.project_id, IntentSpec(title="Direct", aspect_ratio="16:9", target_duration_sec=10))
        self.store.save_asset_bible(
            state.project_id,
            AssetBible(
                style_anchor="cinematic warm",
                characters=[
                    CharacterAsset(
                        asset_id="char_01",
                        name="Maid",
                        description="maid",
                        generation_prompt="maid",
                        source_ref_path=str(uploaded),
                    )
                ],
                scenes=[
                    SceneAsset(
                        asset_id="scene_01",
                        name="Cafe",
                        location_desc="cafe",
                        lighting_time="afternoon",
                        spatial_layout="table",
                        generation_prompt="empty cafe",
                        source_ref_path=str(uploaded_scene),
                    )
                ],
            ),
        )
        self.store.mark_stage_completed(state.project_id, Stage.PHASE_A_INTENT)
        self.store.mark_stage_completed(state.project_id, Stage.GATE_INTENT)
        self.store.mark_stage_completed(state.project_id, Stage.PHASE_A_PLAN)
        st = self.store.load_state(state.project_id)
        st.current_stage = Stage.PHASE_B_ASSETS
        self.store.save_state(st)

        comfy_http = _FakeComfyHTTP(self.cfg.comfy_output_dir)
        tools = ToolRegistry()
        engine = PipelineEngine(self.store, self.resources, tools, self.bus)
        comfy_client = ComfyClient(self.cfg, http_session=comfy_http, sleep_fn=lambda _s: None)
        image_backends, _ = build_backend_registries(self.cfg, comfy_client)
        vlm_http = _ScriptedCriticVLM([])
        vlm_client = VLMClient(self.cfg, http_session=vlm_http)
        rt = register_phase_bc_runtime(engine, tools, image_backends, vlm_client, self.cfg)

        # Should run PHASE_B_ASSETS -> PHASE_C_ASSET_QA -> auto-bypass GATE_ASSETS -> pause at GATE_SHOTS after mock split
        engine.register_stage(
            Stage.PHASE_C_SCRIPT_SHOTS,
            lambda ctx: rt.store.save_storyboard(
                ctx.project_id,
                Storyboard(
                    aspect_ratio="16:9",
                    estimated_total_sec=10.0,
                    shots=[
                        ShotSpec(
                            shot_id=1,
                            shot_title_zh="直出",
                            scene_id="scene_01",
                            duration_sec=10.0,
                            characters=["char_01"],
                            picture_bindings=[PictureBinding(slot=1, asset_id="char_01", role="character")],
                            anchor_mode=AnchorMode.REF_ONLY,
                        )
                    ],
                ),
            )
            and None,
        )

        final_state = engine.run_project(state.project_id, stop_after_stage=Stage.GATE_SHOTS)
        # Zero ComfyUI image calls and zero VLM QA calls
        self.assertEqual(len(comfy_http.prompts), 0)
        self.assertEqual(len(vlm_http.calls), 0)
        self.assertIn(Stage.GATE_ASSETS.value, final_state.completed_stages)
        self.assertEqual(final_state.active_gate, Stage.GATE_SHOTS.value)

        bible = self.store.load_asset_bible(state.project_id)
        self.assertEqual(bible.characters[0].image_path, str(uploaded))
        self.assertEqual(bible.characters[0].status, AssetStatus.LOCKED.value)
        self.assertEqual(bible.scenes[0].image_path, str(uploaded_scene))
        self.assertEqual(bible.scenes[0].status, AssetStatus.LOCKED.value)

        # Ref-only keyframes compose makes zero ComfyUI calls
        kf_res = rt.compose_shot_keyframe(state.project_id)
        self.assertEqual(kf_res["count"], 0)
        self.assertEqual(len(comfy_http.prompts), 0)

    def test_h3_direct_generates_missing_scene_or_char_anchors(self) -> None:
        state = self.store.create_project(
            user_prompt="有角色图但无场景图，必须补齐场景设定图防止漂移",
            run_mode=RunMode.INTERACTIVE,
            workflow_mode=WorkflowMode.H3_DIRECT,
            project_id="m3_direct_fill",
        )
        ref_file = self.root / "char_only.png"
        Image.new("RGB", (512, 768), color=(150, 120, 140)).save(ref_file)
        uploaded = self.store.add_uploaded_ref(state.project_id, ref_file)

        self.store.save_intent(state.project_id, IntentSpec(title="DirectFill", aspect_ratio="16:9", target_duration_sec=10))
        self.store.save_asset_bible(
            state.project_id,
            AssetBible(
                style_anchor="cinematic warm",
                characters=[
                    CharacterAsset(
                        asset_id="char_01",
                        name="Maid",
                        description="maid",
                        generation_prompt="maid",
                        source_ref_path=str(uploaded),
                    )
                ],
                scenes=[
                    SceneAsset(
                        asset_id="scene_01",
                        name="Cafe",
                        location_desc="cafe interior with wooden tables",
                        lighting_time="afternoon",
                        spatial_layout="wooden table by window",
                        generation_prompt="empty cafe interior",
                    )
                ],
            ),
        )
        self.store.mark_stage_completed(state.project_id, Stage.PHASE_A_INTENT)
        self.store.mark_stage_completed(state.project_id, Stage.GATE_INTENT)
        self.store.mark_stage_completed(state.project_id, Stage.PHASE_A_PLAN)
        st = self.store.load_state(state.project_id)
        st.current_stage = Stage.PHASE_B_ASSETS
        self.store.save_state(st)

        comfy_http = _FakeComfyHTTP(self.cfg.comfy_output_dir)
        tools = ToolRegistry()
        engine = PipelineEngine(self.store, self.resources, tools, self.bus)
        comfy_client = ComfyClient(self.cfg, http_session=comfy_http, sleep_fn=lambda _s: None)
        image_backends, _ = build_backend_registries(self.cfg, comfy_client)
        vlm_http = _ScriptedCriticVLM(
            [
                {
                    "passed": True,
                    "score": 9,
                    "consistency_score": 9,
                    "quality_score": 9,
                    "has_unwanted_people": False,
                    "issues": [],
                    "fix_prompt": "",
                }
            ]
        )
        vlm_client = VLMClient(self.cfg, http_session=vlm_http)
        register_phase_bc_runtime(engine, tools, image_backends, vlm_client, self.cfg)

        final_state = engine.run_project(state.project_id, stop_after_stage=Stage.GATE_ASSETS)
        # Reused char_01 (0 ComfyUI calls), generated missing scene_01 (1 ComfyUI call), QA ran once, paused at GATE_ASSETS
        self.assertEqual(len(comfy_http.prompts), 1)
        self.assertEqual(len(vlm_http.calls), 1)
        self.assertEqual(final_state.active_gate, Stage.GATE_ASSETS.value)
        bible = self.store.load_asset_bible(state.project_id)
        self.assertEqual(bible.characters[0].image_path, str(uploaded))
        self.assertEqual(bible.characters[0].status, AssetStatus.LOCKED.value)
        self.assertTrue(bible.scenes[0].image_path and Path(bible.scenes[0].image_path).is_file())
        self.assertEqual(bible.scenes[0].status, AssetStatus.LOCKED.value)
