"""Unit tests for Milestone 2: VLMClient, BoundedReActAgent, Phase A tools, and Storyboard repair."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from film_studio.config import StudioConfig
from film_studio.engine import PipelineEngine, StageOutcome
from film_studio.events import EventBus
from film_studio.models import (
    AnchorMode,
    AssetBible,
    AudioAsset,
    CharacterAsset,
    IntentSpec,
    Phase,
    ProjectStatus,
    RunMode,
    SceneAsset,
    Stage,
    WorkflowMode,
)
from film_studio.phase_a import (
    PhaseARuntime,
    _infer_ref_roles,
    _strip_midjourney_flags,
    register_phase_a_runtime,
    run_milestone2_planning,
    validate_and_repair_storyboard,
)
from film_studio.prompts import (
    BIBLES_SCRIPT_SYSTEM_PROMPT,
    INTENT_SYSTEM_PROMPT,
    build_storyboard_system_prompt,
)
from film_studio.react_agent import BoundedReActAgent
from film_studio.resources import ResourceOrchestrator
from film_studio.store import ProjectStore
from film_studio.tools import ToolRegistry
from film_studio.vlm_client import VLMClient, VLMClientError, encode_image_data_url


class _MockHTTPResponse:
    def __init__(self, status_code: int, body: dict | str) -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._body = body
        self.text = body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)

    def json(self) -> dict:
        if isinstance(self._body, dict):
            return self._body
        return json.loads(self._body)


class _ScriptedVLMTransport:
    """Deterministic fake llama-server HTTP endpoint keyed by json_schema name."""

    def __init__(self, scripted_replies: dict[str, list[dict | str]]) -> None:
        self.scripted = {k: list(v) for k, v in scripted_replies.items()}
        self.calls: list[dict] = []

    def post(self, url: str, headers=None, json=None, timeout=None):
        self.calls.append({"url": url, "payload": json})
        schema_name = json["response_format"]["json_schema"]["name"]
        queue = self.scripted.get(schema_name, [])
        if not queue:
            return _MockHTTPResponse(500, f"No scripted reply left for {schema_name}")
        reply = queue.pop(0)
        if isinstance(reply, dict):
            content = json_dumps(reply)
        else:
            content = reply
        return _MockHTTPResponse(
            200,
            {"choices": [{"message": {"content": content}}]},
        )


def json_dumps(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False)


class _StubResources(ResourceOrchestrator):
    """Lightweight ResourceOrchestrator that skips real subprocess spawning."""

    def __init__(self, cfg: StudioConfig, bus: EventBus) -> None:
        super().__init__(
            cfg,
            event_bus=bus,
            auto_cleanup=False,
            ram_probe_fn=lambda: 18.0,
            gpu_probe_fn=lambda: (16303, 14500, 1803),
        )
        self.vlm_calls: list[str] = []
        self.stopped = False

    def ensure_vlm_phase(self, profile="vision", **kwargs):
        self.vlm_calls.append(profile)
        return self.snapshot()

    def stop_vlm(self) -> None:
        self.stopped = True


class TestMilestone2PhaseA(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cfg = StudioConfig(root_dir=self.root)
        self.bus = EventBus()
        self.store = ProjectStore(self.root / "projects", event_bus=self.bus)
        self.resources = _StubResources(self.cfg, self.bus)

        self.sample_img = self.root / "maid.png"
        Image.new("RGB", (1600, 1200), color=(210, 160, 180)).save(self.sample_img)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_vlm_client_resize_fence_strip_and_retry(self) -> None:
        data_url = encode_image_data_url(self.sample_img, max_edge=512)
        self.assertTrue(data_url.startswith("data:image/jpeg;base64,"))

        transport = _ScriptedVLMTransport(
            {
                "test_schema": [
                    "not valid json at all",
                    "```json\n{\"hello\": \"world\"}\n```",
                ]
            }
        )
        client = VLMClient(self.cfg, http_session=transport)
        res = client.chat_json(
            system_prompt="sys",
            user_text="hi",
            schema_name="test_schema",
            json_schema={"type": "object", "properties": {"hello": {"type": "string"}}, "required": ["hello"]},
            image_paths=[self.sample_img],
            retries=1,
        )
        self.assertEqual(res["hello"], "world")
        payload = transport.calls[0]["payload"]
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(payload["messages"][1]["content"][0]["type"], "image_url")

        transport_fail = _ScriptedVLMTransport({"fail_schema": ["bad", "still bad"]})
        client2 = VLMClient(self.cfg, http_session=transport_fail)
        with self.assertRaises(VLMClientError):
            client2.chat_json(
                system_prompt="s",
                user_text="u",
                schema_name="fail_schema",
                json_schema={"type": "object", "properties": {}},
                retries=1,
            )

    def test_validate_and_repair_storyboard_locks_scene_bindings_and_frames(self) -> None:
        bible = AssetBible(
            style_anchor="warm anime retro cafe",
            characters=[
                CharacterAsset(asset_id="char_01", name="Maid", description="Classic maid"),
            ],
            scenes=[
                SceneAsset(
                    asset_id="scene_01",
                    name="Cafe Counter",
                    location_desc="Wooden vintage coffee counter",
                    lighting_time="golden afternoon sunlight",
                    spatial_layout="counter on left, window on right",
                    fixed_props=["espresso machine", "brass bell"],
                )
            ],
        )
        intent = IntentSpec(aspect_ratio="16:9", default_shot_sec=5, target_duration_sec=10)

        repaired = validate_and_repair_storyboard(
            [
                {
                    "shot_title_zh": "开场冲咖啡",
                    "scene_id": "hallucinated_scene_99",
                    "duration_sec": 5,
                    "characters": ["Maid"],
                    "anchor_mode": "ref_only",
                    "keyframe_prompt": "",
                    "start_state_zh": "站在吧台后",
                    "action_zh": "端起咖啡壶",
                    "end_state_zh": "倒好咖啡",
                    "dialogue": "",
                    "speaker": "",
                    "audio_mode": "ambient_only",
                    "camera_and_audio_zh": "缓缓推近",
                    "h3_prompt": "In <scene_01>, <char_01> pours warm coffee behind the wooden counter.",
                },
                {
                    "shot_title_zh": "微笑递出",
                    "scene_id": "scene_01",
                    "duration_sec": 6,
                    "characters": ["char_01"],
                    "anchor_mode": "prev_tail",
                    "keyframe_prompt": "",
                    "start_state_zh": "拿着咖啡杯",
                    "action_zh": "微笑递向镜头",
                    "end_state_zh": "杯子放在吧台",
                    "dialogue": "",
                    "speaker": "",
                    "audio_mode": "ambient_only",
                    "camera_and_audio_zh": "平视微跟拍",
                    "h3_prompt": "Continuing smoothly without extra tags, smiling gently.",
                },
            ],
            bible,
            intent,
        )
        self.assertEqual(len(repaired.shots), 2)
        s1, s2 = repaired.shots
        # Shot 1: scene fallback, keyframe enforced, keyframe_prompt synthesized, char_01 -> <Picture 1>, scene_01 -> <Picture 2>
        self.assertEqual(s1.scene_id, "scene_01")
        self.assertEqual(s1.anchor_mode, AnchorMode.KEYFRAME.value)
        self.assertTrue(bool(s1.keyframe_prompt))
        self.assertEqual(s1.aligned_frames % 17, 5)
        self.assertEqual(
            [(b.slot, b.asset_id, b.role) for b in s1.picture_bindings],
            [(1, "char_01", "character"), (2, "scene_01", "scene")],
        )
        self.assertIn("<Picture 1>", s1.h3_prompt)
        self.assertIn("<Picture 2>", s1.h3_prompt)
        self.assertNotIn("char_01", s1.h3_prompt)
        self.assertNotIn("scene_01", s1.h3_prompt)

        # Shot 2: same scene keeps prev_tail, missing <Picture> tags auto-prefixed
        self.assertEqual(s2.anchor_mode, AnchorMode.PREV_TAIL.value)
        self.assertEqual(s2.aligned_frames % 17, 5)
        self.assertIn("<Picture 1>", s2.h3_prompt)
        self.assertIn("<Picture 2>", s2.h3_prompt)

    def test_bounded_react_rejects_premature_finish_and_breaks_duplicates(self) -> None:
        self.store.create_project(user_prompt="react test", project_id="re_01")
        tools = ToolRegistry()
        done_flag = {"ok": False}

        @tools.tool(name="step_one", phase=Phase.PHASE_A, description="Create plan")
        def _step_one(project_id: str) -> dict:
            done_flag["ok"] = True
            return {"done": True}

        transport = _ScriptedVLMTransport(
            {
                "react_step_decision": [
                    # 1. Premature finish -> rejected
                    {"thought": "done?", "action": "finish", "action_reason": "try", "params_json": "{}"},
                    # 2. Actual tool call -> succeeds
                    {"thought": "run step_one", "action": "step_one", "action_reason": "needed", "params_json": "{}"},
                    # 3. Duplicate call -> loop breaker catches it
                    {"thought": "run again", "action": "step_one", "action_reason": "dup", "params_json": "{}"},
                    # 4. Real finish -> succeeds
                    {"thought": "all set", "action": "finish", "action_reason": "ready", "params_json": "{}"},
                ]
            }
        )
        agent = BoundedReActAgent(
            vlm=VLMClient(self.cfg, http_session=transport),
            tools=tools,
            store=self.store,
            max_steps=6,
        )
        result = agent.run(
            project_id="re_01",
            phase=Phase.PHASE_A,
            stage=Stage.PHASE_A_PLAN,
            goal="Run step_one then finish",
            allowed_tool_names=["step_one"],
            state_digest_fn=lambda: f"done={done_flag['ok']}",
            is_goal_satisfied_fn=lambda: (done_flag["ok"], "ready" if done_flag["ok"] else "missing step_one"),
        )
        self.assertTrue(result.completed)
        self.assertEqual([s.action for s in result.steps], ["finish", "step_one", "step_one", "finish"])
        self.assertFalse(result.steps[0].ok)
        self.assertTrue(result.steps[1].ok)
        self.assertFalse(result.steps[2].ok)
        self.assertTrue(result.steps[3].ok)

    def test_full_interactive_milestone2_pipeline_with_scripted_vlm(self) -> None:
        state = self.store.create_project(
            user_prompt="帮我用这张女仆图做一个在复古咖啡馆发生的小故事，30 秒",
            run_mode=RunMode.INTERACTIVE,
            project_id="m2_int",
        )
        self.store.add_uploaded_ref(state.project_id, self.sample_img)

        transport = _ScriptedVLMTransport(
            {
                "intent_spec_result": [
                    {
                        "title": "复古咖啡馆的女仆晨光",
                        "genre": "治愈日常短片",
                        "visual_style": "warm cinematic anime illustration",
                        "aspect_ratio": "16:9",
                        "target_duration_sec": 30,
                        "default_shot_sec": 5,
                        "spoken_dialogue_needed": False,
                        "language": "en",
                        "summary": "A Victorian maid prepares pour-over coffee in a sunlit vintage cafe.",
                        "ref_image_notes": [
                            {"ref_index": 1, "visual_description": "Victorian maid in black dress and white apron", "suggested_role": "Protagonist"}
                        ],
                        "clarifying_questions": ["需要角色开口说话吗？"],
                        "recommended_defaults_zh": "默认16:9横屏、30秒无对白治愈日常。",
                    }
                ],
                "react_step_decision": [
                    {"thought": "First plan tasks", "action": "plan_production_tasks", "action_reason": "need DAG", "params_json": "{}"},
                    {"thought": "Now write bibles and script", "action": "write_script_and_bibles", "action_reason": "need assets and script", "params_json": "{}"},
                    {"thought": "Planning artifacts ready", "action": "finish", "action_reason": "complete", "params_json": "{}"},
                ],
                "task_dag_result": [
                    {
                        "story_outline": "Maid brews pour-over coffee at the vintage counter and serves a warm cup.",
                        "estimated_shots": 6,
                        "characters_planned": [
                            {"asset_id": "char_01", "name": "女仆小露", "role_summary": "Main maid barista", "uses_upload_index": 1}
                        ],
                        "scenes_planned": [
                            {"asset_id": "scene_01", "name": "复古咖啡馆吧台", "location_summary": "Warm wooden coffee bar with window", "lighting_time": "golden morning sunlight"}
                        ],
                        "needs_voice_ref": False,
                        "narrative_beats": [
                            {"beat_id": "beat_1", "scene_id": "scene_01", "summary": "Pouring hot water over coffee grounds", "duration_sec": 15},
                            {"beat_id": "beat_2", "scene_id": "scene_01", "summary": "Serving the cup with a smile", "duration_sec": 15},
                        ],
                    }
                ],
                "bibles_and_script_result": [
                    {
                        "style_anchor": "warm sunlit vintage anime cafe",
                        "characters": [
                            {
                                "asset_id": "char_01",
                                "name": "女仆小露",
                                "description": "Silver-haired maid in classic black dress and crisp white frilled apron",
                                "visual_traits": "silver hair, warm amber eyes, white headdress",
                                "generation_prompt": "anime maid portrait matching reference",
                                "uses_upload_index": 1,
                            }
                        ],
                        "scenes": [
                            {
                                "asset_id": "scene_01",
                                "name": "复古咖啡馆吧台",
                                "location_desc": "Vintage mahogany coffee bar with sunlit arched window",
                                "lighting_time": "warm golden morning sunbeams from right window",
                                "spatial_layout": "wooden bar counter center-left, arched window on right, shelves behind",
                                "fixed_props": ["copper gooseneck kettle", "ceramic dripper", "brass bell"],
                                "generation_prompt": "warm sunlit vintage wooden cafe interior, copper kettle on bar",
                            }
                        ],
                        "audios": [],
                        "script_markdown": "## Scene 1 [scene_01]\n清晨阳光照进复古咖啡馆，[char_01] 站在吧台后手冲咖啡。\n\n## Scene 2 [scene_01]\n[char_01] 微笑着把咖啡端到吧台前。",
                    }
                ],
                "storyboard_chunk_result": [
                    {
                        "chunk_summary_zh": "手冲并端出咖啡",
                        "carryover_state_zh": "咖啡杯置于木质吧台",
                        "shots": [
                            {
                                "shot_title_zh": "手冲咖啡开场",
                                "scene_id": "scene_01",
                                "duration_sec": 5,
                                "characters": ["char_01"],
                                "anchor_mode": "keyframe",
                                "keyframe_prompt": "",
                                "start_state_zh": "女仆站在吧台后拿起手冲壶",
                                "action_zh": "缓慢注水冲泡咖啡",
                                "end_state_zh": "蒸汽升起",
                                "dialogue": "",
                                "speaker": "",
                                "audio_mode": "ambient_only",
                                "camera_and_audio_zh": "缓慢推近，水声与轻柔咖啡馆环境音",
                                "h3_prompt": "Warm morning sunbeams fill <scene_01>, <char_01> gently pours hot water from a copper kettle into a ceramic dripper, slow push-in, soft pouring water sound.",
                            },
                            {
                                "shot_title_zh": "微笑呈上咖啡",
                                "scene_id": "scene_01",
                                "duration_sec": 5,
                                "characters": ["char_01"],
                                "anchor_mode": "prev_tail",
                                "keyframe_prompt": "",
                                "start_state_zh": "手冲壶放下",
                                "action_zh": "端起咖啡杯微笑递向镜头",
                                "end_state_zh": "咖啡杯轻放在吧台",
                                "dialogue": "",
                                "speaker": "",
                                "audio_mode": "ambient_only",
                                "camera_and_audio_zh": "平视轻缓跟拍，瓷杯轻碰声",
                                "h3_prompt": "In <scene_01>, <char_01> lifts the steaming ceramic cup and places it warmly on the counter with a gentle smile, subtle dolly-out, soft ceramic clink.",
                            },
                        ],
                    }
                ],
            }
        )

        tools = ToolRegistry()
        engine = PipelineEngine(self.store, self.resources, tools, self.bus)
        vlm = VLMClient(self.cfg, http_session=transport)
        register_phase_a_runtime(engine, tools, vlm)

        # 1. Interactive pause at GATE_INTENT
        r1 = run_milestone2_planning(
            "m2_int",
            store=self.store,
            resources=self.resources,
            tools=tools,
            engine=engine,
            stop_vlm_after=False,
        )
        self.assertEqual(r1["status"], ProjectStatus.PAUSED_AT_GATE.value)
        self.assertEqual(r1["active_gate"], Stage.GATE_INTENT.value)

        # 2. Approve gate and finish Milestone 2 planning + storyboard split
        engine.approve_gate("m2_int", feedback="approved")
        r2 = run_milestone2_planning(
            "m2_int",
            store=self.store,
            resources=self.resources,
            tools=tools,
            engine=engine,
            stop_vlm_after=True,
        )
        self.assertEqual(r2["status"], "planned")
        self.assertEqual(r2["total_shots"], 2)
        self.assertTrue(self.resources.stopped)

        summary = self.store.artifact_summary("m2_int")
        for key in ("intent_spec", "task_dag", "asset_bible", "script_md", "shots_json", "storyboard_md"):
            self.assertTrue(summary[key], f"Missing artifact {key}")

        bible = self.store.load_asset_bible("m2_int")
        self.assertIn("no people", bible.scenes[0].generation_prompt.lower())
        self.assertIsNotNone(bible.characters[0].source_ref_path)
        sb = self.store.load_storyboard("m2_int")
        self.assertEqual(sb.shots[0].anchor_mode, AnchorMode.KEYFRAME.value)
        self.assertEqual(sb.shots[1].anchor_mode, AnchorMode.PREV_TAIL.value)
        self.assertIn("<Picture 1>", sb.shots[0].h3_prompt)
        self.assertIn("<Picture 2>", sb.shots[0].h3_prompt)

    def test_scene_ref_not_bound_to_character_and_feedback_injected(self) -> None:
        state = self.store.create_project(
            user_prompt="用咖啡厅空镜做场景参考，让女仆在里面泡咖啡 15s",
            run_mode=RunMode.INTERACTIVE,
            project_id="m2_scene_ref",
        )
        self.store.add_uploaded_ref(state.project_id, self.sample_img)

        seen_prompts: list[str] = []

        class _CapturingTransport(_ScriptedVLMTransport):
            def post(self, url: str, json=None, timeout=None, **kwargs):
                for msg in (json or {}).get("messages", []):
                    if msg.get("role") == "user":
                        content = msg.get("content")
                        if isinstance(content, str):
                            seen_prompts.append(content)
                        elif isinstance(content, list):
                            seen_prompts.extend(c.get("text", "") for c in content if c.get("type") == "text")
                return super().post(url, json=json, timeout=timeout, **kwargs)

        transport = _CapturingTransport(
            {
                "intent_spec_result": [
                    {
                        "title": "咖啡厅女仆",
                        "genre": "日常短片",
                        "visual_style": "warm anime cafe",
                        "aspect_ratio": "16:9",
                        "target_duration_sec": 15,
                        "default_shot_sec": 5,
                        "spoken_dialogue_needed": False,
                        "language": "en",
                        "summary": "Initial draft",
                        "ref_image_notes": [
                            {"ref_index": 1, "ref_role": "scene", "visual_description": "Empty cafe", "suggested_role": "Cafe scene"}
                        ],
                        "clarifying_questions": [],
                        "recommended_defaults_zh": "16:9",
                    },
                    {
                        "title": "咖啡厅女仆-修订",
                        "genre": "日常短片",
                        "visual_style": "warm anime cafe",
                        "aspect_ratio": "16:9",
                        "target_duration_sec": 15,
                        "default_shot_sec": 5,
                        "spoken_dialogue_needed": False,
                        "language": "en",
                        "summary": "Revised with maid character",
                        "ref_image_notes": [
                            {"ref_index": 1, "ref_role": "scene", "visual_description": "Empty cafe", "suggested_role": "Cafe scene"}
                        ],
                        "clarifying_questions": [],
                        "recommended_defaults_zh": "16:9",
                    },
                ],
                "bibles_and_script_result": [
                    {
                        "style_anchor": "warm sunlit vintage cafe",
                        "characters": [
                            {
                                "asset_id": "char_01",
                                "name": "女仆",
                                "description": "Silver-haired maid",
                                "visual_traits": "frilled apron",
                                "generation_prompt": "maid portrait",
                                "uses_upload_index": 1,
                            }
                        ],
                        "scenes": [
                            {
                                "asset_id": "scene_01",
                                "name": "Cafe",
                                "location_desc": "Vintage cafe",
                                "lighting_time": "afternoon sun",
                                "spatial_layout": "counter center",
                                "fixed_props": ["coffee pot"],
                                "generation_prompt": "vintage cafe interior",
                            }
                        ],
                        "audios": [],
                        "script_markdown": "## Scene 1 [scene_01]\n[char_01] brews coffee.",
                    }
                ],
            }
        )

        tools = ToolRegistry()
        engine = PipelineEngine(self.store, self.resources, tools, self.bus)
        vlm = VLMClient(self.cfg, http_session=transport)
        rt = PhaseARuntime(store=self.store, resources=self.resources, vlm=vlm, tools=tools)
        engine.register_stage(Stage.PHASE_A_INTENT, lambda ctx: StageOutcome(status="completed", data=rt.analyze_user_intent(ctx.project_id)))

        engine.run_project("m2_scene_ref")
        engine.reject_gate("m2_scene_ref", rollback_to=Stage.PHASE_A_INTENT, feedback="必须保留女仆角色，参考图只是空场景")
        engine.run_project("m2_scene_ref")
        self.assertTrue(any("必须保留女仆角色，参考图只是空场景" in p for p in seen_prompts))

        rt.write_script_and_bibles("m2_scene_ref")
        bible = self.store.load_asset_bible("m2_scene_ref")
        self.assertIsNone(bible.characters[0].source_ref_path)

    def test_cjk_adjacent_ids_zero_based_ref_index_and_duration_scaling(self) -> None:
        intent = IntentSpec(
            aspect_ratio="16:9",
            default_shot_sec=4,
            target_duration_sec=15.0,
            language="zh",
            constraints={
                "ref_image_notes": [
                    {"ref_index": 0, "ref_role": "character", "visual_description": "maid", "suggested_role": "lead"}
                ]
            },
        )
        self.assertEqual(_infer_ref_roles(intent), {1: "character"})

        bible = AssetBible(
            style_anchor="warm film",
            characters=[CharacterAsset(asset_id="char_01", name="Maid", description="maid", generation_prompt="maid")],
            scenes=[
                SceneAsset(
                    asset_id="scene_01",
                    name="Cafe",
                    location_desc="cafe",
                    lighting_time="afternoon",
                    spatial_layout="table",
                )
            ],
        )
        raw_shots = [
            {
                "shot_title_zh": f"镜{i}",
                "scene_id": "scene_01",
                "duration_sec": 6,
                "characters": [],
                "anchor_mode": "prev_tail" if i > 1 else "keyframe",
                "h3_prompt": "场景光影：在scene_01午后光线中\n运镜方式：固定镜头下char_01坐于桌边，伴有audio_01环境音。",
            }
            for i in range(1, 5)
        ]
        sb = validate_and_repair_storyboard(raw_shots, bible, intent)
        self.assertLessEqual(sb.estimated_total_sec, 17.0)
        for sh in sb.shots:
            self.assertEqual(sh.characters, ["char_01"])
            for marker in (
                "subject_definitions:",
                "summary:",
                "retention_analysis:",
                "detailed_description:",
                "overall_soundscape:",
                "non_diegetic_music:",
                "<Picture 1>",
                "<Picture 2>",
                "<Subject 1>",
                "<Subject 2>",
            ):
                self.assertIn(marker, sh.h3_prompt)
            self.assertNotIn("char_01", sh.h3_prompt)
            self.assertNotIn("scene_01", sh.h3_prompt)
            self.assertNotIn("audio_01", sh.h3_prompt)
            self.assertNotIn("场景光影：", sh.h3_prompt)
            self.assertEqual(sh.aligned_frames % 17, 5)

    def test_short_film_1hop_direct_plan_mj_stripping_and_remote_vlm_client(self) -> None:
        self.assertEqual(
            _strip_midjourney_flags("portrait of maid --ar 3:4 --style raw --q 2"),
            "portrait of maid",
        )

        # Verify remote VLMClient omits chat_template_kwargs, strips <think>, skips vision if disabled,
        # and auto-downgrades HTTP 400 json_schema -> json_object.
        sent_payloads: list[dict] = []

        class _RemoteMockTransport:
            def __init__(self) -> None:
                self.n = 0

            def post(self, url: str, headers=None, json=None, timeout=None):
                sent_payloads.append(json)
                self.n += 1
                if self.n == 1:
                    return _MockHTTPResponse(400, "json_schema unsupported by remote provider")
                return _MockHTTPResponse(
                    200,
                    {"choices": [{"message": {"content": '<think>reasoning...</think>{"ok": true}'}}]},
                )

        remote_cfg = StudioConfig(root_dir=self.cfg.root_dir)
        remote_cfg.vlm.mode = "remote"
        remote_cfg.vlm.active_preset = "remote_openai"
        remote_cfg.vlm.presets = {
            "remote_openai": {
                "mode": "remote",
                "base_url": "https://example.invalid/v1",
                "api_key": "sk-test",
                "model": "gpt-4o",
                "supports_vision": False,
                "response_format_mode": "json_schema",
            }
        }
        remote_vlm = VLMClient(remote_cfg, http_session=_RemoteMockTransport())
        ping = remote_vlm.chat_json(
            system_prompt="sys",
            user_text="hi",
            schema_name="ping",
            json_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
            image_paths=[self.sample_img],
        )
        self.assertTrue(ping["ok"])
        self.assertNotIn("chat_template_kwargs", sent_payloads[0])
        self.assertEqual(sent_payloads[0]["response_format"]["type"], "json_schema")
        self.assertEqual(sent_payloads[1]["response_format"]["type"], "json_object")
        self.assertIsInstance(sent_payloads[1]["messages"][1]["content"], str)

        # Verify 15s short-film executes 1-hop direct write_script_and_bibles (no ReAct / plan_production_tasks)
        self.store.create_project(user_prompt="女仆咖啡厅 15s", run_mode=RunMode.AUTO, project_id="m2_short")
        self.store.save_intent(
            "m2_short",
            IntentSpec(title="短片", aspect_ratio="16:9", target_duration_sec=15.0, default_shot_sec=5.0),
        )
        self.store.mark_stage_completed("m2_short", Stage.PHASE_A_INTENT)
        self.store.mark_stage_completed("m2_short", Stage.GATE_INTENT)
        st = self.store.load_state("m2_short")
        st.current_stage = Stage.PHASE_A_PLAN
        self.store.save_state(st)

        short_transport = _ScriptedVLMTransport(
            {
                "bibles_and_script_result": [
                    {
                        "style_anchor": "warm film",
                        "characters": [
                            {
                                "asset_id": "char_01",
                                "name": "Maid",
                                "description": "Black dress",
                                "visual_traits": "ribbon",
                                "generation_prompt": "maid portrait --ar 3:4 --style raw --q 2",
                                "uses_upload_index": 0,
                            }
                        ],
                        "scenes": [
                            {
                                "asset_id": "scene_01",
                                "name": "Cafe",
                                "location_desc": "cafe counter",
                                "lighting_time": "afternoon",
                                "spatial_layout": "wooden table",
                                "fixed_props": ["coffee cup", "generation_prompt_base_text_for_scene_only"],
                                "generation_prompt": "cafe interior --ar 16:9",
                            }
                        ],
                        "audios": [],
                        "script_markdown": "## Scene 1 [scene_01]\n[char_01] stands in the cafe.",
                    }
                ],
                "storyboard_chunk_result": [
                    {
                        "chunk_summary_zh": "15s direct",
                        "carryover_state_zh": "done",
                        "shots": [
                            {
                                "shot_title_zh": "s1",
                                "scene_id": "scene_01",
                                "duration_sec": 5,
                                "characters": ["char_01"],
                                "anchor_mode": "keyframe",
                                "keyframe_prompt": "shot1 --ar 16:9",
                                "start_state_zh": "a",
                                "action_zh": "b",
                                "end_state_zh": "c",
                                "dialogue": "",
                                "speaker": "",
                                "audio_mode": "ambient_only",
                                "camera_and_audio_zh": "d",
                                "h3_prompt": "<scene_01> <char_01> smiles --style raw",
                            }
                        ],
                    }
                ],
            }
        )
        tools = ToolRegistry()
        engine = PipelineEngine(self.store, self.resources, tools, self.bus)
        register_phase_a_runtime(engine, tools, VLMClient(self.cfg, http_session=short_transport))
        engine.run_project("m2_short", stop_after_stage=Stage.PHASE_A_PLAN)

        # Neither react_step_decision nor task_dag_result was called; TaskDAG was synthesized deterministically
        called_schemas = [c["payload"]["response_format"]["json_schema"]["name"] for c in short_transport.calls]
        self.assertEqual(called_schemas, ["bibles_and_script_result"])
        dag = self.store.load_task_dag("m2_short")
        self.assertIsNotNone(dag)
        self.assertEqual(dag.estimated_shots, 3)

        bible = self.store.load_asset_bible("m2_short")
        self.assertNotIn("--ar", bible.characters[0].generation_prompt)
        self.assertNotIn("--style", bible.characters[0].generation_prompt)
        self.assertEqual(bible.scenes[0].fixed_props, ["coffee cup"])

    def test_official_h3_compiler_tag_cleanup_angle_cut_and_dialogue(self) -> None:
        bible = AssetBible(
            style_anchor="soft afternoon daylight live-action",
            characters=[
                CharacterAsset(
                    asset_id="char_01",
                    name="Maid",
                    description="Long black hair, black lace maid dress, white apron",
                    generation_prompt="maid",
                )
            ],
            scenes=[
                SceneAsset(
                    asset_id="scene_01",
                    name="Cafe Corner",
                    location_desc="Round walnut table beside L-shaped beige booth and arched window",
                    lighting_time="warm afternoon sunlight",
                    spatial_layout="table center, window left",
                )
            ],
            audios=[
                AudioAsset(
                    asset_id="audio_01",
                    name="Maid Voice",
                    speaker="char_01",
                    notes="soft youthful female voice",
                )
            ],
        )
        intent = IntentSpec(aspect_ratio="16:9", default_shot_sec=5, target_duration_sec=10, spoken_dialogue_needed=True)
        raw_shots = [
            {
                "shot_title_zh": "S1 开场坐姿",
                "scene_id": "scene_01",
                "duration_sec": 5,
                "characters": ["char_01"],
                "anchor_mode": "keyframe",
                "keyframe_prompt": "In <scene_02>, <char_01> sits by <scene-02> table",
                "start_state_zh": "坐在桌旁",
                "action_zh": "轻声开口说话",
                "end_state_zh": "微笑凝视",
                "dialogue": "欢迎光临",
                "speaker": "char_01",
                "audio_mode": "h3_ref_audio",
                "camera_and_audio_zh": "固定中景",
                "h3_prompt": "Medium shot in <scene_02> booth as <char_01> sits beside the walnut table at <scene-02>.",
                "soundscape_en": "Quiet indoor cafe room tone and subtle fabric rustle.",
                "music_en": "N/A",
            },
            {
                "shot_title_zh": "S2 俯拍切换视角",
                "scene_id": "scene_01",
                "duration_sec": 5,
                "characters": ["char_01"],
                "anchor_mode": "prev_tail",
                "keyframe_prompt": "",
                "start_state_zh": "切换高角度",
                "action_zh": "画面切换为俯视角度展示桌面与双腿姿态",
                "end_state_zh": "镜头定格",
                "dialogue": "",
                "speaker": "",
                "audio_mode": "ambient_only",
                "camera_and_audio_zh": "高角度俯拍视角",
                "h3_prompt": "Overhead high-angle view looking down at <char_01> beside <scene_01> table.",
                "soundscape_en": "Soft breathing and light cloth movement.",
                "music_en": "N/A",
            },
        ]
        sb = validate_and_repair_storyboard(raw_shots, bible, intent)
        s1, s2 = sb.shots

        # Shot 1: hallucinated <scene_02>/<scene-02> cleaned in both keyframe_prompt and h3_prompt
        self.assertNotIn("scene_02", s1.keyframe_prompt)
        self.assertNotIn("scene-02", s1.keyframe_prompt)
        self.assertIn("scene_01", s1.keyframe_prompt)
        self.assertNotIn("scene_02", s1.h3_prompt)
        self.assertNotIn("scene-02", s1.h3_prompt)
        self.assertIn("<Audio 1> is the voice-timbre reference for <Subject 1> (S1)", s1.h3_prompt)
        self.assertIn("<Subject 1> (S1) says: <d>[Chinese] 欢迎光临</d>", s1.h3_prompt)
        self.assertIn("Quiet indoor cafe room tone and subtle fabric rustle.", s1.h3_prompt)

        # Shot 2: same-scene dramatic angle jump (俯拍/高角度) auto-upgrades prev_tail -> keyframe
        self.assertEqual(s2.anchor_mode, AnchorMode.KEYFRAME.value)
        self.assertTrue(bool(s2.keyframe_prompt))
        self.assertIn("[keyframe completion + reference generation]", s2.h3_prompt)

    def test_clarifying_items_and_director_answers_injection(self) -> None:
        self.store.create_project(user_prompt="女仆咖啡厅测试", project_id="m2_clarify")
        seen_bibles_prompts: list[str] = []

        class _AnswerCapturingTransport(_ScriptedVLMTransport):
            def post(self, url: str, headers=None, json=None, timeout=None):
                for msg in (json or {}).get("messages", []):
                    if msg.get("role") == "user":
                        c = msg.get("content")
                        if isinstance(c, str):
                            seen_bibles_prompts.append(c)
                return super().post(url, headers=headers, json=json, timeout=timeout)

        transport = _AnswerCapturingTransport(
            {
                "intent_spec_result": [
                    {
                        "title": "咖啡厅测试",
                        "genre": "日常",
                        "visual_style": "natural",
                        "aspect_ratio": "16:9",
                        "target_duration_sec": 15,
                        "default_shot_sec": 5,
                        "spoken_dialogue_needed": False,
                        "language": "zh",
                        "summary": "女仆在咖啡厅",
                        "ref_image_notes": [],
                        "clarifying_questions": [],
                        "clarifying_items": [
                            {
                                "question": "镜头运动方式偏好（手持微晃/稳定器平滑推轨）？",
                                "options": ["手持微晃", "稳定器平滑推轨"],
                                "default_option": "稳定器平滑推轨",
                            }
                        ],
                        "recommended_defaults_zh": "稳定器平滑推轨",
                    }
                ],
                "bibles_and_script_result": [
                    {
                        "style_anchor": "natural",
                        "characters": [
                            {"asset_id": "char_01", "name": "Maid", "description": "d", "visual_traits": "", "generation_prompt": "p", "uses_upload_index": 0}
                        ],
                        "scenes": [
                            {"asset_id": "scene_01", "name": "Cafe", "location_desc": "cafe", "lighting_time": "afternoon", "spatial_layout": "table", "fixed_props": [], "generation_prompt": "empty cafe"}
                        ],
                        "audios": [],
                        "script_markdown": "## Scene 1 [scene_01]\n[char_01] stands.",
                    }
                ],
            }
        )
        tools = ToolRegistry()
        vlm = VLMClient(self.cfg, http_session=transport)
        rt = PhaseARuntime(store=self.store, resources=self.resources, vlm=vlm, tools=tools)
        rt.analyze_user_intent("m2_clarify")

        intent = self.store.load_intent("m2_clarify")
        self.assertEqual(intent.clarifying_questions, ["镜头运动方式偏好（手持微晃/稳定器平滑推轨）？"])
        self.assertEqual(intent.constraints["clarifying_items"][0]["options"], ["手持微晃", "稳定器平滑推轨"])

        intent.constraints["director_answers"] = [
            {"question": "镜头运动方式偏好（手持微晃/稳定器平滑推轨）？", "answer": "手持微晃"}
        ]
        self.store.save_intent("m2_clarify", intent)
        rt.write_script_and_bibles("m2_clarify")
        self.assertTrue(any("导演选择：手持微晃" in p for p in seen_bibles_prompts))

    def test_ref_only_and_h3_direct_storyboard_and_scene_ref_binding(self) -> None:
        bible = AssetBible(
            style_anchor="soft afternoon daylight",
            characters=[
                CharacterAsset(
                    asset_id="char_01",
                    name="Maid",
                    description="maid in black dress",
                    generation_prompt="maid",
                    source_ref_path="char_ref.png",
                )
            ],
            scenes=[
                SceneAsset(
                    asset_id="scene_01",
                    name="Vintage Cafe",
                    location_desc="round walnut table beside arched window",
                    lighting_time="warm afternoon sunlight",
                    spatial_layout="table center",
                )
            ],
        )
        intent = IntentSpec(aspect_ratio="16:9", default_shot_sec=5, target_duration_sec=10)

        # 1) REF_ONLY: forces ref_only even on scene/angle cuts, compiles [reference generation], omits keyframe_prompt
        raw_ref_only = [
            {
                "shot_title_zh": "俯拍开场",
                "scene_id": "scene_01",
                "duration_sec": 5,
                "characters": ["char_01"],
                "anchor_mode": "keyframe",
                "keyframe_prompt": "should be stripped",
                "action_zh": "俯拍女仆微笑",
                "camera_and_audio_zh": "高角度俯拍",
                "h3_prompt": "Overhead high-angle shot of <char_01> smiling inside <scene_01>.",
            }
        ]
        sb_ref = validate_and_repair_storyboard(raw_ref_only, bible, intent, workflow_mode=WorkflowMode.REF_ONLY)
        self.assertEqual(sb_ref.shots[0].anchor_mode, AnchorMode.REF_ONLY.value)
        self.assertEqual(sb_ref.shots[0].keyframe_prompt, "")
        self.assertIn("[reference generation]", sb_ref.shots[0].h3_prompt)
        self.assertEqual(len(sb_ref.shots[0].picture_bindings), 2)

        # 2) H3_DIRECT: imageless scene_01 substituted as text (not bound to Picture 2), multi-shot [Shot 1] / [Shot 2] in retention_analysis
        raw_direct = [
            {
                "shot_title_zh": "10秒多镜直出",
                "scene_id": "scene_01",
                "duration_sec": 10,
                "characters": ["char_01"],
                "anchor_mode": "prev_tail",
                "keyframe_prompt": "should be stripped",
                "action_zh": "招手后切近景微笑",
                "h3_prompt": "[Shot 1] <char_01> waves by the window in <scene_01>. [Shot 2] At 00:05.000, the camera cuts to a close-up as <char_01> smiles warmly.",
            }
        ]
        sb_direct = validate_and_repair_storyboard(
            raw_direct, bible, intent, workflow_mode=WorkflowMode.H3_DIRECT, max_direct_clip_sec=10.0
        )
        sh = sb_direct.shots[0]
        self.assertEqual(sh.anchor_mode, AnchorMode.REF_ONLY.value)
        self.assertEqual(sh.keyframe_prompt, "")
        self.assertEqual(len(sh.picture_bindings), 1)
        self.assertEqual(sh.picture_bindings[0].asset_id, "char_01")
        self.assertIn("<Subject 1> (appears in [Shot 1], [Shot 2])", sh.h3_prompt)
        self.assertIn("\n[Shot 2] At 00:05.000", sh.h3_prompt)
        self.assertNotIn("<Picture 2>", sh.h3_prompt)
        self.assertNotIn("scene_01", sh.h3_prompt)

        # 3) Uploaded scene ref binds SceneAsset.source_ref_path in write_script_and_bibles
        self.store.create_project(
            user_prompt="女仆咖啡厅测试",
            run_mode=RunMode.AUTO,
            workflow_mode=WorkflowMode.H3_DIRECT,
            project_id="m2_scene_bind",
        )
        up_scene = self.store.add_uploaded_ref("m2_scene_bind", self.sample_img, "cafe_bg.png")
        self.store.save_intent(
            "m2_scene_bind",
            IntentSpec(
                title="Cafe",
                aspect_ratio="16:9",
                target_duration_sec=10,
                constraints={
                    "ref_image_notes": [
                        {"ref_index": 1, "ref_role": "scene", "visual_description": "cafe", "suggested_role": "scene"}
                    ]
                },
            ),
        )
        transport = _ScriptedVLMTransport(
            {
                "bibles_and_script_result": [
                    {
                        "style_anchor": "natural",
                        "characters": [
                            {"asset_id": "char_01", "name": "Maid", "description": "maid", "visual_traits": "", "generation_prompt": "maid", "uses_upload_index": 0}
                        ],
                        "scenes": [
                            {"asset_id": "scene_01", "name": "Cafe", "location_desc": "cafe", "lighting_time": "afternoon", "spatial_layout": "table", "fixed_props": [], "generation_prompt": "empty cafe"}
                        ],
                        "audios": [],
                        "script_markdown": "## Scene 1 [scene_01]\n[char_01] waves.",
                    }
                ],
                "storyboard_chunk_result": [
                    {
                        "chunk_summary_zh": "10s direct clip",
                        "carryover_state_zh": "done",
                        "shots": [
                            {
                                "shot_title_zh": "合镜直出",
                                "scene_id": "scene_01",
                                "duration_sec": 10,
                                "characters": ["char_01"],
                                "anchor_mode": "keyframe",
                                "keyframe_prompt": "ignored",
                                "start_state_zh": "站在窗边",
                                "action_zh": "挥手微笑",
                                "end_state_zh": "近景微笑",
                                "dialogue": "",
                                "speaker": "",
                                "audio_mode": "ambient_only",
                                "camera_and_audio_zh": "缓推",
                                "h3_prompt": "[Shot 1] <char_01> waves in <scene_01>. [Shot 2] At 00:05.000, the camera cuts to close-up.",
                                "soundscape_en": "Quiet room tone.",
                                "music_en": "N/A",
                            }
                        ],
                    }
                ],
            }
        )
        rt = PhaseARuntime(
            store=self.store,
            resources=self.resources,
            vlm=VLMClient(self.cfg, http_session=transport),
            tools=ToolRegistry(),
        )
        rt.write_script_and_bibles("m2_scene_bind")
        saved_bible = self.store.load_asset_bible("m2_scene_bind")
        self.assertEqual(saved_bible.scenes[0].source_ref_path, str(up_scene))
        rt.split_storyboard_shots("m2_scene_bind")
        sb_saved = self.store.load_storyboard("m2_scene_bind")
        self.assertEqual(sb_saved.shots[0].anchor_mode, AnchorMode.REF_ONLY.value)
        self.assertEqual(len(sb_saved.shots[0].picture_bindings), 1)
        self.assertEqual(sb_saved.shots[0].picture_bindings[0].asset_id, "scene_01")

    def test_prompts_focus_on_action_camera_env_expression_and_modes(self) -> None:
        for p_txt in (INTENT_SYSTEM_PROMPT, BIBLES_SCRIPT_SYSTEM_PROMPT):
            self.assertIn("动作", p_txt)
            self.assertIn("运镜", p_txt)
            self.assertIn("环境", p_txt)
            self.assertIn("表情", p_txt)
            self.assertNotIn("咖啡杯", p_txt)

        std_p = build_storyboard_system_prompt(WorkflowMode.STANDARD)
        self.assertIn('"keyframe"', std_p)
        self.assertIn("动作", std_p)
        self.assertIn("运镜", std_p)

        ref_p = build_storyboard_system_prompt(WorkflowMode.REF_ONLY)
        self.assertIn("纯 Ref2V 免首帧模式", ref_p)

        dir_p = build_storyboard_system_prompt(WorkflowMode.H3_DIRECT, max_direct_clip_sec=12.0)
        self.assertIn("4~12 秒", dir_p)
        self.assertIn("[Shot 2]", dir_p)
