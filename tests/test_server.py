"""Async integration tests for aiohttp REST endpoints and SSE streaming."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import tempfile
import unittest

from aiohttp.test_utils import AioHTTPTestCase

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from film_studio.config import StudioConfig
from film_studio.engine import PipelineEngine, StageOutcome
from film_studio.events import EventBus
from film_studio.models import (
    AnchorMode,
    AssetBible,
    CharacterAsset,
    PictureBinding,
    ProjectStatus,
    SceneAsset,
    ShotSpec,
    Stage,
    Storyboard,
    WorkflowMode,
)
from film_studio.resources import ResourceOrchestrator
from film_studio.server import create_app
from film_studio.store import ProjectStore
from film_studio.tools import ToolRegistry


class TestStudioServer(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.bus = EventBus()
        self.cfg = StudioConfig(root_dir=root)
        self.store = ProjectStore(root / "projects", event_bus=self.bus)
        self.resources = ResourceOrchestrator(
            self.cfg,
            event_bus=self.bus,
            auto_cleanup=False,
            ram_probe_fn=lambda: 16.0,
            gpu_probe_fn=lambda: (16303, 14500, 1803),
        )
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

        from film_studio.vlm_client import VLMClient

        class _PingResp:
            def __init__(self, content_obj: dict) -> None:
                self.status_code = 200
                self.ok = True
                self._payload = {"choices": [{"message": {"content": json.dumps(content_obj, ensure_ascii=False)}}]}
                self.text = json.dumps(self._payload, ensure_ascii=False)

            def json(self):
                return self._payload

        class _PingSess:
            def post(self, *args, json=None, **kwargs):
                rf = (json or {}).get("response_format") or {}
                name = (rf.get("json_schema") or {}).get("name", "")
                if name == "shot_h3_revise" or "shot_h3_revise" in str(json):
                    return _PingResp(
                        {
                            "shot_title_zh": "平视缓推挥手",
                            "start_state_zh": "char_01站在scene_01窗旁木桌侧，右手自然垂落",
                            "action_zh": "char_01抬起右手面向镜头缓缓挥手，同时眉头舒展嘴角上扬微笑",
                            "end_state_zh": "char_01保持挥手微笑定格于画面中央",
                            "camera_and_audio_zh": "平视中景缓推至近景，轻微风声与衣料摩擦声",
                            "keyframe_prompt": "Eye-level medium shot in <scene_01> by sunlit window, <char_01> standing upright looking directly toward camera with relaxed shoulders",
                            "h3_body_en": "Eye-level medium shot inside <scene_01> beside the sunlit wooden window as <char_01> raises her right hand and waves slowly toward the lens while breaking into a clear smile. The camera pushes in slowly at eye level to a closer portrait.",
                            "soundscape_en": "Soft cloth rustle and quiet room ambience.",
                            "music_en": "N/A",
                        }
                    )
                if name == "shot_h3_rewrite" or "shot_h3_rewrite" in str(json):
                    return _PingResp(
                        {
                            "h3_body_en": "In <scene_01>, <char_01> sits on the wooden table and smiles naturally as the camera pushes in with small amplitude at slow speed.",
                            "soundscape_en": "Quiet coffee-shop room tone and gentle fabric movement.",
                            "music_en": "N/A",
                        }
                    )
                return _PingResp({"ok": True})

        self.vlm_client = VLMClient(self.cfg, http_session=_PingSess())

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

    async def test_health_and_resource_status_and_dashboard(self) -> None:
        r_root = await self.client.get("/")
        self.assertEqual(r_root.status, 200)
        html = await r_root.text()
        self.assertIn("Film Studio", html)

        r_health = await self.client.get("/api/health")
        self.assertEqual(r_health.status, 200)
        self.assertEqual((await r_health.json())["milestone"], 1)

        r_res = await self.client.get("/api/resources/status")
        self.assertEqual(r_res.status, 200)
        res_json = await r_res.json()
        self.assertEqual(res_json["gpu_total_mib"], 16303)
        self.assertEqual(res_json["ram_available_gib"], 16.0)

    async def test_project_lifecycle_run_gate_and_sse(self) -> None:
        r_create = await self.client.post(
            "/api/projects",
            json={"user_prompt": "复古咖啡馆故事", "run_mode": "interactive", "project_id": "srv_01"},
        )
        self.assertEqual(r_create.status, 201)

        r_run = await self.client.post("/api/projects/srv_01/run")
        self.assertEqual(r_run.status, 202)

        # Wait briefly for background thread to pause at GATE_INTENT
        for _ in range(40):
            r_get = await self.client.get("/api/projects/srv_01")
            data = await r_get.json()
            if data["status"] == ProjectStatus.PAUSED_AT_GATE.value:
                break
            await asyncio.sleep(0.05)
        self.assertEqual(data["active_gate"], Stage.GATE_INTENT.value)

        # SSE replay + live stream test
        sse_resp = await self.client.get("/api/projects/srv_01/events?after=0")
        self.assertEqual(sse_resp.status, 200)
        self.assertEqual(sse_resp.headers["Content-Type"], "text/event-stream")

        # Approve gate and trigger live completion events
        r_gate = await self.client.post(
            "/api/projects/srv_01/gate",
            json={"action": "approve", "feedback": "go", "resume": True},
        )
        self.assertEqual(r_gate.status, 200)

        collected = ""
        for _ in range(30):
            chunk = await asyncio.wait_for(sse_resp.content.readany(), timeout=2.0)
            if not chunk:
                break
            collected += chunk.decode("utf-8")
            if "gate.approved" in collected and "gate.paused" in collected:
                break
        sse_resp.close()

        self.assertIn("event: project.created", collected)
        self.assertIn("event: stage.completed", collected)
        self.assertIn("event: gate.approved", collected)

        for _ in range(40):
            if not self.engine.is_running("srv_01"):
                break
            await asyncio.sleep(0.05)
        self.assertFalse(self.engine.is_running("srv_01"))

    async def test_global_sse_snapshot(self) -> None:
        resp = await self.client.get("/api/events?once=1")
        self.assertEqual(resp.status, 200)
        text = await resp.text()
        self.assertIn("event: resource.snapshot", text)
        # Validate JSON payload inside data line
        data_lines = [ln[6:] for ln in text.splitlines() if ln.startswith("data: ")]
        self.assertTrue(len(data_lines) >= 1)
        snap = json.loads(data_lines[0])
        self.assertEqual(snap["gpu_total_mib"], 16303)

    async def test_uploads_intent_update_and_artifacts_endpoints(self) -> None:
        import base64

        png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
        r_create = await self.client.post(
            "/api/projects",
            json={
                "user_prompt": "咖啡馆故事",
                "project_id": "art_srv",
                "ref_images": [{"filename": "maid.png", "data_url": f"data:image/png;base64,{png_b64}"}],
            },
        )
        self.assertEqual(r_create.status, 201)

        from film_studio.models import IntentSpec

        self.store.save_intent(
            "art_srv",
            IntentSpec(
                title="初始",
                constraints={"ref_image_notes": [{"ref_index": 1, "ref_role": "character"}]},
            ),
        )
        r_intent = await self.client.put(
            "/api/projects/art_srv/intent",
            json={
                "title": "咖啡馆午后",
                "aspect_ratio": "9:16",
                "target_duration_sec": 20,
                "constraints": {
                    "director_answers": [{"question": "运镜?", "answer": "手持微晃"}],
                },
            },
        )
        self.assertEqual(r_intent.status, 200)
        updated_intent = await r_intent.json()
        self.assertEqual(
            updated_intent["constraints"]["ref_image_notes"],
            [{"ref_index": 1, "ref_role": "character"}],
        )
        self.assertEqual(
            updated_intent["constraints"]["director_answers"],
            [{"question": "运镜?", "answer": "手持微晃"}],
        )
        self.assertEqual((await r_intent.json())["aspect_ratio"], "9:16")

        r_art = await self.client.get("/api/projects/art_srv/artifacts")
        self.assertEqual(r_art.status, 200)
        art = await r_art.json()
        self.assertEqual(art["uploaded_refs"], ["maid.png"])
        self.assertEqual(art["intent_spec"]["title"], "咖啡馆午后")

        # File serving endpoint + traversal protection
        r_file = await self.client.get("/api/projects/art_srv/files/assets/uploads/maid.png")
        self.assertEqual(r_file.status, 200)
        body = await r_file.read()
        self.assertTrue(body.startswith(b"\x89PNG"))

        r_bad = await self.client.get("/api/projects/art_srv/files/../../config.json")
        self.assertIn(r_bad.status, (400, 404))

        # Static workbench assets & backends description
        r_idx = await self.client.get("/")
        self.assertEqual(r_idx.status, 200)
        self.assertEqual(r_idx.headers.get("Cache-Control"), "no-store")
        r_js = await self.client.get("/static/app.js")
        self.assertEqual(r_js.status, 200)
        self.assertEqual(r_js.headers.get("Cache-Control"), "no-store")
        r_css = await self.client.get("/static/app.css")
        self.assertEqual(r_css.status, 200)
        r_be = await self.client.get("/api/backends")
        self.assertEqual(r_be.status, 200)

        # Register shot reroll & assemble tools to test endpoints
        from film_studio.models import AssetBible, CharacterAsset, Phase, SceneAsset, ShotSpec, Storyboard

        self.store.save_asset_bible(
            "art_srv",
            AssetBible(
                characters=[CharacterAsset(asset_id="char_01", name="Maid", description="d", generation_prompt="old")],
                scenes=[SceneAsset(asset_id="scene_01", name="Cafe", location_desc="cafe", lighting_time="noon", spatial_layout="bar", generation_prompt="empty")],
            ),
        )
        self.store.save_storyboard(
            "art_srv",
            Storyboard(shots=[ShotSpec(shot_id=1, shot_title_zh="s1", duration_sec=5)]),
        )

        r_script = await self.client.put("/api/projects/art_srv/script", json={"script_md": "## Edited Script"})
        self.assertEqual(r_script.status, 200)
        self.assertEqual(self.store.load_script("art_srv"), "## Edited Script")

        r_bible = await self.client.put(
            "/api/projects/art_srv/asset-bible",
            json={"kind": "character", "asset_id": "char_01", "generation_prompt": "new portrait prompt"},
        )
        self.assertEqual(r_bible.status, 200)
        self.assertEqual(self.store.load_asset_bible("art_srv").characters[0].generation_prompt, "new portrait prompt")

        r_shot_edit = await self.client.put(
            "/api/projects/art_srv/shots/1",
            json={"h3_prompt": "new video prompt", "duration_sec": 7, "anchor_mode": "prev_tail"},
        )
        self.assertEqual(r_shot_edit.status, 200)
        edited_sb = self.store.load_storyboard("art_srv")
        self.assertEqual(edited_sb.shots[0].h3_prompt, "new video prompt")
        self.assertEqual(edited_sb.shots[0].duration_sec, 7.0)
        self.assertEqual(edited_sb.shots[0].aligned_frames, 175)
        self.assertIn("new video prompt", self.store.load_storyboard_markdown("art_srv"))

        reroll_calls = []

        @self.tools.tool(name="render_h3_shot", phase=Phase.PHASE_D, description="mock render")
        def _mock_render(project_id: str, shot_ids=None, force: bool = False):
            reroll_calls.append((project_id, shot_ids, force))
            return {"rendered": shot_ids or [1]}

        @self.tools.tool(name="assemble_final_film", phase=Phase.PHASE_E, description="mock assemble")
        def _mock_assemble(project_id: str, enable_loudnorm: bool = True):
            return {"final_mp4": "final/final_merged.mp4", "loudnorm": enable_loudnorm}

        r_reroll = await self.client.post(
            "/api/projects/art_srv/shots/1/reroll",
            json={"reason": "fix flicker", "reassemble": True},
        )
        self.assertEqual(r_reroll.status, 200)
        self.assertEqual(reroll_calls, [("art_srv", [1], True)])

        r_asm = await self.client.post("/api/projects/art_srv/assemble", json={"enable_loudnorm": False})
        self.assertEqual(r_asm.status, 200)
        self.assertFalse((await r_asm.json())["loudnorm"])

        r_del = await self.client.delete("/api/projects/art_srv")
        self.assertEqual(r_del.status, 200)
        r_gone = await self.client.get("/api/projects/art_srv")
        self.assertEqual(r_gone.status, 404)

    async def test_vlm_config_endpoints_masking_and_connectivity_ping(self) -> None:
        r_put = await self.client.put(
            "/api/vlm",
            json={
                "active_preset": "remote_openai",
                "mode": "remote",
                "base_url": "https://api.example.invalid/v1",
                "api_key": "sk-secret-1234",
                "model": "gpt-4o",
                "response_format_mode": "json_object",
                "short_film_direct_plan": True,
            },
        )
        self.assertEqual(r_put.status, 200)
        body = await r_put.json()
        self.assertEqual(body["mode"], "remote")
        self.assertEqual(body["model"], "gpt-4o")
        self.assertTrue(body["has_api_key"])
        self.assertNotIn("sk-secret-1234", json.dumps(body))

        # Updating model without api_key keeps previously saved secret
        r_put2 = await self.client.put(
            "/api/vlm",
            json={"active_preset": "remote_openai", "model": "gpt-4.1"},
        )
        self.assertEqual(r_put2.status, 200)
        body2 = await r_put2.json()
        self.assertTrue(body2["has_api_key"])
        self.assertEqual(self.cfg.resolved_vlm().api_key, "sk-secret-1234")
        self.assertEqual(self.cfg.resolved_vlm().model, "gpt-4.1")

        r_test = await self.client.post("/api/vlm/test")
        self.assertEqual(r_test.status, 200)
        ping = await r_test.json()
        self.assertTrue(ping["ok"])
        self.assertEqual(ping["mode"], "remote")
        self.assertTrue((self.cfg.root_dir / "config.json").is_file())

        # Verify Chinese shot editing + 1-click Chinese-to-English Ref2VA H3 rewrite endpoint
        from film_studio.models import AssetBible, CharacterAsset, PictureBinding, SceneAsset, ShotSpec, Storyboard

        self.store.create_project(user_prompt="中文审片重编测试", project_id="rw_srv")
        self.store.save_asset_bible(
            "rw_srv",
            AssetBible(
                style_anchor="soft afternoon daylight",
                characters=[CharacterAsset(asset_id="char_01", name="Maid", description="maid dress", generation_prompt="maid")],
                scenes=[SceneAsset(asset_id="scene_01", name="Cafe", location_desc="wooden table", lighting_time="afternoon", spatial_layout="center")],
            ),
        )
        self.store.save_storyboard(
            "rw_srv",
            Storyboard(
                aspect_ratio="16:9",
                estimated_total_sec=5.0,
                shots=[
                    ShotSpec(
                        shot_id=1,
                        shot_title_zh="镜1",
                        scene_id="scene_01",
                        duration_sec=5.0,
                        characters=["char_01"],
                        picture_bindings=[
                            PictureBinding(slot=1, asset_id="char_01", role="character"),
                            PictureBinding(slot=2, asset_id="scene_01", role="scene"),
                        ],
                    )
                ],
            ),
        )
        r_rw = await self.client.post(
            "/api/projects/rw_srv/shots/1/rewrite-h3",
            json={
                "start_state_zh": "女仆坐在木桌面上",
                "action_zh": "微笑摆手并缓推近景",
                "end_state_zh": "微笑定格",
                "camera_and_audio_zh": "缓推，安静环境音",
            },
        )
        self.assertEqual(r_rw.status, 200)
        rewritten = await r_rw.json()
        self.assertEqual(rewritten["action_zh"], "微笑摆手并缓推近景")
        self.assertIn("subject_definitions:", rewritten["h3_prompt"])
        self.assertIn("detailed_description:", rewritten["h3_prompt"])
        self.assertIn("<Subject 1>", rewritten["h3_prompt"])
        self.assertIn("<Subject 2>", rewritten["h3_prompt"])
        self.assertIn("sits on the wooden table", rewritten["h3_prompt"])

        # Workflow mode creation, switching, vlm max_direct_clip_sec, and 15s shot edit in h3_direct
        r_bad_wf = await self.client.post(
            "/api/projects",
            json={"user_prompt": "test", "workflow_mode": "bad_mode"},
        )
        self.assertEqual(r_bad_wf.status, 400)

        r_direct = await self.client.post(
            "/api/projects",
            json={"user_prompt": "direct mode test", "workflow_mode": "h3_direct"},
        )
        self.assertEqual(r_direct.status, 201)
        direct_proj = await r_direct.json()
        self.assertEqual(direct_proj["workflow_mode"], WorkflowMode.H3_DIRECT.value)

        r_sw = await self.client.put(
            f"/api/projects/{direct_proj['project_id']}/workflow-mode",
            json={"workflow_mode": "ref_only"},
        )
        self.assertEqual(r_sw.status, 200)
        self.assertEqual((await r_sw.json())["workflow_mode"], "ref_only")

        await self.client.put(
            f"/api/projects/{direct_proj['project_id']}/workflow-mode",
            json={"workflow_mode": "h3_direct"},
        )
        self.store.save_storyboard(
            direct_proj["project_id"],
            Storyboard(
                aspect_ratio="16:9",
                estimated_total_sec=15.0,
                shots=[ShotSpec(shot_id=1, shot_title_zh="单段15秒", scene_id="scene_01", duration_sec=10.0)],
            ),
        )
        r_shot15 = await self.client.put(
            f"/api/projects/{direct_proj['project_id']}/shots/1",
            json={"duration_sec": 15, "anchor_mode": "ref_only"},
        )
        self.assertEqual(r_shot15.status, 200)
        shot15 = await r_shot15.json()
        self.assertEqual(shot15["duration_sec"], 15.0)
        self.assertEqual(shot15["anchor_mode"], "ref_only")

        r_vlm = await self.client.put("/api/vlm", json={"max_direct_clip_sec": 12})
        self.assertEqual(r_vlm.status, 200)
        self.assertEqual((await r_vlm.json())["max_direct_clip_sec"], 12.0)

        # AI feedback-based shot + keyframe revision on rw_srv
        r_rev_empty = await self.client.post("/api/projects/rw_srv/shots/1/revise", json={"feedback": "   "})
        self.assertEqual(r_rev_empty.status, 400)

        r_rev = await self.client.post(
            "/api/projects/rw_srv/shots/1/revise",
            json={"anchor_mode": "keyframe", "feedback": "改成平视缓推，抬手向镜头挥手并微笑"},
        )
        self.assertEqual(r_rev.status, 200)
        rev_data = await r_rev.json()
        self.assertEqual(rev_data["shot_title_zh"], "平视缓推挥手")
        self.assertIn("挥手", rev_data["action_zh"])
        self.assertIn("scene_01", rev_data["keyframe_prompt"])
        self.assertIn("char_01", rev_data["keyframe_prompt"])
        self.assertIn("Eye-level medium shot", rev_data["h3_prompt"])
        self.assertIn("<Subject 1>", rev_data["h3_prompt"])

        # Completed-project rollback with reset_artifacts=True & resume=True
        from film_studio.models import ShotStatus
        self.store.create_project(user_prompt="成片回滚测验", run_mode="auto", project_id="comp_rb")
        for st in (
            Stage.PHASE_A_INTENT,
            Stage.GATE_INTENT,
            Stage.PHASE_A_PLAN,
            Stage.PHASE_B_ASSETS,
            Stage.PHASE_C_ASSET_QA,
            Stage.GATE_ASSETS,
            Stage.PHASE_C_SCRIPT_SHOTS,
            Stage.GATE_SHOTS,
            Stage.PHASE_B_KEYFRAMES,
            Stage.PHASE_D_RENDER,
            Stage.PHASE_E_ASSEMBLE,
            Stage.COMPLETED,
        ):
            self.store.mark_stage_completed("comp_rb", st)
        self.store.save_storyboard(
            "comp_rb",
            Storyboard(
                aspect_ratio="16:9",
                estimated_total_sec=5.0,
                shots=[
                    ShotSpec(
                        shot_id=1,
                        shot_title_zh="旧镜",
                        scene_id="scene_01",
                        duration_sec=5.0,
                        anchor_mode=AnchorMode.KEYFRAME,
                        keyframe_path="keyframes/shot_01.png",
                        clip_path="clips/shot_01.mp4",
                        status=ShotStatus.RENDERED,
                    )
                ],
            ),
        )
        r_rb = await self.client.post(
            "/api/projects/comp_rb/rollback",
            json={
                "target_stage": "PHASE_D_RENDER",
                "reason": "重渲染第1镜提升表情",
                "reset_artifacts": True,
                "resume": False,
            },
        )
        self.assertEqual(r_rb.status, 200)
        rb_state = await r_rb.json()
        self.assertNotEqual(rb_state["status"], ProjectStatus.COMPLETED.value)
        self.assertEqual(rb_state["current_stage"], Stage.PHASE_D_RENDER.value)
        self.assertNotIn(Stage.COMPLETED.value, rb_state["completed_stages"])
        rb_sb = self.store.load_storyboard("comp_rb")
        self.assertIsNone(rb_sb.shots[0].clip_path)
        self.assertEqual(rb_sb.shots[0].status, ShotStatus.KEYFRAME_READY.value)
        self.assertTrue(any(cp["feedback"] == "重渲染第1镜提升表情" for cp in rb_state["checkpoints"]))

        r_rb_run = await self.client.post(
            "/api/projects/comp_rb/rollback",
            json={"target_stage": "PHASE_D_RENDER", "reset_artifacts": True, "resume": True},
        )
        self.assertEqual(r_rb_run.status, 200)
        self.assertTrue((await r_rb_run.json())["resumed"])
        for _ in range(40):
            if not self.engine.is_running("comp_rb"):
                break
            await asyncio.sleep(0.05)
