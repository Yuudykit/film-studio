"""Tests for ToolRegistry phase enforcement and PipelineEngine state machine."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from film_studio.config import StudioConfig
from film_studio.engine import PipelineEngine, PipelineError, StageOutcome
from film_studio.events import EventBus
from film_studio.models import Phase, ProjectStatus, RunMode, Stage
from film_studio.resources import ResourceOrchestrator
from film_studio.store import ProjectStore
from film_studio.tools import ToolRegistry


class TestEngineAndTools(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.bus = EventBus()
        self.store = ProjectStore(root / "projects", event_bus=self.bus)
        self.cfg = StudioConfig(root_dir=root)
        self.resources = ResourceOrchestrator(
            self.cfg,
            event_bus=self.bus,
            auto_cleanup=False,
            ram_probe_fn=lambda: 16.0,
            gpu_probe_fn=lambda: (16303, 14000, 2303),
        )
        self.tools = ToolRegistry()
        self.executed_stages: list[Stage] = []

        @self.tools.tool(
            name="analyze_user_intent",
            phase=Phase.PHASE_A,
            description="Analyze prompt",
        )
        def _analyze(text: str) -> dict:
            return {"summary": text}

        @self.tools.tool(
            name="render_h3_shot",
            phase=Phase.PHASE_D,
            description="Render video",
        )
        def _render(shot_id: int) -> dict:
            return {"shot_id": shot_id}

        self.engine = PipelineEngine(self.store, self.resources, self.tools, self.bus, max_stage_retries=2)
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
            def _make_handler(stage: Stage):
                def _handler(ctx):
                    self.executed_stages.append(stage)
                    if stage == Stage.PHASE_A_INTENT:
                        res = ctx.invoke_tool("analyze_user_intent", {"text": ctx.state.user_prompt}, thought="clarify")
                        self.assertTrue(res.ok)
                    return StageOutcome(status="completed", message=f"done {stage.value}")
                return _handler

            self.engine.register_stage(st, _make_handler(st))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_tool_registry_blocks_cross_phase_invocation_and_logs_trace(self) -> None:
        self.store.create_project(user_prompt="phase check", project_id="tp_01")
        bad = self.tools.invoke(
            "render_h3_shot",
            {"shot_id": 1},
            allowed_phase=Phase.PHASE_A,
            project_store=self.store,
            project_id="tp_01",
            stage=Stage.PHASE_A_INTENT,
            thought="oops",
        )
        self.assertFalse(bad.ok)
        self.assertIn("Phase violation", bad.error)
        state = self.store.load_state("tp_01")
        self.assertEqual(len(state.traces), 1)
        self.assertEqual(state.traces[0].status, "error")

    def test_auto_mode_runs_all_stages_without_pausing(self) -> None:
        self.store.create_project(user_prompt="自动出片", run_mode=RunMode.AUTO, project_id="auto_01")
        final_state = self.engine.run_project("auto_01")
        self.assertEqual(final_state.status, ProjectStatus.COMPLETED.value)
        self.assertEqual(final_state.current_stage, Stage.COMPLETED.value)
        self.assertEqual(len(final_state.traces), 1)
        self.assertEqual(len(final_state.checkpoints), 3)

    def test_interactive_gates_pause_approve_and_resume_after_restart(self) -> None:
        self.store.create_project(user_prompt="交互导演", run_mode=RunMode.INTERACTIVE, project_id="int_01")

        s1 = self.engine.run_project("int_01")
        self.assertEqual(s1.status, ProjectStatus.PAUSED_AT_GATE.value)
        self.assertEqual(s1.active_gate, Stage.GATE_INTENT.value)

        self.engine.approve_gate("int_01", feedback="looks good")
        s2 = self.engine.run_project("int_01")
        self.assertEqual(s2.active_gate, Stage.GATE_ASSETS.value)

        # Simulate process restart before approving GATE_ASSETS
        new_engine = PipelineEngine(
            ProjectStore(self.store.projects_dir, event_bus=self.bus),
            self.resources,
            self.tools,
            self.bus,
        )
        for st, h in self.engine._handlers.items():
            new_engine.register_stage(st, h)

        self.executed_stages.clear()
        new_engine.approve_gate("int_01")
        s3 = new_engine.run_project("int_01")
        self.assertEqual(s3.active_gate, Stage.GATE_SHOTS.value)
        # Earlier completed stages must NOT be re-executed
        self.assertEqual(self.executed_stages, [Stage.PHASE_C_SCRIPT_SHOTS])

        new_engine.approve_gate("int_01")
        s4 = new_engine.run_project("int_01")
        self.assertEqual(s4.status, ProjectStatus.COMPLETED.value)

    def test_qa_bounce_back_and_retry_limit(self) -> None:
        self.store.create_project(user_prompt="质检重抽", run_mode=RunMode.AUTO, project_id="qa_01")
        qa_calls = 0

        def qa_handler(ctx):
            nonlocal qa_calls
            qa_calls += 1
            if qa_calls == 1:
                return StageOutcome(status="jump", next_stage=Stage.PHASE_B_ASSETS, message="fix face")
            return StageOutcome(status="completed")

        self.engine.register_stage(Stage.PHASE_C_ASSET_QA, qa_handler)
        final_state = self.engine.run_project("qa_01")
        self.assertEqual(final_state.status, ProjectStatus.COMPLETED.value)
        self.assertEqual(qa_calls, 2)
        self.assertEqual(self.executed_stages.count(Stage.PHASE_B_ASSETS), 2)

        # Exceeding max_stage_retries fails cleanly
        self.store.create_project(user_prompt="无限失败", run_mode=RunMode.AUTO, project_id="qa_fail")
        self.engine.register_stage(
            Stage.PHASE_C_ASSET_QA,
            lambda _ctx: StageOutcome(status="jump", next_stage=Stage.PHASE_B_ASSETS, message="always bad"),
        )
        with self.assertRaises(PipelineError):
            self.engine.run_project("qa_fail")
        failed = self.store.load_state("qa_fail")
        self.assertEqual(failed.status, ProjectStatus.FAILED.value)

    def test_gate_rejection_rolls_back(self) -> None:
        self.store.create_project(user_prompt="驳回", run_mode=RunMode.INTERACTIVE, project_id="rej_01")
        self.engine.run_project("rej_01")  # pauses at GATE_INTENT
        rolled = self.engine.reject_gate(
            "rej_01",
            rollback_to=Stage.PHASE_A_INTENT,
            feedback="need cyberpunk",
        )
        self.assertEqual(rolled.current_stage, Stage.PHASE_A_INTENT.value)
        self.assertNotIn(Stage.PHASE_A_INTENT.value, rolled.completed_stages)

    def test_failed_resume_resets_retry_budget_and_400_fails_fast(self) -> None:
        self.store.create_project(user_prompt="400测试", run_mode=RunMode.AUTO, project_id="fail_400")
        calls = {"n": 0}

        def render_handler(_ctx) -> StageOutcome:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("ComfyUI /prompt failed (400): prompt_outputs_failed_validation")
            return StageOutcome(status="completed")

        self.engine.register_stage(Stage.PHASE_D_RENDER, render_handler)

        with self.assertRaises(PipelineError):
            self.engine.run_project("fail_400")
        failed = self.store.load_state("fail_400")
        self.assertEqual(failed.status, ProjectStatus.FAILED.value)
        # 400 validation errors must fail immediately on attempt 1 without wasting retries
        self.assertEqual(calls["n"], 1)
        self.assertIn("validation error", failed.error or "")

        # Resuming from FAILED resets stage retry budget & clears stale error
        resumed = self.engine.run_project("fail_400")
        self.assertEqual(resumed.status, ProjectStatus.COMPLETED.value)
        self.assertEqual(calls["n"], 2)
        self.assertIsNone(resumed.error)
