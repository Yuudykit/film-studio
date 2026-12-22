"""Tests for ProjectStore, domain models, atomic persistence, and rollback."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
    TraceEntry,
    align_h3_frames,
)
from film_studio.store import ProjectNotFoundError, ProjectStore, ProjectValidationError


class TestProjectStore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.bus = EventBus()
        self.store = ProjectStore(self.root / "projects", event_bus=self.bus)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_align_h3_frames_17k_plus_5(self) -> None:
        for sec in (1, 3, 5, 6.5, 8, 10):
            frames = align_h3_frames(sec)
            self.assertEqual(frames % 17, 5)
            self.assertGreaterEqual(frames, max(5, round(sec * 24)))
        self.assertEqual(align_h3_frames(5.0), 124)  # 17*7 + 5 = 124

    def test_create_project_directory_tree_and_load(self) -> None:
        state = self.store.create_project(
            user_prompt="女仆在复古咖啡馆的30秒治愈短片",
            title="咖啡馆物语",
            run_mode=RunMode.INTERACTIVE,
            project_id="cafe_01",
        )
        self.assertEqual(state.project_id, "cafe_01")
        pdir = self.store.project_dir("cafe_01")
        for sub in ("assets/characters", "assets/scenes", "assets/uploads", "keyframes", "clips", "final"):
            self.assertTrue((pdir / sub).is_dir(), f"Missing subdir: {sub}")
        self.assertTrue((pdir / "project_state.json").is_file())
        self.assertTrue((pdir / "events.jsonl").is_file())

        loaded = self.store.load_state("cafe_01")
        self.assertEqual(loaded.title, "咖啡馆物语")
        self.assertEqual(loaded.current_stage, Stage.INIT.value)

    def test_rejects_unsafe_project_ids(self) -> None:
        for bad in ("../escape", "foo/bar", "bad space", ""):
            with self.assertRaises(ProjectValidationError):
                self.store.create_project(user_prompt="hi", project_id=bad)

    def test_load_missing_project_raises(self) -> None:
        with self.assertRaises(ProjectNotFoundError):
            self.store.load_state("does_not_exist")

    def test_save_and_load_all_artifacts(self) -> None:
        self.store.create_project(user_prompt="测试", project_id="art_01")

        intent = IntentSpec(
            title="Cafe",
            visual_style="anime warm",
            aspect_ratio="16:9",
            target_duration_sec=30,
        )
        self.store.save_intent("art_01", intent)
        self.assertEqual(self.store.load_intent("art_01").visual_style, "anime warm")

        bible = AssetBible(
            characters=[
                CharacterAsset(
                    asset_id="char_01",
                    name="Maid",
                    description="Victorian maid",
                    status=AssetStatus.LOCKED,
                )
            ],
            scenes=[
                SceneAsset(
                    asset_id="scene_01",
                    name="Cafe Counter",
                    location_desc="Warm wooden counter",
                )
            ],
        )
        self.store.save_asset_bible("art_01", bible)
        loaded_bible = self.store.load_asset_bible("art_01")
        self.assertIsNotNone(loaded_bible.get_asset("char_01"))
        self.assertIsNotNone(loaded_bible.get_asset("scene_01"))
        self.assertIsNone(loaded_bible.get_asset("missing"))

        self.store.save_script("art_01", "# Scene 1\nMaid pours coffee.")
        self.assertIn("Maid pours coffee", self.store.load_script("art_01"))

        sb = Storyboard(
            aspect_ratio="16:9",
            estimated_total_sec=10,
            shots=[
                ShotSpec(
                    shot_id=1,
                    shot_title_zh="开场",
                    scene_id="scene_01",
                    duration_sec=5,
                    anchor_mode=AnchorMode.KEYFRAME,
                    picture_bindings=[
                        PictureBinding(slot=1, asset_id="char_01", role="character"),
                        PictureBinding(slot=2, asset_id="scene_01", role="scene"),
                    ],
                ),
                ShotSpec(
                    shot_id=2,
                    shot_title_zh="接力",
                    scene_id="scene_01",
                    duration_sec=5,
                    anchor_mode=AnchorMode.PREV_TAIL,
                ),
            ],
        )
        self.store.save_storyboard("art_01", sb)
        loaded_sb = self.store.load_storyboard("art_01")
        self.assertEqual(loaded_sb.shots[0].aligned_frames, 124)
        self.assertEqual(loaded_sb.shots[0].picture_bindings[1].slot, 2)

        summary = self.store.artifact_summary("art_01")
        self.assertTrue(summary["intent_spec"])
        self.assertTrue(summary["asset_bible"])
        self.assertTrue(summary["script_md"])
        self.assertTrue(summary["shots_json"])
        self.assertFalse(summary["final_video"])

    def test_events_replay_and_monotonic_across_restart(self) -> None:
        self.store.create_project(user_prompt="事件测试", project_id="ev_01")
        e1 = self.store.record_event("ev_01", "custom.one", {"x": 1})
        e2 = self.store.record_event("ev_01", "custom.two", {"x": 2})
        self.assertGreater(e2.event_id, e1.event_id)

        replayed = self.store.read_events("ev_01", after_id=e1.event_id)
        self.assertEqual([e.event_type for e in replayed], ["custom.two"])

        # Simulate restart with a fresh EventBus & ProjectStore
        new_bus = EventBus()
        new_store = ProjectStore(self.root / "projects", event_bus=new_bus)
        e3 = new_store.record_event("ev_01", "custom.three", {"x": 3})
        self.assertGreater(e3.event_id, e2.event_id)

    def test_rollback_and_invalidate_shot(self) -> None:
        self.store.create_project(user_prompt="回滚测试", project_id="rb_01")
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
        ):
            self.store.mark_stage_completed("rb_01", st)

        sb = Storyboard(
            shots=[
                ShotSpec(shot_id=1, duration_sec=5, status=ShotStatus.RENDERED),
                ShotSpec(shot_id=2, duration_sec=5, status=ShotStatus.RENDERED),
            ]
        )
        self.store.save_storyboard("rb_01", sb)

        updated_sb = self.store.invalidate_shot("rb_01", 2, reason="flicker")
        self.assertEqual(updated_sb.shots[0].status, ShotStatus.RENDERED.value)
        self.assertEqual(updated_sb.shots[1].status, ShotStatus.PENDING.value)
        state = self.store.load_state("rb_01")
        self.assertNotIn(Stage.PHASE_D_RENDER.value, state.completed_stages)
        self.assertNotIn(Stage.PHASE_E_ASSEMBLE.value, state.completed_stages)
        self.assertIn(Stage.PHASE_B_KEYFRAMES.value, state.completed_stages)

        rolled = self.store.rollback_to_stage("rb_01", Stage.PHASE_B_ASSETS, reason="redo assets")
        self.assertEqual(rolled.current_stage, Stage.PHASE_B_ASSETS.value)
        self.assertEqual(
            rolled.completed_stages,
            [Stage.PHASE_A_INTENT.value, Stage.GATE_INTENT.value, Stage.PHASE_A_PLAN.value],
        )

    def test_append_trace_increments_step_id(self) -> None:
        self.store.create_project(user_prompt="trace", project_id="tr_01")
        self.store.append_trace("tr_01", TraceEntry(step_id=1, stage=Stage.PHASE_A_INTENT, tool_name="t1"))
        st = self.store.append_trace("tr_01", TraceEntry(step_id=1, stage=Stage.PHASE_A_INTENT, tool_name="t2"))
        self.assertEqual([t.step_id for t in st.traces], [1, 2])
