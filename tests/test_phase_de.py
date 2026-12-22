"""Tests for Milestone 4: Phase D rendering/relay + real FFmpeg Phase E assembly."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import av
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from film_studio.backends.base import VideoBackendRegistry, VideoGenRequest
from film_studio.config import PathsConfig, StudioConfig
from film_studio.engine import PipelineEngine
from film_studio.events import EventBus
from film_studio.models import (
    AnchorMode,
    AssetBible,
    CharacterAsset,
    Phase,
    PictureBinding,
    ProjectStatus,
    RunMode,
    SceneAsset,
    ShotSpec,
    ShotStatus,
    Stage,
    Storyboard,
)
from film_studio.phase_de import (
    extract_last_frame,
    register_phase_de_runtime,
    run_milestone4_render_and_assemble,
)
from film_studio.resources import ResourceOrchestrator
from film_studio.store import ProjectStore
from film_studio.tools import ToolRegistry

def _find_ffmpeg() -> Path:
    local = Path(__file__).resolve().parents[2] / "runtime" / "ffmpeg" / "bin" / "ffmpeg.exe"
    if local.is_file():
        return local
    found = shutil.which("ffmpeg")
    return Path(found) if found else local


REAL_FFMPEG = _find_ffmpeg()


def _make_synthetic_mp4(dest: Path, *, with_audio: bool, color: str = "blue") -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(REAL_FFMPEG),
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s=320x180:d=0.6:r=24",
    ]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440:duration=0.6:sample_rate=32000"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if with_audio:
        cmd += ["-c:a", "aac", "-shortest"]
    cmd.append(str(dest))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed creating test MP4: {res.stderr}")


class _MockVideoBackend:
    backend_type = "mock_h3"

    def __init__(self, name: str = "mock_h3") -> None:
        self.name = name
        self.requests: list[VideoGenRequest] = []

    def generate(self, req: VideoGenRequest) -> Path:
        self.requests.append(req)
        idx = len(self.requests)
        _make_synthetic_mp4(
            req.dest_path,
            with_audio=(idx % 2 == 1),  # alternate audio/silent to test FFmpeg anullsrc fill!
            color="teal" if idx == 1 else "maroon",
        )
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
        self.shutdown_called = False

    def ensure_comfy_phase(self, workload="video", **kwargs):
        self.phases.append(f"comfy:{workload}")
        return self.snapshot()

    def ensure_cpu_phase(self):
        self.phases.append("cpu")
        return self.snapshot()

    def guard_resources(self, **kwargs):
        return self.snapshot()

    def shutdown_all(self) -> None:
        self.shutdown_called = True


class TestMilestone4PhaseDE(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cfg = StudioConfig(
            root_dir=self.root,
            paths=PathsConfig(ffmpeg_bin=REAL_FFMPEG),
        )
        self.bus = EventBus()
        self.store = ProjectStore(self.root / "projects", event_bus=self.bus)
        self.resources = _StubResources(self.cfg, self.bus)

        state = self.store.create_project(
            user_prompt="咖啡馆成片测试",
            run_mode=RunMode.AUTO,
            project_id="m4_film",
        )
        pdir = self.store.project_dir(state.project_id)
        char_img = pdir / "assets" / "characters" / "char_01.png"
        scene_img = pdir / "assets" / "scenes" / "scene_01.png"
        kf_img = pdir / "keyframes" / "shot_01.png"
        for p, c in ((char_img, (200, 120, 120)), (scene_img, (120, 160, 200)), (kf_img, (150, 150, 180))):
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 64), color=c).save(p)

        self.store.save_asset_bible(
            "m4_film",
            AssetBible(
                characters=[CharacterAsset(asset_id="char_01", name="Maid", description="Maid", image_path=str(char_img))],
                scenes=[SceneAsset(asset_id="scene_01", name="Cafe", location_desc="Cafe", image_path=str(scene_img))],
            ),
        )
        self.store.save_storyboard(
            "m4_film",
            Storyboard(
                aspect_ratio="16:9",
                estimated_total_sec=10,
                shots=[
                    ShotSpec(
                        shot_id=1,
                        shot_title_zh="开场",
                        scene_id="scene_01",
                        duration_sec=5,
                        picture_bindings=[
                            PictureBinding(slot=1, asset_id="char_01", role="character"),
                            PictureBinding(slot=2, asset_id="scene_01", role="scene"),
                        ],
                        anchor_mode=AnchorMode.KEYFRAME,
                        keyframe_path=str(kf_img),
                        dialogue="欢迎光临复古咖啡馆。",
                        h3_prompt="In <Picture 2>, <Picture 1> greets warmly.",
                    ),
                    ShotSpec(
                        shot_id=2,
                        shot_title_zh="尾帧接力",
                        scene_id="scene_01",
                        duration_sec=5,
                        picture_bindings=[
                            PictureBinding(slot=1, asset_id="char_01", role="character"),
                            PictureBinding(slot=2, asset_id="scene_01", role="scene"),
                        ],
                        anchor_mode=AnchorMode.PREV_TAIL,
                        h3_prompt="In <Picture 2>, <Picture 1> pours coffee smoothly.",
                    ),
                ],
            ),
        )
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
        ):
            self.store.mark_stage_completed("m4_film", st)
        st_obj = self.store.load_state("m4_film")
        st_obj.current_stage = Stage.PHASE_D_RENDER
        self.store.save_state(st_obj)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @unittest.skipUnless(REAL_FFMPEG.is_file(), "FFmpeg binary required for real Phase E assembly test")
    def test_render_relay_real_ffmpeg_assembly_and_single_shot_reroll(self) -> None:
        vid_reg = VideoBackendRegistry()
        mock_backend = _MockVideoBackend()
        vid_reg.register("mock_h3", mock_backend)

        tools = ToolRegistry()
        engine = PipelineEngine(self.store, self.resources, tools, self.bus)
        register_phase_de_runtime(engine, tools, vid_reg, self.cfg)

        res = run_milestone4_render_and_assemble(
            "m4_film",
            store=self.store,
            resources=self.resources,
            tools=tools,
            engine=engine,
            max_shots=0,
            stop_all_after=True,
        )
        self.assertEqual(res["status"], ProjectStatus.COMPLETED.value)
        self.assertTrue(self.resources.shutdown_called)
        self.assertEqual(self.resources.phases, ["comfy:video", "cpu"])

        # Shot 1 used keyframe; Shot 2 automatically received Shot 1's extracted last_frame!
        self.assertEqual(len(mock_backend.requests), 2)
        self.assertEqual(mock_backend.requests[0].guide_frame_path.name, "shot_01.png")
        self.assertEqual(mock_backend.requests[1].guide_frame_path.name, "last_frame_01.png")
        self.assertTrue(mock_backend.requests[1].guide_frame_path.is_file())

        # Verify real FFmpeg final_merged.mp4 and subtitles.srt
        pdir = self.store.project_dir("m4_film")
        final_mp4 = pdir / "final" / "final_merged.mp4"
        srt_file = pdir / "final" / "subtitles.srt"
        self.assertTrue(final_mp4.is_file())
        self.assertTrue(srt_file.is_file())
        self.assertIn("欢迎光临复古咖啡馆", srt_file.read_text(encoding="utf-8"))

        with av.open(str(final_mp4)) as container:
            self.assertEqual(len(container.streams.video), 1)
            self.assertEqual(len(container.streams.audio), 1)
            self.assertEqual(container.streams.video[0].width, 960)
            self.assertEqual(container.streams.video[0].height, 544)

        # Test single-shot reroll only renders shot #2
        self.store.invalidate_shot("m4_film", 2, reason="re-roll test")
        sb_after = self.store.load_storyboard("m4_film")
        self.assertEqual(sb_after.shots[0].status, ShotStatus.RENDERED.value)
        self.assertEqual(sb_after.shots[1].status, ShotStatus.PENDING.value)

        tools.invoke(
            "render_h3_shot",
            {"project_id": "m4_film"},
            allowed_phase=Phase.PHASE_D,
            project_store=self.store,
            project_id="m4_film",
            stage=Stage.PHASE_D_RENDER,
        )
        self.assertEqual(len(mock_backend.requests), 3)
        self.assertEqual(mock_backend.requests[2].dest_path.name, "shot_02.mp4")

    @unittest.skipUnless(REAL_FFMPEG.is_file(), "FFmpeg binary required")
    def test_extract_last_frame_real_ffmpeg(self) -> None:
        mp4 = self.root / "clip.mp4"
        _make_synthetic_mp4(mp4, with_audio=False, color="green")
        out_png = self.root / "tail.png"
        extract_last_frame(mp4, out_png, REAL_FFMPEG)
        self.assertTrue(out_png.is_file())
        with Image.open(out_png) as im:
            self.assertEqual(im.size, (320, 180))
