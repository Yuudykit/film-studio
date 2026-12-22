"""Unit tests for ResourceOrchestrator using mocked subprocesses and HTTP endpoints."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from film_studio.config import (
    ComfyConfig,
    PathsConfig,
    ResourceThresholds,
    StudioConfig,
    VLMConfig,
)
from film_studio.events import EventBus
from film_studio.models import ResourcePhase
from film_studio.resources import ResourceExhaustedError, ResourceOrchestrator


class _FakeResponse:
    def __init__(self, ok: bool = True, data: dict | None = None) -> None:
        self.ok = ok
        self._data = data or {}

    def json(self) -> dict:
        return self._data


class _FakeProc:
    def __init__(self, name: str, on_terminate=None) -> None:
        self.name = name
        self._rc = None
        self.returncode = None
        self._on_terminate = on_terminate

    def poll(self):
        return self._rc

    def terminate(self) -> None:
        self._rc = 0
        self.returncode = 0
        if self._on_terminate:
            self._on_terminate()

    def kill(self) -> None:
        self.terminate()

    def wait(self, timeout=None) -> int:
        return 0


class _FakeEnv:
    """Simulates VLM, ComfyUI, RAM, and GPU VRAM state transitions."""

    def __init__(self) -> None:
        self.vlm_alive = False
        self.comfy_alive = False
        self.ram_gib = 18.0
        self.vram_free_mib = 15000
        self.vram_total_mib = 16303
        self.spawned_cmds: list[list[str]] = []
        self.free_calls = 0
        self.taskkill_calls = 0

    def popen(self, cmd: list[str], **kwargs) -> _FakeProc:
        self.spawned_cmds.append(cmd)
        joined = " ".join(cmd)
        if "llama-server" in joined:
            self.vlm_alive = True
            self.vram_free_mib = 5500

            def _stop():
                self.vlm_alive = False
                self.vram_free_mib = 15000

            return _FakeProc("vlm", on_terminate=_stop)

        self.comfy_alive = True
        self.vram_free_mib = 13500

        def _stop_comfy():
            self.comfy_alive = False
            self.vram_free_mib = 15000

        return _FakeProc("comfy", on_terminate=_stop_comfy)

    def run(self, cmd: list[str], **kwargs):
        if cmd and cmd[0] == "taskkill":
            self.taskkill_calls += 1
            self.vlm_alive = False
            self.vram_free_mib = 15000

    def get(self, url: str, timeout: float = 1.0):
        if url.endswith("/health"):
            return _FakeResponse(ok=self.vlm_alive, data={"status": "ok"} if self.vlm_alive else {})
        if url.endswith("/system_stats"):
            return _FakeResponse(ok=self.comfy_alive, data={"system": {}})
        return _FakeResponse(ok=False)

    def post(self, url: str, json=None, timeout: float = 1.0):
        if url.endswith("/free") and self.comfy_alive:
            self.free_calls += 1
            self.vram_free_mib = 14800
            return _FakeResponse(ok=True)
        return _FakeResponse(ok=False)

    def ram_probe(self) -> float:
        return self.ram_gib

    def gpu_probe(self) -> tuple[int, int, int]:
        return (self.vram_total_mib, self.vram_free_mib, self.vram_total_mib - self.vram_free_mib)


class TestResourceOrchestrator(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)

        # Create minimal fake local-vlm + ComfyUI paths
        vlm_dir = root / "local-vlm"
        (vlm_dir / "bin").mkdir(parents=True)
        (vlm_dir / "models").mkdir(parents=True)
        (vlm_dir / "web").mkdir(parents=True)
        (vlm_dir / "ffmpeg" / "bin").mkdir(parents=True)
        (vlm_dir / "bin" / "llama-server.exe").write_text("stub", encoding="utf-8")
        (vlm_dir / "models" / "main.gguf").write_text("stub", encoding="utf-8")
        (vlm_dir / "models" / "mmproj-bf16.gguf").write_text("stub", encoding="utf-8")
        (vlm_dir / "ffmpeg" / "bin" / "ffmpeg.exe").write_text("stub", encoding="utf-8")
        (vlm_dir / "ffmpeg" / "bin" / "ffprobe.exe").write_text("stub", encoding="utf-8")
        (vlm_dir / "config.json").write_text(
            json.dumps(
                {
                    "server": {
                        "host": "127.0.0.1",
                        "port": 11435,
                        "ctx_size": 32768,
                        "model_file": "main.gguf",
                        "mmproj_file": "mmproj-bf16.gguf",
                    }
                }
            ),
            encoding="utf-8",
        )
        # Write self-contained compatible minimal stub for start_vlm.py
        (vlm_dir / "start_vlm.py").write_text(
            """from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def server_command(cfg, require_vision=True):
    srv = cfg.get("server", {})
    cmd = [
        str(BASE_DIR / "bin" / "llama-server.exe"),
        "-m",
        str(BASE_DIR / "models" / srv.get("model_file", "main.gguf")),
        "--host",
        str(srv.get("host", "127.0.0.1")),
        "--port",
        str(srv.get("port", 11435)),
        "-c",
        str(srv.get("ctx_size", 32768)),
    ]
    mmproj = srv.get("mmproj_file", "")
    if require_vision or mmproj:
        cmd.extend(["--mmproj", str(BASE_DIR / "models" / (mmproj or "mmproj-bf16.gguf"))])
    ffmpeg_dir = BASE_DIR / "ffmpeg" / "bin"
    if ffmpeg_dir.is_dir():
        cmd.extend(["--video-ffmpeg-dir", str(ffmpeg_dir)])
    return cmd, None, None, None
""",
            encoding="utf-8",
        )

        comfy_root = root / "comfy"
        (comfy_root / "python_embeded").mkdir(parents=True)
        (comfy_root / "ComfyUI").mkdir(parents=True)
        (comfy_root / "python_embeded" / "python.exe").write_text("stub", encoding="utf-8")
        (comfy_root / "ComfyUI" / "main.py").write_text("stub", encoding="utf-8")

        self.cfg = StudioConfig(
            root_dir=root / "studio",
            paths=PathsConfig(
                local_vlm_dir=vlm_dir,
                comfy_portable_root=comfy_root,
                ffmpeg_bin=vlm_dir / "ffmpeg" / "bin" / "ffmpeg.exe",
                ffprobe_bin=vlm_dir / "ffmpeg" / "bin" / "ffprobe.exe",
            ),
            vlm=VLMConfig(startup_timeout_sec=5),
            comfyui=ComfyConfig(startup_timeout_sec=5),
            resources=ResourceThresholds(),
        )
        self.env = _FakeEnv()
        self.bus = EventBus()
        self.orch = ResourceOrchestrator(
            self.cfg,
            event_bus=self.bus,
            auto_cleanup=False,
            http_session=self.env,
            popen_fn=self.env.popen,
            run_fn=self.env.run,
            ram_probe_fn=self.env.ram_probe,
            gpu_probe_fn=self.env.gpu_probe,
            sleep_fn=lambda _s: None,
        )

    def tearDown(self) -> None:
        self.orch.shutdown_all()
        self._tmp.cleanup()

    def test_vlm_vision_to_comfy_image_to_vlm_text_mutual_exclusion(self) -> None:
        snap1 = self.orch.ensure_vlm_phase("vision")
        self.assertEqual(snap1.active_phase, ResourcePhase.VLM_VISION.value)
        self.assertTrue(snap1.vlm_online)
        self.assertFalse(snap1.comfy_online)
        self.assertIn("--mmproj", self.env.spawned_cmds[-1])

        # Reusing same VLM profile does not spawn a second process
        spawn_count = len(self.env.spawned_cmds)
        self.orch.ensure_vlm_phase("vision")
        self.assertEqual(len(self.env.spawned_cmds), spawn_count)

        # Switching to ComfyUI image strictly terminates VLM first
        snap2 = self.orch.ensure_comfy_phase("image")
        self.assertEqual(snap2.active_phase, ResourcePhase.COMFY_IMAGE.value)
        self.assertFalse(self.env.vlm_alive)
        self.assertTrue(self.env.comfy_alive)

        # Switching back to VLM text frees & stops managed ComfyUI and strips --mmproj
        snap3 = self.orch.ensure_vlm_phase("text")
        self.assertEqual(snap3.active_phase, ResourcePhase.VLM_TEXT.value)
        self.assertFalse(self.env.comfy_alive)
        self.assertGreaterEqual(self.env.free_calls, 1)
        self.assertNotIn("--mmproj", self.env.spawned_cmds[-1])
        self.assertNotIn("--video-ffmpeg-dir", self.env.spawned_cmds[-1])

        # Switching VLM text -> vision restarts VLM with --mmproj
        snap4 = self.orch.ensure_vlm_phase("vision")
        self.assertEqual(snap4.vlm_profile, "vision")
        self.assertIn("--mmproj", self.env.spawned_cmds[-1])

        # Warm VLM vision -> text reuses running vision process without restarting
        cmds_before = len(self.env.spawned_cmds)
        snap5 = self.orch.ensure_vlm_phase("text")
        self.assertEqual(snap5.active_phase, ResourcePhase.VLM_TEXT.value)
        self.assertEqual(len(self.env.spawned_cmds), cmds_before)

        # Opting out of allow_higher_profile forces lean text restart without --mmproj
        snap6 = self.orch.ensure_vlm_phase("text", allow_higher_profile=False)
        self.assertEqual(snap6.vlm_profile, "text")
        self.assertEqual(len(self.env.spawned_cmds), cmds_before + 1)
        self.assertNotIn("--mmproj", self.env.spawned_cmds[-1])

    def test_external_vlm_killed_when_entering_comfy(self) -> None:
        self.env.vlm_alive = True
        snap = self.orch.ensure_comfy_phase("video")
        self.assertEqual(self.env.taskkill_calls, 1)
        self.assertFalse(self.env.vlm_alive)
        self.assertTrue(snap.comfy_online)

    def test_ram_low_triggers_comfy_restart_or_raises(self) -> None:
        self.orch.ensure_comfy_phase("image")
        # Simulate RAM leak while ComfyUI is running; restart recovers RAM
        self.env.ram_gib = 2.8
        orig_stop = self.orch.stop_comfy

        def stop_and_recover():
            orig_stop()
            self.env.ram_gib = 12.0

        self.orch.stop_comfy = stop_and_recover  # type: ignore[method-assign]
        snap = self.orch.ensure_comfy_phase("video")
        self.assertEqual(snap.active_phase, ResourcePhase.COMFY_VIDEO.value)
        self.assertGreaterEqual(self.env.free_calls, 1)

        # Unrecoverable low RAM must abort safely
        self.env.ram_gib = 2.0
        self.orch.stop_comfy = orig_stop  # type: ignore[method-assign]
        with self.assertRaises(ResourceExhaustedError):
            self.orch.guard_resources(min_ram_gib=5.0)

    def test_cpu_phase_stops_all_and_emits_events(self) -> None:
        self.orch.ensure_comfy_phase("video")
        snap = self.orch.ensure_cpu_phase()
        self.assertEqual(snap.active_phase, ResourcePhase.CPU_ONLY.value)
        self.assertFalse(self.env.vlm_alive)
        self.assertFalse(self.env.comfy_alive)
        events = self.bus.recent_events()
        self.assertTrue(any(e.event_type == "resource.phase_changed" for e in events))

    def test_remote_vlm_leaves_comfy_warm_and_skips_local_process(self) -> None:
        self.cfg.vlm.mode = "remote"
        self.cfg.vlm.active_preset = "remote_openai"
        self.cfg.vlm.presets = {
            "remote_openai": {
                "mode": "remote",
                "base_url": "https://api.example.invalid/v1",
                "api_key": "sk-test",
                "model": "gpt-4o",
            }
        }
        self.orch.ensure_comfy_phase("image")
        self.assertTrue(self.env.comfy_alive)

        cmds_before = len(self.env.spawned_cmds)
        snap = self.orch.ensure_vlm_phase("vision")
        self.assertTrue(snap.vlm_online)
        self.assertTrue(self.env.comfy_alive)
        self.assertEqual(len(self.env.spawned_cmds), cmds_before)
        self.assertEqual(self.env.taskkill_calls, 0)
