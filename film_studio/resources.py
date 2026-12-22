"""Phase-aware GPU VRAM and system RAM resource orchestrator for 16GB VRAM / 32GB RAM."""
from __future__ import annotations

import atexit
import ctypes
import importlib.util
import json
import logging
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Callable, IO, Literal
import urllib.parse

import requests

from .config import StudioConfig
from .events import EventBus
from .models import ResourcePhase, ResourceSnapshot, utc_now_iso

logger = logging.getLogger(__name__)


class ResourceError(RuntimeError):
    """Base error for hardware resource orchestration."""


class ResourceExhaustedError(ResourceError):
    """Raised when RAM or VRAM remains critically below safe thresholds."""


class ServiceStartupError(ResourceError):
    """Raised when local VLM or ComfyUI fails to start or become healthy."""


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint32),
        ("load", ctypes.c_uint32),
        ("total_physical", ctypes.c_uint64),
        ("available_physical", ctypes.c_uint64),
        ("total_page_file", ctypes.c_uint64),
        ("available_page_file", ctypes.c_uint64),
        ("total_virtual", ctypes.c_uint64),
        ("available_virtual", ctypes.c_uint64),
        ("available_extended_virtual", ctypes.c_uint64),
    ]


def default_available_ram_gib() -> float:
    """Return min(available physical RAM, available page file) in GiB on Windows."""
    st = _MemoryStatusEx()
    st.length = ctypes.sizeof(st)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        raise ctypes.WinError()
    return min(st.available_physical, st.available_page_file) / (1024**3)


def default_gpu_memory_mib() -> tuple[int, int, int]:
    """Return (total_mib, free_mib, used_mib) via nvidia-smi, or (-1, -1, -1) on failure."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.free,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        first_line = out.splitlines()[0].strip()
        parts = [int(p.strip()) for p in first_line.split(",")]
        if len(parts) >= 3:
            return parts[0], parts[1], parts[2]
    except Exception:
        pass
    return (-1, -1, -1)


def _strip_cli_flags(cmd: list[str], flags_with_value: set[str]) -> list[str]:
    """Remove specified `--flag value` pairs from a CLI argument list."""
    cleaned: list[str] = []
    skip_next = False
    for tok in cmd:
        if skip_next:
            skip_next = False
            continue
        if tok in flags_with_value:
            skip_next = True
            continue
        cleaned.append(tok)
    return cleaned


class ResourceOrchestrator:
    """Strict mutual-exclusion coordinator between VLM, ComfyUI Image, ComfyUI Video, and CPU."""

    def __init__(
        self,
        config: StudioConfig,
        event_bus: EventBus | None = None,
        *,
        auto_cleanup: bool = True,
        http_session: Any | None = None,
        popen_fn: Callable[..., Any] = subprocess.Popen,
        run_fn: Callable[..., Any] = subprocess.run,
        ram_probe_fn: Callable[[], float] | None = None,
        gpu_probe_fn: Callable[[], tuple[int, int, int]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.event_bus = event_bus
        self._popen = popen_fn
        self._run = run_fn
        self._ram_probe = ram_probe_fn or default_available_ram_gib
        self._gpu_probe = gpu_probe_fn or default_gpu_memory_mib
        self._sleep = sleep_fn

        if http_session is not None:
            self._http = http_session
        else:
            sess = requests.Session()
            sess.trust_env = False
            self._http = sess

        self._lock = threading.RLock()
        self._active_phase: ResourcePhase = ResourcePhase.IDLE

        self._vlm_proc: Any | None = None
        self._vlm_log_handle: IO[str] | None = None
        self._vlm_profile: Literal["vision", "text"] | None = None
        self._vlm_ctx_size: int | None = None

        self._comfy_proc: Any | None = None
        self._comfy_log_handle: IO[str] | None = None
        self._comfy_workload: Literal["image", "video"] | None = None

        self._start_vlm_mod: Any | None = None

        if auto_cleanup:
            atexit.register(self.shutdown_all)

    # --- Probes & health checks ---

    def available_ram_gib(self) -> float:
        return round(float(self._ram_probe()), 2)

    def gpu_memory_mib(self) -> tuple[int, int, int]:
        return self._gpu_probe()

    def vlm_health(self) -> bool:
        if self.config.resolved_vlm().mode == "remote":
            return True
        try:
            r = self._http.get(f"{self.config.vlm_root_url}/health", timeout=0.8)
            return bool(getattr(r, "ok", False) and r.json().get("status") == "ok")
        except Exception:
            return False

    def comfy_alive(self) -> bool:
        try:
            r = self._http.get(f"{self.config.comfy_url}/system_stats", timeout=0.8)
            return bool(getattr(r, "ok", False))
        except Exception:
            return False

    def _is_proc_running(self, proc: Any | None) -> bool:
        return proc is not None and proc.poll() is None

    def snapshot(self) -> ResourceSnapshot:
        with self._lock:
            gpu_total, gpu_free, gpu_used = self.gpu_memory_mib()
            return ResourceSnapshot(
                active_phase=self._active_phase,
                ram_available_gib=self.available_ram_gib(),
                gpu_total_mib=gpu_total,
                gpu_free_mib=gpu_free,
                gpu_used_mib=gpu_used,
                vlm_online=self.vlm_health(),
                vlm_profile=self._vlm_profile,
                comfy_online=self.comfy_alive(),
                comfy_managed=self._is_proc_running(self._comfy_proc),
                vlm_managed=self._is_proc_running(self._vlm_proc),
                timestamp=utc_now_iso(),
            )

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.event_bus is not None:
            self.event_bus.publish(event_type, payload)

    # --- Process & VRAM teardown ---

    @staticmethod
    def _close_handle(handle: IO[str] | None) -> None:
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass

    @staticmethod
    def _terminate_proc(proc: Any | None, timeout: float = 10.0) -> None:
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=timeout)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass

    def free_comfy_vram(self) -> bool:
        """Ask ComfyUI to unload models and release GPU/CPU cache via /free."""
        if not self.comfy_alive():
            return False
        try:
            r = self._http.post(
                f"{self.config.comfy_url}/free",
                json={"unload_models": True, "free_memory": True},
                timeout=10,
            )
            self._sleep(1.5)
            return bool(getattr(r, "ok", False))
        except Exception:
            return False

    def stop_vlm(self) -> None:
        """Stop managed or external llama-server to guarantee 0 VRAM residual."""
        with self._lock:
            was_managed = self._is_proc_running(self._vlm_proc)
            if self._vlm_proc is not None:
                self._terminate_proc(self._vlm_proc, timeout=10.0)
                self._vlm_proc = None
            self._close_handle(self._vlm_log_handle)
            self._vlm_log_handle = None
            self._vlm_profile = None
            self._vlm_ctx_size = None

            if (
                self.config.resolved_vlm().mode != "remote"
                and not was_managed
                and self.config.resources.allow_kill_external_vlm
                and self.vlm_health()
            ):
                try:
                    self._run(
                        ["taskkill", "/IM", "llama-server.exe", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                    )
                    self._sleep(1.0)
                except Exception:
                    logger.warning("Failed killing external llama-server.exe", exc_info=True)

            if self._active_phase in (ResourcePhase.VLM_VISION, ResourcePhase.VLM_TEXT):
                self._active_phase = ResourcePhase.IDLE

    def stop_comfy(self) -> None:
        """Free VRAM and terminate managed ComfyUI process (closing log handles)."""
        with self._lock:
            if self.comfy_alive():
                self.free_comfy_vram()
            if self._comfy_proc is not None:
                self._terminate_proc(self._comfy_proc, timeout=15.0)
                self._comfy_proc = None
            self._close_handle(self._comfy_log_handle)
            self._comfy_log_handle = None
            self._comfy_workload = None
            if self._active_phase in (ResourcePhase.COMFY_IMAGE, ResourcePhase.COMFY_VIDEO):
                self._active_phase = ResourcePhase.IDLE

    def shutdown_all(self) -> None:
        """Cleanly shut down all managed processes on exit."""
        with self._lock:
            if self.config.resolved_vlm().mode != "remote":
                self.stop_vlm()
            self.stop_comfy()
            self._active_phase = ResourcePhase.IDLE

    # --- Guardrails ---

    def guard_resources(
        self,
        *,
        min_ram_gib: float | None = None,
        min_vram_mib: int | None = None,
        allow_free: bool = True,
        allow_restart_comfy: bool = True,
    ) -> ResourceSnapshot:
        """Verify RAM and VRAM thresholds; attempt ComfyUI /free or restart if low."""
        with self._lock:
            ram = self.available_ram_gib()
            _, vram_free, _ = self.gpu_memory_mib()
            ram_low = min_ram_gib is not None and ram < min_ram_gib
            vram_low = min_vram_mib is not None and vram_free >= 0 and vram_free < min_vram_mib

            if not ram_low and not vram_low:
                return self.snapshot()

            self._emit(
                "resource.warning",
                {
                    "reason": "threshold_low",
                    "ram_available_gib": ram,
                    "min_ram_gib": min_ram_gib,
                    "gpu_free_mib": vram_free,
                    "min_vram_mib": min_vram_mib,
                },
            )

            if allow_free and self.comfy_alive():
                self.free_comfy_vram()
                self._sleep(1.5)
                ram = self.available_ram_gib()
                _, vram_free, _ = self.gpu_memory_mib()
                ram_low = min_ram_gib is not None and ram < min_ram_gib
                vram_low = min_vram_mib is not None and vram_free >= 0 and vram_free < min_vram_mib

            if (ram_low or vram_low) and allow_restart_comfy and self._is_proc_running(self._comfy_proc):
                workload = self._comfy_workload or "image"
                self.stop_comfy()
                self._sleep(1.0)
                ram_after_stop = self.available_ram_gib()
                if min_ram_gib is not None and ram_after_stop < min_ram_gib - 0.5:
                    raise ResourceExhaustedError(
                        f"系统可用内存不足 ({ram_after_stop:.2f} GiB < {min_ram_gib:.2f} GiB)，已安全中止以避免卡死！"
                    )
                self._start_comfy_process(workload=workload)
                ram = self.available_ram_gib()
                _, vram_free, _ = self.gpu_memory_mib()
                ram_low = min_ram_gib is not None and ram < min_ram_gib
                vram_low = min_vram_mib is not None and vram_free >= 0 and vram_free < min_vram_mib

            if ram_low and min_ram_gib is not None and ram < min_ram_gib - 0.5:
                raise ResourceExhaustedError(
                    f"系统可用内存不足 ({ram:.2f} GiB < {min_ram_gib:.2f} GiB)，已安全中止以避免卡死！"
                )
            if vram_low and min_vram_mib is not None:
                raise ResourceExhaustedError(
                    f"显卡可用显存不足 ({vram_free} MiB < {min_vram_mib} MiB)，请关闭占用显存的程序后重试！"
                )
            return self.snapshot()

    # --- VLM startup ---

    def _load_start_vlm(self) -> Any:
        if self._start_vlm_mod is not None:
            return self._start_vlm_mod
        sv_path = self.config.paths.local_vlm_dir / "start_vlm.py"
        if not sv_path.is_file():
            raise ServiceStartupError(f"未找到 start_vlm.py: {sv_path}")
        spec = importlib.util.spec_from_file_location("local_vlm_start_vlm", sv_path)
        if spec is None or spec.loader is None:
            raise ServiceStartupError(f"无法加载 start_vlm.py: {sv_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self._start_vlm_mod = mod
        return mod

    def _build_vlm_command(
        self,
        *,
        profile: Literal["vision", "text"],
        ctx_size: int,
        reasoning_budget: int,
    ) -> list[str]:
        cfg_path = self.config.local_vlm_config_path
        if not cfg_path.is_file():
            raise ServiceStartupError(f"未找到 local-vlm 配置: {cfg_path}")
        vlm_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        srv = vlm_cfg.setdefault("server", {})
        parsed = urllib.parse.urlparse(self.config.vlm_root_url)
        if parsed.hostname:
            srv["host"] = parsed.hostname
        if parsed.port:
            srv["port"] = parsed.port
        srv["ctx_size"] = int(ctx_size)
        srv["reasoning_budget"] = int(reasoning_budget)

        start_vlm_mod = self._load_start_vlm()
        if profile == "text":
            srv["mmproj_file"] = ""
            cmd, _, _, _ = start_vlm_mod.server_command(vlm_cfg, require_vision=False)
            cmd = _strip_cli_flags(cmd, {"--mmproj", "--video-ffmpeg-dir"})
            return cmd

        cmd, _, _, _ = start_vlm_mod.server_command(vlm_cfg, require_vision=True)
        return cmd

    def ensure_vlm_phase(
        self,
        profile: Literal["vision", "text"] = "vision",
        *,
        ctx_size: int | None = None,
        reasoning_budget: int | None = None,
        allow_higher_profile: bool = True,
    ) -> ResourceSnapshot:
        """Ensure VLM is running with the requested profile while ComfyUI VRAM is released."""
        with self._lock:
            resolved_vlm = self.config.resolved_vlm()
            target_phase = (
                ResourcePhase.VLM_VISION if profile == "vision" else ResourcePhase.VLM_TEXT
            )
            if resolved_vlm.mode == "remote":
                self._active_phase = target_phase
                self._emit(
                    "resource.phase_changed",
                    {
                        "phase": target_phase.value,
                        "vlm_profile": profile,
                        "remote": True,
                        "reused": True,
                    },
                )
                return self.snapshot()

            target_ctx = ctx_size or (
                self.config.vlm.vision_ctx_size
                if profile == "vision"
                else self.config.vlm.text_ctx_size
            )
            target_rb = (
                resolved_vlm.reasoning_budget
                if reasoning_budget is None
                else reasoning_budget
            )
            min_vram = (
                self.config.resources.min_vram_mib_vlm_vision
                if profile == "vision"
                else self.config.resources.min_vram_mib_vlm_text
            )

            # Release ComfyUI VRAM (and stop managed ComfyUI if VRAM still below threshold).
            if self.comfy_alive():
                self.free_comfy_vram()
                _, vram_free, _ = self.gpu_memory_mib()
                if (vram_free >= 0 and vram_free < min_vram) or self._is_proc_running(self._comfy_proc):
                    if self._is_proc_running(self._comfy_proc):
                        self.stop_comfy()
                        self._sleep(1.0)
                    elif self.config.resources.allow_kill_external_comfy:
                        self._kill_external_comfy()

            # Check if VLM is already online with matching (or higher vision) profile.
            if self.vlm_health():
                if self._vlm_proc is None:
                    # External user-managed VLM is already alive; reuse unless mismatch recorded.
                    if self._vlm_profile is None or self._vlm_profile == profile:
                        self._active_phase = target_phase
                        self._emit(
                            "resource.phase_changed",
                            {"phase": target_phase.value, "vlm_profile": profile, "reused": True},
                        )
                        return self.snapshot()
                elif (self._vlm_profile == profile and self._vlm_ctx_size == target_ctx) or (
                    allow_higher_profile
                    and profile == "text"
                    and self._vlm_profile == "vision"
                ):
                    self._active_phase = target_phase
                    self._emit(
                        "resource.phase_changed",
                        {
                            "phase": target_phase.value,
                            "vlm_profile": self._vlm_profile,
                            "reused": True,
                        },
                    )
                    return self.snapshot()
                # Otherwise stop mismatched VLM before restarting.
                self.stop_vlm()

            # Validate GPU VRAM before launching VLM.
            _, vram_free, _ = self.gpu_memory_mib()
            if vram_free >= 0 and vram_free < min_vram:
                raise ResourceExhaustedError(
                    f"启动 VLM ({profile}) 显存不足: 可用 {vram_free} MiB < 需要 {min_vram} MiB"
                )

            cmd = self._build_vlm_command(
                profile=profile,
                ctx_size=target_ctx,
                reasoning_budget=target_rb,
            )
            self.config.logs_dir.mkdir(parents=True, exist_ok=True)
            log_path = self.config.logs_dir / "vlm.log"
            self._close_handle(self._vlm_log_handle)
            self._vlm_log_handle = log_path.open("w", encoding="utf-8", errors="replace")

            self._vlm_proc = self._popen(
                cmd,
                cwd=str(self.config.llama_server_bin.parent),
                stdout=self._vlm_log_handle,
                stderr=subprocess.STDOUT,
            )
            self._vlm_profile = profile
            self._vlm_ctx_size = target_ctx

            deadline = time.monotonic() + self.config.vlm.startup_timeout_sec
            while time.monotonic() < deadline:
                if self._vlm_proc.poll() is not None:
                    rc = self._vlm_proc.returncode
                    self._close_handle(self._vlm_log_handle)
                    self._vlm_log_handle = None
                    self._vlm_proc = None
                    self._vlm_profile = None
                    self._vlm_ctx_size = None
                    raise ServiceStartupError(
                        f"本地 VLM 启动退出 (code={rc})，详见 {log_path}"
                    )
                if self.vlm_health():
                    self._active_phase = target_phase
                    self._emit(
                        "resource.phase_changed",
                        {"phase": target_phase.value, "vlm_profile": profile, "reused": False},
                    )
                    return self.snapshot()
                self._sleep(0.5)

            self.stop_vlm()
            raise ServiceStartupError(
                f"等待本地 VLM ({profile}) 就绪超时 ({self.config.vlm.startup_timeout_sec}s)"
            )

    def _kill_external_comfy(self) -> None:
        # Only called if explicitly opted in by config.
        try:
            self._run(
                ["taskkill", "/IM", "python.exe", "/FI", "WINDOWTITLE eq ComfyUI*", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            self._sleep(1.5)
        except Exception:
            pass

    # --- ComfyUI startup ---

    def _start_comfy_process(self, *, workload: Literal["image", "video"]) -> None:
        comfy_py = self.config.comfy_python
        comfy_main = self.config.comfy_main
        if not comfy_py.is_file() or not comfy_main.is_file():
            raise ServiceStartupError(f"未找到 ComfyUI 入口: {comfy_main}")

        parsed = urllib.parse.urlparse(self.config.comfy_url)
        port = str(parsed.port or 8188)

        self.config.logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.config.logs_dir / "comfy.log"
        self._close_handle(self._comfy_log_handle)
        self._comfy_log_handle = log_path.open("w", encoding="utf-8", errors="replace")

        cmd = [
            str(comfy_py),
            "-X",
            "utf8",
            "-s",
            str(comfy_main),
            "--windows-standalone-build",
            "--disable-pinned-memory",
            "--disable-auto-launch",
            "--port",
            port,
        ]
        self._comfy_proc = self._popen(
            cmd,
            cwd=str(self.config.paths.comfy_portable_root),
            stdout=self._comfy_log_handle,
            stderr=subprocess.STDOUT,
        )
        self._comfy_workload = workload

        deadline = time.monotonic() + self.config.comfyui.startup_timeout_sec
        while time.monotonic() < deadline:
            if self._comfy_proc.poll() is not None:
                rc = self._comfy_proc.returncode
                self._close_handle(self._comfy_log_handle)
                self._comfy_log_handle = None
                self._comfy_proc = None
                self._comfy_workload = None
                raise ServiceStartupError(f"ComfyUI 启动失败 (code={rc})，详见 {log_path}")
            if self.comfy_alive():
                return
            self._sleep(1.0)

        self.stop_comfy()
        raise ServiceStartupError(
            f"等待 ComfyUI 启动超时 ({self.config.comfyui.startup_timeout_sec}s)"
        )

    def ensure_comfy_phase(
        self,
        workload: Literal["image", "video"] = "image",
        *,
        min_ram_gib: float | None = None,
        force_free_on_switch: bool = True,
    ) -> ResourceSnapshot:
        """Stop VLM and ensure ComfyUI is ready for image or video generation."""
        with self._lock:
            if self.config.resolved_vlm().mode != "remote":
                self.stop_vlm()

            target_ram = (
                min_ram_gib
                if min_ram_gib is not None
                else (
                    self.config.resources.min_ram_gib_comfy_video
                    if workload == "video"
                    else self.config.resources.min_ram_gib_comfy_image
                )
            )
            target_phase = (
                ResourcePhase.COMFY_VIDEO if workload == "video" else ResourcePhase.COMFY_IMAGE
            )

            if self.comfy_alive():
                if force_free_on_switch and self._comfy_workload != workload:
                    self.free_comfy_vram()
                self.guard_resources(
                    min_ram_gib=target_ram,
                    min_vram_mib=self.config.resources.min_vram_mib_comfy,
                    allow_free=True,
                    allow_restart_comfy=True,
                )
                self._comfy_workload = workload
            else:
                self.guard_resources(
                    min_ram_gib=target_ram,
                    min_vram_mib=self.config.resources.min_vram_mib_comfy,
                    allow_free=False,
                    allow_restart_comfy=False,
                )
                self._start_comfy_process(workload=workload)

            self._active_phase = target_phase
            self._emit(
                "resource.phase_changed",
                {"phase": target_phase.value, "workload": workload},
            )
            return self.snapshot()

    def ensure_cpu_phase(self) -> ResourceSnapshot:
        """Unload/stop both VLM and managed ComfyUI to free RAM/VRAM for FFmpeg assembly."""
        with self._lock:
            if self.config.resolved_vlm().mode != "remote":
                self.stop_vlm()
            self.stop_comfy()
            self._active_phase = ResourcePhase.CPU_ONLY
            self._emit("resource.phase_changed", {"phase": ResourcePhase.CPU_ONLY.value})
            return self.snapshot()
