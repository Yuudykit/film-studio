"""Pure ComfyUI HTTP transport for uploading inputs, submitting graphs, and fetching outputs."""
from __future__ import annotations

import logging
import math
import mimetypes
from pathlib import Path
import shutil
import time
from typing import Any, Callable

import requests

from .config import StudioConfig

logger = logging.getLogger(__name__)


class ComfyClientError(RuntimeError):
    """Raised when ComfyUI submission, polling, or output retrieval fails."""


def resolve_image_dimensions(aspect_ratio: str, megapixels: float = 1.0) -> tuple[int, int]:
    """Return (width, height) multiples of 32 matching the requested aspect ratio."""
    ratio_map = {
        "16:9": (1344, 768),
        "9:16": (768, 1344),
        "1:1": (1024, 1024),
        "4:3": (1152, 864),
        "3:4": (864, 1152),
    }
    base_w, base_h = ratio_map.get((aspect_ratio or "16:9").strip(), (1024, 1024))
    if abs(megapixels - 1.0) < 1e-3:
        return base_w, base_h
    scale = math.sqrt(max(0.25, float(megapixels)))
    w = max(256, int(round((base_w * scale) / 32.0) * 32))
    h = max(256, int(round((base_h * scale) / 32.0) * 32))
    return w, h


class ComfyClient:
    """Thin HTTP client for uploading inputs, running ComfyUI API graphs, and fetching outputs."""

    def __init__(
        self,
        config: StudioConfig,
        *,
        http_session: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._sleep = sleep_fn
        if http_session is not None:
            self._http = http_session
        else:
            sess = requests.Session()
            sess.trust_env = False
            self._http = sess

    def upload_file(self, file_path: Path, default_mime: str = "application/octet-stream") -> str:
        """Upload an image or audio file to ComfyUI input/ and return its server filename."""
        p = Path(file_path)
        if not p.is_file():
            raise FileNotFoundError(f"ComfyUI upload file not found: {p}")
        mime = mimetypes.guess_type(str(p))[0] or default_mime
        with p.open("rb") as fh:
            files = {"image": (p.name, fh, mime)}
            data = {"overwrite": "true"}
            r = self._http.post(
                f"{self.config.comfy_url}/upload/image",
                files=files,
                data=data,
                timeout=30,
            )
        if not getattr(r, "ok", False):
            raise ComfyClientError(
                f"ComfyUI /upload/image failed ({getattr(r, 'status_code', '?')}): {getattr(r, 'text', '')}"
            )
        return str(r.json()["name"])

    def upload_image(self, image_path: Path) -> str:
        """Upload a local image to ComfyUI input/."""
        return self.upload_file(image_path, default_mime="image/png")

    def upload_audio(self, audio_path: Path) -> str:
        """Upload a local audio file to ComfyUI input/ for LoadAudio."""
        return self.upload_file(audio_path, default_mime="audio/wav")

    def submit_prompt(self, graph: dict[str, Any], client_id: str = "film_studio") -> str:
        """Queue a workflow graph on ComfyUI /prompt and return prompt_id."""
        r = self._http.post(
            f"{self.config.comfy_url}/prompt",
            json={"prompt": graph, "client_id": client_id},
            timeout=30,
        )
        if not getattr(r, "ok", False):
            raise ComfyClientError(
                f"ComfyUI /prompt failed ({getattr(r, 'status_code', '?')}): {getattr(r, 'text', '')}"
            )
        return str(r.json()["prompt_id"])

    def wait_for_prompt(
        self,
        prompt_id: str,
        *,
        poll_interval: float = 1.5,
        timeout_sec: float = 300.0,
        progress_cb: Callable[[float], None] | None = None,
    ) -> dict[str, Any]:
        """Poll /history/{prompt_id} until completion or error, returning outputs dict."""
        t0 = time.monotonic()
        deadline = t0 + timeout_sec
        while time.monotonic() < deadline:
            r = self._http.get(f"{self.config.comfy_url}/history/{prompt_id}", timeout=15)
            if getattr(r, "ok", False):
                hist = r.json()
                if prompt_id in hist:
                    entry = hist[prompt_id]
                    status_info = entry.get("status", {})
                    if status_info.get("status_str") == "error":
                        raise ComfyClientError(f"ComfyUI execution error: {status_info}")
                    return entry.get("outputs") or {}
            if progress_cb:
                progress_cb(time.monotonic() - t0)
            self._sleep(poll_interval)
        raise ComfyClientError(f"Timed out waiting for ComfyUI prompt {prompt_id} ({timeout_sec}s)")

    def fetch_output_file(self, item: dict[str, Any], dest_path: Path) -> Path:
        """Copy an output image/video from ComfyUI output dir (or /view fallback) to dest_path."""
        filename = str(item["filename"])
        subfolder = str(item.get("subfolder") or "")
        file_type = str(item.get("type") or "output")
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        local_src = self.config.comfy_output_dir / subfolder / filename
        if local_src.is_file():
            shutil.copy2(local_src, dest_path)
            return dest_path

        r = self._http.get(
            f"{self.config.comfy_url}/view",
            params={"filename": filename, "subfolder": subfolder, "type": file_type},
            timeout=60,
        )
        if not getattr(r, "ok", False):
            raise ComfyClientError(f"ComfyUI output file missing locally and via /view: {filename}")
        dest_path.write_bytes(r.content)
        return dest_path
