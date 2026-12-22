"""Multimodal client for local llama-server VLM with strict JSON Schema output."""
from __future__ import annotations

import base64
from io import BytesIO
import json
import logging
import mimetypes
from pathlib import Path
import re
import time
from typing import Any

from PIL import Image
import requests

from .config import ResolvedVLM, StudioConfig

logger = logging.getLogger(__name__)


class VLMClientError(RuntimeError):
    """Raised when VLM/LLM chat completion fails or returns invalid JSON."""


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON from raw VLM output, stripping think blocks and markdown fences."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_text or "", flags=re.IGNORECASE).strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[-1].strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise json.JSONDecodeError("Expected a JSON object from VLM response", cleaned, 0)


def encode_image_data_url(path: Path, max_edge: int = 1024) -> str:
    """Load an image, downscale if larger than max_edge, and return a base64 data URL."""
    img_path = Path(path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Reference image not found: {img_path}")

    try:
        with Image.open(img_path) as img:
            w, h = img.size
            if max(w, h) > max_edge:
                scale = max_edge / float(max(w, h))
                new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
                img = img.resize(new_size, Image.Resampling.LANCZOS)

            buf = BytesIO()
            has_alpha = img.mode in ("RGBA", "LA") or (
                img.mode == "P" and "transparency" in img.info
            )
            if has_alpha:
                if img.mode != "RGBA":
                    img = img.convert("RGBA")
                img.save(buf, format="PNG", optimize=True)
                mime = "image/png"
            else:
                if img.mode != "RGB":
                    img = img.convert("RGB")
                img.save(buf, format="JPEG", quality=90)
                mime = "image/jpeg"
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:{mime};base64,{b64}"
    except Exception:
        mime, _ = mimetypes.guess_type(str(img_path))
        mime = mime or "image/png"
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{b64}"


class VLMClient:
    """Thin structured-output client for local llama-server or external OpenAI-compatible APIs."""

    def __init__(
        self,
        config: StudioConfig,
        *,
        http_session: Any | None = None,
    ) -> None:
        self.config = config
        self._injected_http = http_session
        if http_session is not None:
            self._http = http_session
            self._http_local = http_session
            self._http_remote = http_session
        else:
            local_sess = requests.Session()
            local_sess.trust_env = False
            remote_sess = requests.Session()
            remote_sess.trust_env = True
            self._http = local_sess
            self._http_local = local_sess
            self._http_remote = remote_sess

    def _select_session(self, resolved: ResolvedVLM) -> Any:
        if self._injected_http is not None:
            return self._injected_http
        return self._http_remote if resolved.use_system_proxy else self._http_local

    def _build_payload(
        self,
        *,
        resolved: ResolvedVLM,
        rf_mode: str,
        system_prompt: str,
        user_content: Any,
        schema_name: str,
        json_schema: dict[str, Any],
        temperature: float,
        max_tokens: int,
        history_messages: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        sys_msg = system_prompt
        if rf_mode in ("json_object", "prompt"):
            schema_txt = json.dumps(json_schema, ensure_ascii=False)
            sys_msg = (
                f"{system_prompt}\n\n"
                f"请严格仅输出一个符合以下 JSON Schema ({schema_name}) 的合法 JSON 对象（不要输出解释、前缀或 Markdown 代码块）：\n{schema_txt}"
            )

        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_msg}]
        for msg in history_messages or []:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").strip()
            content = str(msg.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_content})

        payload: dict[str, Any] = {
            "model": resolved.model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if resolved.mode == "local":
            payload["chat_template_kwargs"] = {"enable_thinking": bool(resolved.enable_thinking)}

        if rf_mode == "json_schema":
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": json_schema,
                },
            }
        elif rf_mode == "json_object":
            payload["response_format"] = {"type": "json_object"}
        return payload

    def chat_json(
        self,
        *,
        system_prompt: str,
        user_text: str,
        schema_name: str,
        json_schema: dict[str, Any],
        image_paths: list[Path] | None = None,
        history_messages: list[dict[str, Any]] | None = None,
        temperature: float = 0.4,
        max_tokens: int = 2400,
        timeout: float = 240.0,
        retries: int = 2,
    ) -> dict[str, Any]:
        """Send a structured JSON request to local or remote VLM/LLM and parse the response."""
        rv = self.config.resolved_vlm()
        base_url = rv.base_url.rstrip("/")
        url = f"{base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if rv.api_key:
            headers["Authorization"] = f"Bearer {rv.api_key}"

        imgs = [Path(p) for p in (image_paths or []) if Path(p).is_file()]
        effective_user_text = user_text
        if imgs and not rv.supports_vision:
            imgs = []
            effective_user_text = f"{user_text}\n\n[注：当前配置的模型未启用视觉输入，请依据文字需求进行规划。]"

        if imgs:
            user_content: Any = [
                {"type": "image_url", "image_url": {"url": encode_image_data_url(p)}}
                for p in imgs
            ]
            user_content.append({"type": "text", "text": effective_user_text})
        else:
            user_content = effective_user_text

        eff_temp = rv.temperature if rv.temperature is not None else temperature
        eff_max_tokens = max_tokens + (rv.reasoning_budget if (rv.enable_thinking and rv.reasoning_budget > 0) else 0)
        session = self._select_session(rv)
        rf_mode = rv.response_format_mode

        last_err: Exception | None = None
        for attempt in range(retries + 1):
            payload = self._build_payload(
                resolved=rv,
                rf_mode=rf_mode,
                system_prompt=system_prompt,
                user_content=user_content,
                schema_name=schema_name,
                json_schema=json_schema,
                temperature=eff_temp,
                max_tokens=eff_max_tokens,
                history_messages=history_messages,
            )
            try:
                resp = session.post(url, headers=headers, json=payload, timeout=timeout)
                status = int(getattr(resp, "status_code", 200))
                if status == 400 and rv.mode == "remote" and rf_mode != "prompt":
                    next_mode = "json_object" if rf_mode == "json_schema" else "prompt"
                    logger.warning(
                        "Remote VLM rejected response_format=%s with HTTP 400; downgrading to %s",
                        rf_mode,
                        next_mode,
                    )
                    rf_mode = next_mode
                    last_err = VLMClientError(f"VLM HTTP {status}: {resp.text[:300]}")
                    continue
                if status >= 500:
                    raise VLMClientError(f"VLM server HTTP {status}: {resp.text[:300]}")
                if not getattr(resp, "ok", False):
                    raise VLMClientError(f"VLM HTTP {status}: {resp.text[:500]}")
                body = resp.json()
                choice = body["choices"][0]
                raw_content = choice["message"].get("content") or ""
                try:
                    return _extract_json_object(raw_content)
                except json.JSONDecodeError as je:
                    finish_reason = choice.get("finish_reason", "unknown")
                    logger.warning(
                        "JSON parse failed (%s, finish_reason=%s, len=%d): %s | tail=%r",
                        schema_name,
                        finish_reason,
                        len(raw_content),
                        je,
                        raw_content[-180:],
                    )
                    raise
            except (requests.RequestException, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
                last_err = exc
                logger.warning(
                    "VLM chat_json attempt %d/%d failed (%s): %s",
                    attempt + 1,
                    retries + 1,
                    schema_name,
                    exc,
                )
            except VLMClientError as exc:
                last_err = exc
                if "HTTP 4" in str(exc):
                    raise
                logger.warning(
                    "VLM chat_json attempt %d/%d server error (%s): %s",
                    attempt + 1,
                    retries + 1,
                    schema_name,
                    exc,
                )

        raise VLMClientError(
            f"VLM structured call '{schema_name}' failed after {retries + 1} attempts: {last_err}"
        )

    def test_connection(self) -> dict[str, Any]:
        """Run a lightweight structured ping against the currently active VLM/LLM provider."""
        rv = self.config.resolved_vlm()
        t0 = time.monotonic()
        res = self.chat_json(
            system_prompt="You are a connectivity test endpoint. Reply only with JSON.",
            user_text='Return {"ok": true}.',
            schema_name="ping_test",
            json_schema={
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
                "additionalProperties": False,
            },
            temperature=0.0,
            max_tokens=64,
            timeout=30.0,
            retries=1 if rv.mode == "remote" else 0,
        )
        return {
            "ok": bool(res.get("ok", True)),
            "mode": rv.mode,
            "preset": rv.preset_name or rv.mode,
            "model": rv.model,
            "base_url": rv.base_url,
            "latency_ms": int((time.monotonic() - t0) * 1000),
        }
