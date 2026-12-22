"""Standalone Image Studio runtime for T2I, character portraits, multi-image fusion, and iterative editing."""
from __future__ import annotations

import json
import os
from pathlib import Path
import logging
import threading
import uuid
from typing import Any

from .backends.base import BackendConfigError, ImageBackendRegistry, ImageGenRequest, ImageTaskType
from .comfy_client import resolve_image_dimensions
from .config import StudioConfig
from .h3_prompt_compiler import strip_midjourney_flags
from .models import ImageStudioItem
from .prompts import IMAGE_STUDIO_POLISH_SYSTEM_PROMPT, IMAGE_STUDIO_QA_SYSTEM_PROMPT
from .resources import ResourceOrchestrator
from .vlm_client import VLMClient

logger = logging.getLogger(__name__)

IMAGE_POLISH_VLM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "prompt": {"type": "string"},
        "negative_prompt": {"type": "string"},
        "notes_zh": {"type": "string"},
    },
    "required": ["prompt", "negative_prompt", "notes_zh"],
    "additionalProperties": False,
}

IMAGE_STUDIO_QA_VLM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "passed": {"type": "boolean"},
        "score": {"type": "integer"},
        "issues": {"type": "array", "items": {"type": "string"}},
        "fix_prompt": {"type": "string"},
        "summary_zh": {"type": "string"},
    },
    "required": ["passed", "score", "issues", "fix_prompt", "summary_zh"],
    "additionalProperties": False,
}

_TASK_LABELS = {
    "t2i": "自由文生图 (Text-to-Image)",
    "character_ref": "角色参考定妆 (Character Portrait)",
    "multi_fusion": "多图参考融合 (Multi-Ref Fusion)",
    "edit": "基于成图按意见迭代改图 (Image Editing)",
}


class ImageStudioRuntime:
    """Encapsulates standalone image generation, prompt polishing, and persistent gallery history."""

    def __init__(
        self,
        *,
        studio_dir: Path,
        resources: ResourceOrchestrator,
        image_backends: ImageBackendRegistry | None,
        vlm: VLMClient,
        config: StudioConfig,
    ) -> None:
        self.studio_dir = Path(studio_dir).resolve()
        self.images_dir = self.studio_dir / "images"
        self.refs_dir = self.studio_dir / "refs"
        self.history_path = self.studio_dir / "history.json"
        self.studio_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.refs_dir.mkdir(parents=True, exist_ok=True)
        self.resources = resources
        self.image_backends = image_backends
        self.vlm = vlm
        self.config = config
        self._lock = threading.RLock()

    def _read_history(self) -> list[ImageStudioItem]:
        if not self.history_path.is_file():
            return []
        raw = json.loads(self.history_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return []
        return [ImageStudioItem.model_validate(x) for x in raw]

    def _write_history(self, items: list[ImageStudioItem]) -> None:
        tmp = self.history_path.with_name(f".history.{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(
            json.dumps([i.model_dump() for i in items], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, self.history_path)

    def list_history(self, limit: int = 60) -> list[ImageStudioItem]:
        with self._lock:
            items = self._read_history()
        return items[: max(1, limit)]

    def get_item(self, item_id: str) -> ImageStudioItem:
        with self._lock:
            for item in self._read_history():
                if item.item_id == item_id:
                    return item
        raise FileNotFoundError(f"Image Studio item '{item_id}' not found.")

    def resolve_image(self, filename: str) -> Path:
        safe = Path(filename).name
        target = (self.images_dir / safe).resolve()
        if not target.is_relative_to(self.images_dir) or not target.is_file():
            raise FileNotFoundError(f"Image Studio file '{safe}' not found.")
        return target

    def delete_item(self, item_id: str) -> None:
        with self._lock:
            items = self._read_history()
            target = next((x for x in items if x.item_id == item_id), None)
            if target is None:
                raise FileNotFoundError(f"Image Studio item '{item_id}' not found.")
            remaining = [x for x in items if x.item_id != item_id]
            self._write_history(remaining)
            img_file = (self.images_dir / Path(target.filename).name).resolve()
            if img_file.is_relative_to(self.images_dir) and img_file.is_file():
                img_file.unlink(missing_ok=True)

    def save_temp_ref_bytes(self, filename: str, data: bytes) -> Path:
        suffix = Path(filename or "ref.png").suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
            suffix = ".png"
        dest = (self.refs_dir / f"ref_{uuid.uuid4().hex[:10]}{suffix}").resolve()
        dest.write_bytes(data)
        return dest

    def polish_prompt(
        self,
        *,
        user_idea: str = "",
        task_type: str = "t2i",
        current_prompt: str = "",
        feedback: str = "",
        ref_paths: list[Path] | None = None,
    ) -> dict[str, str]:
        """Use VLM/LLM to expand an idea or revise a prompt with concrete visual details."""
        refs = (
            []
            if task_type == "t2i"
            else [Path(p) for p in (ref_paths or []) if Path(p).is_file()][:4]
        )
        self.resources.ensure_vlm_phase("vision" if refs else "text")

        mode_label = _TASK_LABELS.get(task_type, task_type)
        ref_desc = (
            f"共传入 {len(refs)} 张参考图（按顺序为 图1 ~ 图{len(refs)}）。"
            if refs
            else "（无参考图，纯文本构图）"
        )
        user_text = (
            f"【任务模式】{mode_label}\n"
            f"【参考图说明】{ref_desc}\n"
            f"【用户原始构想】{(user_idea or '').strip() or '（未单独填写，请结合参考图与当前提示词整理）'}\n"
            f"【当前生图提示词】{(current_prompt or '').strip() or '（暂无）'}\n"
            f"【导演修改意见】{(feedback or '').strip() or '（无额外修改意见，请按四要素扩写完善）'}\n\n"
            "请输出润色/修改后的结构化生图提示词 JSON。"
        )
        raw = self.vlm.chat_json(
            system_prompt=IMAGE_STUDIO_POLISH_SYSTEM_PROMPT,
            user_text=user_text,
            schema_name="image_studio_polish_result",
            json_schema=IMAGE_POLISH_VLM_SCHEMA,
            image_paths=refs or None,
            temperature=0.45,
            max_tokens=900,
        )
        clean_prompt = strip_midjourney_flags(str(raw.get("prompt") or current_prompt or user_idea).strip())
        clean_neg = strip_midjourney_flags(
            str(raw.get("negative_prompt") or "").strip()
            or "watermark, text, logo, blurry, extra limbs, deformed hands"
        )
        notes_zh = str(raw.get("notes_zh") or "").strip()
        return {
            "prompt": clean_prompt,
            "negative_prompt": clean_neg,
            "notes_zh": notes_zh,
        }

    def generate(
        self,
        *,
        prompt: str,
        negative_prompt: str = "",
        aspect_ratio: str = "3:4",
        backend_override: str | None = None,
        task_type: str = "t2i",
        user_idea: str = "",
        ref_paths: list[Path] | None = None,
        ref_asset_ids: list[str] | None = None,
        seed: int | None = None,
        parent_item_id: str | None = None,
        revision_note: str = "",
    ) -> ImageStudioItem:
        """Render an image via the selected ComfyUI backend and record it into gallery history."""
        if self.image_backends is None:
            raise RuntimeError("Image backend registry is not configured.")
        prompt_clean = strip_midjourney_flags((prompt or "").strip())
        if not prompt_clean:
            raise ValueError("prompt cannot be empty.")

        valid_task = task_type if task_type in ("t2i", "character_ref", "multi_fusion", "edit") else "t2i"
        if valid_task == "t2i":
            refs: list[Path] = []
            effective_ref_ids: list[str] = []
            route_task: ImageTaskType = "scene_t2i" if aspect_ratio in ("16:9", "4:3") else "character_t2i"
        else:
            refs = [Path(p) for p in (ref_paths or []) if Path(p).is_file()][:4]
            effective_ref_ids = [str(a) for a in (ref_asset_ids or []) if str(a).strip()]
            if not refs:
                raise ValueError(f"Task '{valid_task}' requires at least 1 reference image.")
            route_task = "character_ref" if valid_task == "character_ref" else "keyframe_compose"

        backend_name = (backend_override or "").strip() or None
        resolved_backend = self.image_backends.resolve(route_task, override=backend_name)
        if valid_task != "t2i" and not bool(getattr(resolved_backend, "supports_ref_images", True)):
            raise BackendConfigError(
                f"后端 '{resolved_backend.name}' 仅支持纯文生图 (T2I)，不支持参考图/定妆/多图融合/图改图，请切换为 Qwen2.1。"
            )

        self.resources.ensure_comfy_phase("image")
        self.resources.guard_resources(
            min_ram_gib=self.config.resources.min_ram_gib_shot_guard,
            min_vram_mib=None,
        )

        w, h = resolve_image_dimensions(aspect_ratio or "3:4", megapixels=1.0)
        item_id = f"img_{uuid.uuid4().hex[:10]}"
        filename = f"{item_id}.png"
        dest = (self.images_dir / filename).resolve()
        neg_clean = strip_midjourney_flags(
            (negative_prompt or "").strip()
            or "watermark, text, logo, blurry, extra limbs, deformed hands"
        )

        self.image_backends.generate(
            ImageGenRequest(
                task_type=route_task,
                prompt=prompt_clean,
                negative_prompt=neg_clean,
                dest_path=dest,
                ref_image_paths=refs,
                width=w,
                height=h,
                seed=seed,
                filename_prefix=f"IS_{item_id}",
                use_ref_latent_size=False,
                backend_override=backend_name,
                extra={
                    "use_consistency_lora": bool(refs)
                    and valid_task == "character_ref"
                    and self.config.image_gen.use_consistency_lora
                },
            )
        )

        item = ImageStudioItem(
            item_id=item_id,
            user_idea=(user_idea or "").strip(),
            prompt=prompt_clean,
            negative_prompt=neg_clean,
            task_type=valid_task,  # type: ignore[arg-type]
            backend=resolved_backend.name,
            aspect_ratio=aspect_ratio or "3:4",
            width=w,
            height=h,
            seed=seed,
            ref_asset_ids=effective_ref_ids,
            ref_filenames=[p.name for p in refs],
            image_path=str(dest),
            filename=filename,
            parent_item_id=parent_item_id,
            revision_note=(revision_note or "").strip(),
        )
        with self._lock:
            items = self._read_history()
            items.insert(0, item)
            self._write_history(items)

        rv = self.config.resolved_vlm()
        if (
            self.config.vlm.enable_image_studio_qa
            and rv.mode == "remote"
            and rv.supports_vision
        ):
            try:
                item = self.inspect_item(item.item_id, ref_paths=refs or None)
            except Exception:
                logger.warning("Remote Image Studio QA failed for %s; keeping generated item.", item.item_id, exc_info=True)
        return item

    def inspect_item(
        self,
        item_id: str,
        *,
        ref_paths: list[Path] | None = None,
    ) -> ImageStudioItem:
        """Inspect and score (0-10) a generated Image Studio image via VLM vision."""
        item = self.get_item(item_id)
        img_path = self.resolve_image(item.filename)

        refs: list[Path] = []
        if ref_paths:
            refs = [Path(p) for p in ref_paths if Path(p).is_file()][:2]
        else:
            if item.parent_item_id:
                try:
                    parent = self.get_item(item.parent_item_id)
                    refs.append(self.resolve_image(parent.filename))
                except FileNotFoundError:
                    pass
            for rf in item.ref_filenames:
                cand = (self.refs_dir / Path(rf).name).resolve()
                if cand.is_relative_to(self.refs_dir) and cand.is_file() and cand not in refs:
                    refs.append(cand)
                if len(refs) >= 2:
                    break

        self.resources.ensure_vlm_phase("vision")
        mode_label = _TASK_LABELS.get(item.task_type, item.task_type)
        qa_imgs = [*refs[:2], img_path]
        user_text = (
            f"【独立生图工坊成品质检】模式={mode_label} | 后端={item.backend} ({item.width}x{item.height})\n"
            f"- 用户原始构想：{item.user_idea or '（未单独填写）'}\n"
            f"- 修改要求：{item.revision_note or '（无）'}\n"
            f"- 实际生图提示词：{item.prompt}\n"
            + (
                f"- 图片顺序：前 {len(refs[:2])} 张为参考图/原图，最后 1 张为刚生成的成图，请重点核验参考一致度、人物构造与构图质量。"
                if refs
                else "- 图片顺序：纯文本生成（1 张成图），请核验主体动作/结构/构图是否命中提示词且无畸变。"
            )
        )
        qa = self.vlm.chat_json(
            system_prompt=IMAGE_STUDIO_QA_SYSTEM_PROMPT,
            user_text=user_text,
            schema_name="image_studio_qa_result",
            json_schema=IMAGE_STUDIO_QA_VLM_SCHEMA,
            image_paths=qa_imgs,
            temperature=0.2,
            max_tokens=900,
        )
        score = int(qa.get("score") or 0)
        threshold = int(self.config.image_gen.qa_pass_score)
        passed = bool(qa.get("passed")) and score >= threshold
        issues = [str(i).strip() for i in (qa.get("issues") or []) if str(i).strip()]
        summary = str(qa.get("summary_zh") or "").strip()
        fix_prompt = strip_midjourney_flags(str(qa.get("fix_prompt") or "").strip())

        notes = f"VLM评分 {score}/10（{'通过' if passed else '建议改图'}）"
        if issues:
            notes += f"：{'；'.join(issues)}"
        elif summary:
            notes += f"：{summary}"

        with self._lock:
            items = self._read_history()
            updated: ImageStudioItem | None = None
            for cur in items:
                if cur.item_id == item_id:
                    cur.qa_score = score
                    cur.qa_passed = passed
                    cur.qa_notes = notes
                    cur.qa_fix_prompt = fix_prompt
                    updated = cur
                    break
            if updated is None:
                raise FileNotFoundError(f"Image Studio item '{item_id}' not found.")
            self._write_history(items)
            return updated
