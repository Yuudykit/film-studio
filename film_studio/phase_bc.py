"""Milestone 3: Phase B asset/keyframe generation & Phase C VLM visual critic loop."""
from __future__ import annotations

import logging
from pathlib import Path
import re
from typing import Any

from .backends.base import ImageBackendRegistry, ImageGenRequest, ImageTaskType
from .comfy_client import resolve_image_dimensions
from .config import StudioConfig
from .engine import PipelineEngine, StageContext, StageOutcome
from .h3_prompt_compiler import sanitize_asset_tags
from .models import (
    AnchorMode,
    AssetBible,
    AssetStatus,
    CharacterAsset,
    Phase,
    ProjectStatus,
    PropAsset,
    SceneAsset,
    ShotStatus,
    Stage,
    WorkflowMode,
)
from .phase_a import _ensure_prop_isolated_prompt, sanitize_character_prompt
from .prompts import KEYFRAME_QA_SYSTEM_PROMPT, PROP_QA_SYSTEM_PROMPT
from .resources import ResourceOrchestrator
from .store import ProjectStore
from .tools import ToolRegistry
from .vlm_client import VLMClient

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Flat Draft-7 JSON Schema for VLM Visual QA
# ---------------------------------------------------------------------------

VISUAL_QA_VLM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "passed": {"type": "boolean"},
        "score": {"type": "integer"},
        "consistency_score": {"type": "integer"},
        "quality_score": {"type": "integer"},
        "has_unwanted_people": {"type": "boolean"},
        "issues": {"type": "array", "items": {"type": "string"}},
        "fix_prompt": {"type": "string"},
    },
    "required": [
        "passed",
        "score",
        "consistency_score",
        "quality_score",
        "has_unwanted_people",
        "issues",
        "fix_prompt",
    ],
    "additionalProperties": False,
}

KEYFRAME_QA_VLM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "passed": {"type": "boolean"},
        "score": {"type": "integer"},
        "issues": {"type": "array", "items": {"type": "string"}},
        "fix_prompt": {"type": "string"},
        "observation_zh": {"type": "string"},
    },
    "required": ["passed", "score", "issues", "fix_prompt", "observation_zh"],
    "additionalProperties": False,
}

CHARACTER_QA_SYSTEM_PROMPT = """你是 AI 影视制片系统的美术质检专家（Visual Critic）。
请检查生成的角色定妆图是否合格：
1. 若同时提供了参考图（第1张为原始参考图，第2张为生成设定图），对比人物的脸型气质、发型发色、服装款式与核心配饰是否高度一致。
2. 检查是否存在多肢体、严重五官畸变、文字水印、画面截断或多人混入等瑕疵。
3. 评分（1~10分）：7分及以上为合格（passed=true）；6分及以下为不合格（passed=false），并在 fix_prompt 中给出改进后的英文/中文生图提示词。
4. 角色图中有人物是正常的，has_unwanted_people 设为 false（除非画面里出现了多余的路人/第二个人）。
5. 仅输出严格符合 JSON Schema 的 JSON。"""

SCENE_QA_SYSTEM_PROMPT = """你是 AI 影视制片系统的场景空镜质检专家（Visual Critic）。
这是一张【无人场景空镜母图】，用于后续所有镜头锁定背景，禁止出现任何人物！
请严格检查：
1. 画面中是否出现了任何人影、人物、手脚或动物人物剪影？若有任何人物出现，必须将 has_unwanted_people 设为 true 且 passed 设为 false！
2. 空间布局、建筑结构、固定道具、光照时段是否与场景圣经描述一致？是否存在明显畸变、文字水印或透视崩坏？
3. 评分（1~10分）：无人且布局光照吻合且清晰无水印，7分及以上为合格；若不合格，在 fix_prompt 中给出强调无人空镜的修正生图提示词。
4. 仅输出严格符合 JSON Schema 的 JSON。"""


def _ensure_scene_empty_suffix(prompt: str) -> str:
    cleaned = (prompt or "").strip()
    lower = cleaned.lower()
    if "no people" not in lower or "no humans" not in lower:
        cleaned = f"{cleaned}, empty scene, no people, no characters, no humans, architectural background only".strip(", ")
    return cleaned


def normalize_qa_score(raw_score: Any, *, context_label: str = "visual_qa") -> int:
    """Normalize VLM QA scores onto the canonical 0..10 integer scale.

    Some VLMs drift to a 0..100 scale when a rubric omits the range explicitly
    (observed in prop QA logs returning 76/80/90). Convert 10 < x <= 100 via
    round(x / 10) with a warning, and clamp all results into [0, 10].
    """
    if raw_score is None or isinstance(raw_score, bool):
        return 0
    try:
        val = float(raw_score)
    except (TypeError, ValueError):
        return 0
    if val != val:  # NaN guard
        return 0
    if 10.0 < val <= 100.0:
        converted = int(round(val / 10.0))
        logger.warning(
            "VLM QA score scale drift detected in %s: raw=%s -> normalized=%s (0..10 scale)",
            context_label,
            raw_score,
            converted,
        )
        val = float(converted)
    return max(0, min(10, int(round(val))))


class PhaseBCRuntime:
    """Encapsulates Phase B (pluggable image gen) and Phase C (VLM visual critic) tools."""

    def __init__(
        self,
        *,
        store: ProjectStore,
        resources: ResourceOrchestrator,
        image_backends: ImageBackendRegistry,
        vlm: VLMClient,
        config: StudioConfig,
    ) -> None:
        self.store = store
        self.resources = resources
        self.image_backends = image_backends
        self.vlm = vlm
        self.config = config

    def generate_character_assets(
        self,
        project_id: str,
        *,
        asset_ids: list[str] | None = None,
        force: bool = False,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Generate character anchor images via ComfyUI Qwen2.1-Turbo."""
        state = self.store.load_state(project_id)
        bible = self.store.load_asset_bible(project_id)
        intent = self.store.load_intent(project_id)
        if bible is None:
            raise ValueError("asset_bible.json missing; run Phase A first.")

        targets: list[CharacterAsset] = []
        id_filter = set(asset_ids) if asset_ids else None
        for ch in bible.characters:
            if id_filter is not None and ch.asset_id not in id_filter:
                continue
            needs_gen = (
                force
                or not ch.image_path
                or not Path(ch.image_path).is_file()
                or AssetStatus(ch.status) in (AssetStatus.PENDING, AssetStatus.QA_FAILED)
            )
            if needs_gen:
                targets.append(ch)

        if not targets:
            return {"generated": [], "skipped": len(bible.characters)}

        reused_ids: list[str] = []
        if WorkflowMode(state.workflow_mode) == WorkflowMode.H3_DIRECT and not force:
            to_generate: list[CharacterAsset] = []
            for ch in targets:
                if ch.source_ref_path and Path(ch.source_ref_path).is_file():
                    ch.image_path = ch.source_ref_path
                    ch.status = AssetStatus.LOCKED
                    ch.qa_notes = "复用上传/素材库参考图（H3 极速直出）"
                    reused_ids.append(ch.asset_id)
                    self.store.record_event(
                        project_id,
                        "asset.generated",
                        {"kind": "character", "asset_id": ch.asset_id, "path": ch.image_path, "reused": True},
                    )
                else:
                    to_generate.append(ch)
            if reused_ids:
                self.store.save_asset_bible(project_id, bible)
            targets = to_generate
            if not targets:
                return {"generated": [], "reused": reused_ids, "count": 0}

        self.resources.ensure_comfy_phase("image")
        pdir = self.store.project_dir(project_id)
        generated_ids: list[str] = []

        for ch in targets:
            self.resources.guard_resources(
                min_ram_gib=self.config.resources.min_ram_gib_shot_guard,
                min_vram_mib=None,
            )
            dest = pdir / "assets" / "characters" / f"{ch.asset_id}.png"
            clean_prompt = sanitize_character_prompt(ch.generation_prompt) or (
                f"{bible.style_anchor or (intent.visual_style if intent else '')}, {ch.description}"
            )

            refs: list[Path] = []
            if ch.source_ref_path and Path(ch.source_ref_path).is_file():
                refs.append(Path(ch.source_ref_path))
                prompt_text = (
                    "保持参考图人物的脸部五官、发型发色、服装款式与细节完全一致，"
                    f"生成清晰的单人正面半身/全身定妆照，干净柔光棚拍背景。{clean_prompt}"
                )
            else:
                prompt_text = f"Solo character design portrait, clean soft studio background, {clean_prompt}"

            was_regen = bool(ch.image_path)
            task_type: ImageTaskType = "character_ref" if refs else "character_t2i"
            self.image_backends.generate(
                ImageGenRequest(
                    task_type=task_type,
                    prompt=prompt_text,
                    negative_prompt=(
                        "multiple people, crowd, collage, multi-panel, turnaround sheet, split screen, "
                        "multiple views, extra limbs, deformed hands, watermark, text, blurry"
                    ),
                    dest_path=dest,
                    ref_image_paths=refs,
                    width=864,
                    height=1152,
                    seed=seed,
                    filename_prefix=f"FS_{project_id}_{ch.asset_id}",
                    use_ref_latent_size=False,
                    extra={"use_consistency_lora": bool(refs) and self.config.image_gen.use_consistency_lora},
                )
            )
            ch.image_path = str(dest)
            ch.status = AssetStatus.GENERATED
            if was_regen:
                ch.retries += 1
            generated_ids.append(ch.asset_id)
            self.store.save_asset_bible(project_id, bible)
            self.store.record_event(
                project_id,
                "asset.generated",
                {"kind": "character", "asset_id": ch.asset_id, "path": str(dest)},
            )

        return {"generated": generated_ids, "reused": reused_ids, "count": len(generated_ids)}

    def generate_scene_assets(
        self,
        project_id: str,
        *,
        asset_ids: list[str] | None = None,
        force: bool = False,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Generate locked empty-scene anchor images via ComfyUI Qwen2.1-Turbo."""
        state = self.store.load_state(project_id)
        bible = self.store.load_asset_bible(project_id)
        intent = self.store.load_intent(project_id)
        if bible is None:
            raise ValueError("asset_bible.json missing; run Phase A first.")

        targets: list[SceneAsset] = []
        id_filter = set(asset_ids) if asset_ids else None
        for sc in bible.scenes:
            if id_filter is not None and sc.asset_id not in id_filter:
                continue
            needs_gen = (
                force
                or not sc.image_path
                or not Path(sc.image_path).is_file()
                or AssetStatus(sc.status) in (AssetStatus.PENDING, AssetStatus.QA_FAILED)
            )
            if needs_gen:
                targets.append(sc)

        if not targets:
            return {"generated": [], "skipped": len(bible.scenes)}

        reused_ids: list[str] = []
        if WorkflowMode(state.workflow_mode) == WorkflowMode.H3_DIRECT and not force:
            to_generate: list[SceneAsset] = []
            for sc in targets:
                if sc.source_ref_path and Path(sc.source_ref_path).is_file():
                    sc.image_path = sc.source_ref_path
                    sc.status = AssetStatus.LOCKED
                    sc.qa_notes = "复用上传/素材库场景参考图（H3 极速直出）"
                    reused_ids.append(sc.asset_id)
                    self.store.record_event(
                        project_id,
                        "asset.generated",
                        {"kind": "scene", "asset_id": sc.asset_id, "path": sc.image_path, "reused": True},
                    )
                else:
                    to_generate.append(sc)
            if reused_ids:
                self.store.save_asset_bible(project_id, bible)
            targets = to_generate
            if not targets:
                return {"generated": [], "reused": reused_ids, "count": 0}

        self.resources.ensure_comfy_phase("image")
        aspect = intent.aspect_ratio if intent else "16:9"
        w, h = resolve_image_dimensions(aspect, megapixels=1.0)
        pdir = self.store.project_dir(project_id)
        generated_ids: list[str] = []

        for sc in targets:
            self.resources.guard_resources(
                min_ram_gib=self.config.resources.min_ram_gib_shot_guard,
                min_vram_mib=None,
            )
            dest = pdir / "assets" / "scenes" / f"{sc.asset_id}.png"
            prompt_text = _ensure_scene_empty_suffix(sc.generation_prompt or sc.location_desc)
            was_regen = bool(sc.image_path)

            self.image_backends.generate(
                ImageGenRequest(
                    task_type="scene_t2i",
                    prompt=prompt_text,
                    negative_prompt=(
                        "people, person, human, woman, girl, man, maid, silhouette, "
                        "crowd, character, text, watermark, logo, blurry, distorted"
                    ),
                    dest_path=dest,
                    ref_image_paths=[],
                    width=w,
                    height=h,
                    seed=seed,
                    filename_prefix=f"FS_{project_id}_{sc.asset_id}",
                    use_ref_latent_size=False,
                    extra={"use_consistency_lora": False},
                )
            )
            sc.image_path = str(dest)
            sc.status = AssetStatus.GENERATED
            if was_regen:
                sc.retries += 1
            generated_ids.append(sc.asset_id)
            self.store.save_asset_bible(project_id, bible)
            self.store.record_event(
                project_id,
                "asset.generated",
                {"kind": "scene", "asset_id": sc.asset_id, "path": str(dest)},
            )

        return {"generated": generated_ids, "reused": reused_ids, "count": len(generated_ids)}

    def generate_prop_assets(
        self,
        project_id: str,
        *,
        asset_ids: list[str] | None = None,
        force: bool = False,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Generate isolated studio reference anchor images for plot-important props."""
        state = self.store.load_state(project_id)
        bible = self.store.load_asset_bible(project_id)
        intent = self.store.load_intent(project_id)
        if bible is None:
            raise ValueError("asset_bible.json missing; run Phase A first.")

        targets: list[PropAsset] = []
        id_filter = set(asset_ids) if asset_ids else None
        for pr in bible.props:
            if id_filter is not None and pr.asset_id not in id_filter:
                continue
            needs_gen = (
                force
                or not pr.image_path
                or not Path(pr.image_path).is_file()
                or AssetStatus(pr.status) in (AssetStatus.PENDING, AssetStatus.QA_FAILED)
            )
            if needs_gen:
                targets.append(pr)

        if not targets:
            return {"generated": [], "skipped": len(bible.props)}

        reused_ids: list[str] = []
        if WorkflowMode(state.workflow_mode) == WorkflowMode.H3_DIRECT and not force:
            to_generate: list[PropAsset] = []
            for pr in targets:
                if pr.source_ref_path and Path(pr.source_ref_path).is_file():
                    pr.image_path = pr.source_ref_path
                    pr.status = AssetStatus.LOCKED
                    pr.qa_notes = "复用上传/素材库道具参考图（H3 极速直出）"
                    reused_ids.append(pr.asset_id)
                    self.store.record_event(
                        project_id,
                        "asset.generated",
                        {"kind": "prop", "asset_id": pr.asset_id, "path": pr.image_path, "reused": True},
                    )
                else:
                    to_generate.append(pr)
            if reused_ids:
                self.store.save_asset_bible(project_id, bible)
            targets = to_generate
            if not targets:
                return {"generated": [], "reused": reused_ids, "count": 0}

        self.resources.ensure_comfy_phase("image")
        pdir = self.store.project_dir(project_id)
        generated_ids: list[str] = []
        style = bible.style_anchor or (intent.visual_style if intent else "")

        for pr in targets:
            self.resources.guard_resources(
                min_ram_gib=self.config.resources.min_ram_gib_shot_guard,
                min_vram_mib=None,
            )
            dest = pdir / "assets" / "props" / f"{pr.asset_id}.png"
            clean_prompt = _ensure_prop_isolated_prompt(
                pr.generation_prompt, pr.name, pr.description, style
            )

            refs: list[Path] = []
            if pr.source_ref_path and Path(pr.source_ref_path).is_file():
                refs.append(Path(pr.source_ref_path))
                prompt_text = (
                    "保持参考图中物品的外形结构、材质质感、颜色与细节纹理完全一致，"
                    f"生成干净纯色棚拍背景下的单个物品定妆参照图。{clean_prompt}"
                )
                task_type: ImageTaskType = "character_ref"
            else:
                prompt_text = clean_prompt
                task_type = "scene_t2i"

            was_regen = bool(pr.image_path)
            self.image_backends.generate(
                ImageGenRequest(
                    task_type=task_type,
                    prompt=prompt_text,
                    negative_prompt=(
                        "people, person, human, hand, fingers, holding, arm, woman, man, "
                        "crowd, text, watermark, logo, blurry, cluttered background"
                    ),
                    dest_path=dest,
                    ref_image_paths=refs,
                    width=1024,
                    height=1024,
                    seed=seed,
                    filename_prefix=f"FS_{project_id}_{pr.asset_id}",
                    use_ref_latent_size=False,
                    extra={"use_consistency_lora": False},
                )
            )
            pr.image_path = str(dest)
            pr.status = AssetStatus.GENERATED
            if was_regen:
                pr.retries += 1
            generated_ids.append(pr.asset_id)
            self.store.save_asset_bible(project_id, bible)
            self.store.record_event(
                project_id,
                "asset.generated",
                {"kind": "prop", "asset_id": pr.asset_id, "path": str(dest)},
            )

        return {"generated": generated_ids, "reused": reused_ids, "count": len(generated_ids)}

    def inspect_visual_asset(
        self,
        project_id: str,
        *,
        asset_id: str | None = None,
        pass_score: int | None = None,
    ) -> dict[str, Any]:
        """Inspect generated character & scene anchor images using local VLM vision."""
        bible = self.store.load_asset_bible(project_id)
        if bible is None:
            raise ValueError("asset_bible.json missing.")

        chars_to_check: list[CharacterAsset] = []
        scenes_to_check: list[SceneAsset] = []
        props_to_check: list[PropAsset] = []
        for ch in bible.characters:
            if asset_id is not None and ch.asset_id != asset_id:
                continue
            if ch.image_path and Path(ch.image_path).is_file() and (
                asset_id is not None or AssetStatus(ch.status) == AssetStatus.GENERATED
            ):
                chars_to_check.append(ch)
        for sc in bible.scenes:
            if asset_id is not None and sc.asset_id != asset_id:
                continue
            if sc.image_path and Path(sc.image_path).is_file() and (
                asset_id is not None or AssetStatus(sc.status) == AssetStatus.GENERATED
            ):
                scenes_to_check.append(sc)
        for pr in bible.props:
            if asset_id is not None and pr.asset_id != asset_id:
                continue
            if pr.image_path and Path(pr.image_path).is_file() and (
                asset_id is not None or AssetStatus(pr.status) == AssetStatus.GENERATED
            ):
                props_to_check.append(pr)

        if not chars_to_check and not scenes_to_check and not props_to_check:
            return {"all_passed": True, "passed_ids": [], "failed_ids": [], "results": []}

        self.resources.ensure_vlm_phase("vision")
        threshold = int(pass_score or self.config.image_gen.qa_pass_score)
        from .director_copilot import build_director_context_block

        mem_ctx = build_director_context_block(
            self.store,
            project_id,
            enabled=self.config.vlm.enable_director_memory,
        )

        passed_ids: list[str] = []
        failed_ids: list[str] = []
        results: list[dict[str, Any]] = []

        for ch in chars_to_check:
            imgs: list[Path] = []
            has_ref = bool(ch.source_ref_path and Path(ch.source_ref_path).is_file())
            if has_ref:
                imgs.append(Path(ch.source_ref_path))  # type: ignore[arg-type]
            imgs.append(Path(ch.image_path))  # type: ignore[arg-type]

            user_text = (
                f"【角色圣经核验】{ch.asset_id} ({ch.name})\n"
                f"- 设定描述：{ch.description}\n"
                f"- 生图提示词：{ch.generation_prompt}\n"
                + (
                    "- 图片说明：第1张为原始参考图，第2张为刚生成的角色定妆图，请核验一致性与画面质量。"
                    if has_ref
                    else "- 图片说明：无原始参考图，请核验生成图是否符合描述且无畸变/多肢体/多余人物。"
                )
                + (f"\n\n{mem_ctx}" if mem_ctx else "")
            )
            qa = self.vlm.chat_json(
                system_prompt=CHARACTER_QA_SYSTEM_PROMPT,
                user_text=user_text,
                schema_name="visual_qa_result",
                json_schema=VISUAL_QA_VLM_SCHEMA,
                image_paths=imgs,
                temperature=0.2,
                max_tokens=700,
            )
            score = normalize_qa_score(qa.get("score"), context_label=f"character:{ch.asset_id}")
            ok = bool(qa.get("passed")) and score >= threshold
            issues = [str(i).strip() for i in (qa.get("issues") or []) if str(i).strip()]
            fix_prompt = sanitize_character_prompt(str(qa.get("fix_prompt") or "").strip())

            ch.qa_score = score
            ch.qa_notes = "; ".join(issues) if issues else "QA passed"
            ch.status = AssetStatus.QA_PASSED if ok else AssetStatus.QA_FAILED
            if not ok and fix_prompt:
                ch.generation_prompt = fix_prompt

            (passed_ids if ok else failed_ids).append(ch.asset_id)
            results.append({"asset_id": ch.asset_id, "kind": "character", "passed": ok, "score": score, "issues": issues})
            self.store.save_asset_bible(project_id, bible)
            self.store.record_event(
                project_id,
                "asset.inspected",
                {"kind": "character", "asset_id": ch.asset_id, "passed": ok, "score": score},
            )

        for sc in scenes_to_check:
            props_str = "、".join(sc.fixed_props) if sc.fixed_props else "无"
            user_text = (
                f"【场景空镜核验】{sc.asset_id} ({sc.name})\n"
                f"- 地点：{sc.location_desc}\n"
                f"- 锁定光照：{sc.lighting_time}\n"
                f"- 空间布局：{sc.spatial_layout}\n"
                f"- 固定道具：{props_str}\n"
                "请检查这张场景图是否完全无人（不能出现任何人物/人影）且布局光影符合要求。"
                + (f"\n\n{mem_ctx}" if mem_ctx else "")
            )
            qa = self.vlm.chat_json(
                system_prompt=SCENE_QA_SYSTEM_PROMPT,
                user_text=user_text,
                schema_name="visual_qa_result",
                json_schema=VISUAL_QA_VLM_SCHEMA,
                image_paths=[Path(sc.image_path)],  # type: ignore[arg-type]
                temperature=0.2,
                max_tokens=700,
            )
            score = normalize_qa_score(qa.get("score"), context_label=f"scene:{sc.asset_id}")
            has_people = bool(qa.get("has_unwanted_people", False))
            ok = bool(qa.get("passed")) and score >= threshold and not has_people
            issues = [str(i).strip() for i in (qa.get("issues") or []) if str(i).strip()]
            if has_people and not any("人" in i or "people" in i.lower() for i in issues):
                issues.insert(0, "场景空镜中出现了多余人物")
            fix_prompt = str(qa.get("fix_prompt") or "").strip()

            sc.qa_score = score
            sc.qa_notes = "; ".join(issues) if issues else "QA passed"
            sc.status = AssetStatus.QA_PASSED if ok else AssetStatus.QA_FAILED
            if not ok and fix_prompt:
                sc.generation_prompt = _ensure_scene_empty_suffix(fix_prompt)

            (passed_ids if ok else failed_ids).append(sc.asset_id)
            results.append(
                {
                    "asset_id": sc.asset_id,
                    "kind": "scene",
                    "passed": ok,
                    "score": score,
                    "has_unwanted_people": has_people,
                    "issues": issues,
                }
            )
            self.store.save_asset_bible(project_id, bible)
            self.store.record_event(
                project_id,
                "asset.inspected",
                {
                    "kind": "scene",
                    "asset_id": sc.asset_id,
                    "passed": ok,
                    "score": score,
                    "has_unwanted_people": has_people,
                },
            )

        for pr in props_to_check:
            imgs: list[Path] = []
            has_ref = bool(pr.source_ref_path and Path(pr.source_ref_path).is_file() and Path(pr.source_ref_path) != Path(pr.image_path or ""))
            if has_ref:
                imgs.append(Path(pr.source_ref_path))  # type: ignore[arg-type]
            imgs.append(Path(pr.image_path))  # type: ignore[arg-type]
            user_text = (
                f"【重要道具圣经核验】{pr.asset_id} ({pr.name})\n"
                f"- 物品描述：{pr.description}\n"
                f"- 关联角色/场景：{pr.owner_or_scene or '通用剧情道具'}\n"
                f"- 生图提示词：{pr.generation_prompt}\n"
                + (
                    "- 图片说明：第1张为原始道具参考图，第2张为刚生成的道具定妆图，请核验一致度与单物体纯净度。"
                    if has_ref
                    else "- 图片说明：无原参考图，请核验是否为干净纯背景单个物品（不能出现人手/人物/杂乱多余物）。"
                )
                + (f"\n\n{mem_ctx}" if mem_ctx else "")
            )
            qa = self.vlm.chat_json(
                system_prompt=PROP_QA_SYSTEM_PROMPT,
                user_text=user_text,
                schema_name="visual_qa_result",
                json_schema=VISUAL_QA_VLM_SCHEMA,
                image_paths=imgs,
                temperature=0.2,
                max_tokens=700,
            )
            score = normalize_qa_score(qa.get("score"), context_label=f"prop:{pr.asset_id}")
            has_people = bool(qa.get("has_unwanted_people", False))
            ok = bool(qa.get("passed")) and score >= threshold and not has_people
            issues = [str(i).strip() for i in (qa.get("issues") or []) if str(i).strip()]
            if has_people and not any("人" in i or "手" in i or "people" in i.lower() or "hand" in i.lower() for i in issues):
                issues.insert(0, "道具定妆图中出现了无关人手或人物")
            fix_prompt = str(qa.get("fix_prompt") or "").strip()

            pr.qa_score = score
            pr.qa_notes = "; ".join(issues) if issues else "QA passed"
            pr.status = AssetStatus.QA_PASSED if ok else AssetStatus.QA_FAILED
            if not ok and fix_prompt:
                pr.generation_prompt = _ensure_prop_isolated_prompt(fix_prompt, pr.name, pr.description, bible.style_anchor)

            (passed_ids if ok else failed_ids).append(pr.asset_id)
            results.append(
                {
                    "asset_id": pr.asset_id,
                    "kind": "prop",
                    "passed": ok,
                    "score": score,
                    "has_unwanted_people": has_people,
                    "issues": issues,
                }
            )
            self.store.save_asset_bible(project_id, bible)
            self.store.record_event(
                project_id,
                "asset.inspected",
                {
                    "kind": "prop",
                    "asset_id": pr.asset_id,
                    "passed": ok,
                    "score": score,
                    "has_unwanted_people": has_people,
                },
            )

        return {
            "all_passed": len(failed_ids) == 0,
            "passed_ids": passed_ids,
            "failed_ids": failed_ids,
            "results": results,
        }

    def compose_shot_keyframe(
        self,
        project_id: str,
        *,
        shot_ids: list[int] | None = None,
        force: bool = False,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Compose keyframe anchor images (Scene canvas + Character ref) for keyframe shots."""
        sb = self.store.load_storyboard(project_id)
        bible = self.store.load_asset_bible(project_id)
        intent = self.store.load_intent(project_id)
        if sb is None or bible is None:
            raise ValueError("shots.json and asset_bible.json are required before composing keyframes.")

        id_filter = set(shot_ids) if shot_ids else None
        targets = []
        for sh in sb.shots:
            if id_filter is not None and sh.shot_id not in id_filter:
                continue
            if AnchorMode(sh.anchor_mode) != AnchorMode.KEYFRAME:
                continue
            if force or not sh.keyframe_path or not Path(sh.keyframe_path).is_file():
                targets.append(sh)

        if not targets:
            return {"composed": [], "count": 0}

        self.resources.ensure_comfy_phase("image")
        w, h = resolve_image_dimensions(sb.aspect_ratio or (intent.aspect_ratio if intent else "16:9"), 1.0)
        pdir = self.store.project_dir(project_id)
        composed_ids: list[int] = []

        for sh in targets:
            self.resources.guard_resources(
                min_ram_gib=self.config.resources.min_ram_gib_shot_guard,
                min_vram_mib=None,
            )

            # Put the locked scene anchor first as Image 1 so Qwen2.1 preserves its 16:9 canvas layout,
            # followed by appearing character assets (Image 2..N).
            scene_asset = bible.get_asset(sh.scene_id)
            ref_paths: list[Path] = []
            role_notes: list[str] = []
            asset_slot_map: dict[str, int] = {}

            if isinstance(scene_asset, SceneAsset) and scene_asset.image_path and Path(scene_asset.image_path).is_file():
                ref_paths.append(Path(scene_asset.image_path))
                asset_slot_map[scene_asset.asset_id] = len(ref_paths)
                role_notes.append(f"图{len(ref_paths)}为固定场景「{scene_asset.name}」（保持空间结构、道具与光照不变）")

            for binding in sh.picture_bindings:
                if len(ref_paths) >= 4:
                    break
                if binding.asset_id in asset_slot_map:
                    continue
                asset = bible.get_asset(binding.asset_id)
                if isinstance(asset, CharacterAsset):
                    cand = asset.image_path or asset.source_ref_path
                    if cand and Path(cand).is_file():
                        ref_paths.append(Path(cand))
                        asset_slot_map[asset.asset_id] = len(ref_paths)
                        role_notes.append(f"图{len(ref_paths)}为角色「{asset.name}」（严格保持人物外貌、发型与服装细节一致）")
                elif isinstance(asset, PropAsset):
                    cand = asset.image_path or asset.source_ref_path
                    if cand and Path(cand).is_file():
                        ref_paths.append(Path(cand))
                        asset_slot_map[asset.asset_id] = len(ref_paths)
                        role_notes.append(f"图{len(ref_paths)}为重要道具「{asset.name}」（严格保持物品造型、材质与细节一致）")

            id_to_fig = {aid: f"图{slot_idx}" for aid, slot_idx in asset_slot_map.items()}
            scene_fig = id_to_fig.get(sh.scene_id, "")
            char_figs = [id_to_fig[c] for c in sh.characters if c in id_to_fig]
            prop_figs = [id_to_fig[p] for p in getattr(sh, "props", []) if p in id_to_fig]
            raw_kf_prompt = sanitize_asset_tags(
                sh.keyframe_prompt or f"{sh.start_state_zh} {sh.action_zh}",
                id_to_fig,
                fallback_scene_label=scene_fig,
                fallback_char_label=(char_figs[0] if char_figs else ""),
                fallback_prop_label=(prop_figs[0] if prop_figs else ""),
            )

            legend = "；".join(role_notes)
            composed_prompt = f"{legend}。请将人物自然融合至固定场景中并保持画风统一：{raw_kf_prompt}" if legend else raw_kf_prompt

            dest = pdir / "keyframes" / f"shot_{sh.shot_id:02d}.png"
            self.image_backends.generate(
                ImageGenRequest(
                    task_type="keyframe_compose",
                    prompt=composed_prompt,
                    negative_prompt="watermark, text, logo, split screen, deformed limbs, extra fingers, blurry",
                    dest_path=dest,
                    ref_image_paths=ref_paths,
                    width=w,
                    height=h,
                    seed=seed,
                    filename_prefix=f"FS_{project_id}_kf{sh.shot_id:02d}",
                    use_ref_latent_size=bool(ref_paths and isinstance(scene_asset, SceneAsset) and scene_asset.image_path),
                    extra={"use_consistency_lora": False},
                )
            )
            sh.keyframe_path = str(dest)
            sh.status = ShotStatus.KEYFRAME_READY

            # Always-on cloud vision supervision: inspect composed keyframe while ComfyUI stays hot in VRAM
            rv = self.config.resolved_vlm()
            if (
                self.vlm is not None
                and self.config.vlm.enable_keyframe_qa
                and rv.mode == "remote"
                and rv.supports_vision
            ):
                try:
                    from .director_copilot import build_director_context_block

                    mem_ctx = build_director_context_block(
                        self.store,
                        project_id,
                        enabled=self.config.vlm.enable_director_memory,
                    )
                    qa_imgs = [*ref_paths[:2], dest]
                    qa_user_text = (
                        f"【第 #{sh.shot_id} 镜首帧视觉质检】{sh.shot_title_zh}\n"
                        f"- 起势画面：{sh.start_state_zh}\n"
                        f"- 首帧提示词：{composed_prompt}\n"
                        + (f"\n{mem_ctx}\n" if mem_ctx else "")
                        + f"- 图片顺序：前 {min(len(ref_paths), 2)} 张为场景/角色参考图，最后 1 张为刚合成的首帧图。"
                    )
                    qa = self.vlm.chat_json(
                        system_prompt=KEYFRAME_QA_SYSTEM_PROMPT,
                        user_text=qa_user_text,
                        schema_name="keyframe_qa_result",
                        json_schema=KEYFRAME_QA_VLM_SCHEMA,
                        image_paths=qa_imgs,
                        temperature=0.2,
                        max_tokens=700,
                    )
                    score = normalize_qa_score(qa.get("score"), context_label=f"keyframe_auto:{sh.shot_id}")
                    threshold = int(self.config.image_gen.qa_pass_score)
                    passed = bool(qa.get("passed")) and score >= threshold
                    issues = [str(x).strip() for x in (qa.get("issues") or []) if str(x).strip()]
                    fix_prompt = sanitize_asset_tags(
                        str(qa.get("fix_prompt") or "").strip(),
                        id_to_fig,
                        fallback_scene_label=scene_fig,
                        fallback_char_label=(char_figs[0] if char_figs else ""),
                        fallback_prop_label=(prop_figs[0] if prop_figs else ""),
                    )
                    obs = str(qa.get("observation_zh") or "").strip()

                    sh.qa_score = score
                    retried = False
                    if not passed and fix_prompt:
                        sh.keyframe_prompt = fix_prompt
                        retry_prompt = f"{legend}。{fix_prompt}" if legend else fix_prompt
                        self.image_backends.generate(
                            ImageGenRequest(
                                task_type="keyframe_compose",
                                prompt=retry_prompt,
                                negative_prompt="watermark, text, logo, split screen, deformed limbs, extra fingers, blurry",
                                dest_path=dest,
                                ref_image_paths=ref_paths,
                                width=w,
                                height=h,
                                seed=(seed + 1 if seed is not None else None),
                                filename_prefix=f"FS_{project_id}_kf{sh.shot_id:02d}_fix",
                                use_ref_latent_size=bool(ref_paths and isinstance(scene_asset, SceneAsset) and scene_asset.image_path),
                                extra={"use_consistency_lora": False},
                            )
                        )
                        retried = True
                        sh.qa_notes = f"首帧QA({score}分)触发自动修正重绘: {'; '.join(issues)}"
                    else:
                        sh.qa_notes = f"首帧QA通过({score}分)" + (f": {'; '.join(issues)}" if issues else "")

                    if obs and self.config.vlm.enable_director_memory:
                        self.store.record_continuity_note(project_id, f"shot_{sh.shot_id:02d}_keyframe", obs)
                    self.store.record_event(
                        project_id,
                        "keyframe.inspected",
                        {"shot_id": sh.shot_id, "passed": passed, "score": score, "retried": retried, "issues": issues},
                    )
                except Exception:
                    logger.warning("Remote keyframe QA failed for shot %s; keeping composed keyframe.", sh.shot_id, exc_info=True)

            composed_ids.append(sh.shot_id)
            self.store.save_storyboard(project_id, sb)
            self.store.record_event(
                project_id,
                "keyframe.composed",
                {"shot_id": sh.shot_id, "path": str(dest), "refs": len(ref_paths)},
            )

        return {"composed": composed_ids, "count": len(composed_ids)}

    def inspect_shot_keyframe(self, project_id: str, shot_id: int) -> dict[str, Any]:
        """Run on-demand VLM visual inspection & 0-10 scoring on a shot's keyframe image."""
        sb = self.store.load_storyboard(project_id)
        bible = self.store.load_asset_bible(project_id)
        if sb is None or bible is None:
            raise ValueError("shots.json and asset_bible.json are required.")
        sh = next((s for s in sb.shots if s.shot_id == shot_id), None)
        if sh is None:
            raise KeyError(f"Shot #{shot_id} not found.")
        if not sh.keyframe_path or not Path(sh.keyframe_path).is_file():
            raise FileNotFoundError(f"Shot #{shot_id} has no composed keyframe image.")

        self.resources.ensure_vlm_phase("vision")
        ref_paths: list[Path] = []
        scene_asset = bible.get_asset(sh.scene_id)
        if isinstance(scene_asset, SceneAsset) and scene_asset.image_path and Path(scene_asset.image_path).is_file():
            ref_paths.append(Path(scene_asset.image_path))
        for binding in sh.picture_bindings:
            if len(ref_paths) >= 2:
                break
            asset = bible.get_asset(binding.asset_id)
            if isinstance(asset, (CharacterAsset, PropAsset)):
                cand = asset.image_path or asset.source_ref_path
                if cand and Path(cand).is_file() and Path(cand) not in ref_paths:
                    ref_paths.append(Path(cand))

        from .director_copilot import build_director_context_block

        mem_ctx = build_director_context_block(
            self.store,
            project_id,
            enabled=self.config.vlm.enable_director_memory,
        )
        qa_imgs = [*ref_paths[:2], Path(sh.keyframe_path)]
        qa_user_text = (
            f"【第 #{sh.shot_id} 镜首帧视觉质检】{sh.shot_title_zh}\n"
            f"- 起势画面：{sh.start_state_zh}\n"
            f"- 首帧提示词：{sh.keyframe_prompt or sh.action_zh}\n"
            + (f"\n{mem_ctx}\n" if mem_ctx else "")
            + f"- 图片顺序：前 {len(ref_paths[:2])} 张为参考资产图，最后 1 张为分镜首帧图。"
        )
        qa = self.vlm.chat_json(
            system_prompt=KEYFRAME_QA_SYSTEM_PROMPT,
            user_text=qa_user_text,
            schema_name="keyframe_qa_result",
            json_schema=KEYFRAME_QA_VLM_SCHEMA,
            image_paths=qa_imgs,
            temperature=0.2,
            max_tokens=700,
        )
        score = normalize_qa_score(qa.get("score"), context_label=f"keyframe:{sh.shot_id}")
        threshold = int(self.config.image_gen.qa_pass_score)
        passed = bool(qa.get("passed")) and score >= threshold
        issues = [str(x).strip() for x in (qa.get("issues") or []) if str(x).strip()]
        obs = str(qa.get("observation_zh") or "").strip()
        fix_prompt = str(qa.get("fix_prompt") or "").strip()

        sh.qa_score = score
        sh.qa_notes = (
            f"首帧QA({'通过' if passed else '需优化'} {score}分)"
            + (f": {'; '.join(issues)}" if issues else (f" - {obs}" if obs else ""))
        )
        self.store.save_storyboard(project_id, sb)
        if obs and self.config.vlm.enable_director_memory:
            self.store.record_continuity_note(project_id, f"shot_{sh.shot_id:02d}_keyframe", obs)
        self.store.record_event(
            project_id,
            "keyframe.inspected",
            {"shot_id": sh.shot_id, "passed": passed, "score": score, "retried": False, "issues": issues},
        )
        return {
            "target": "keyframe",
            "shot_id": sh.shot_id,
            "passed": passed,
            "score": score,
            "issues": issues,
            "qa_notes": sh.qa_notes,
            "fix_prompt": fix_prompt,
            "observation_zh": obs,
        }


def register_phase_bc_runtime(
    engine: PipelineEngine,
    tools: ToolRegistry,
    image_backends: ImageBackendRegistry,
    vlm_client: VLMClient,
    config: StudioConfig,
) -> PhaseBCRuntime:
    """Register Milestone 3 tools and PHASE_B_ASSETS / PHASE_C_ASSET_QA / PHASE_B_KEYFRAMES handlers."""
    runtime = PhaseBCRuntime(
        store=engine.store,
        resources=engine.resources,
        image_backends=image_backends,
        vlm=vlm_client,
        config=config,
    )

    @tools.tool(
        name="generate_character_assets",
        phase=Phase.PHASE_B,
        description="Generate character anchor images via ComfyUI Qwen2.1-Turbo.",
        input_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "asset_ids": {"type": "array", "items": {"type": "string"}},
                "force": {"type": "boolean"},
            },
            "required": ["project_id"],
        },
    )
    def _tool_gen_chars(
        project_id: str,
        asset_ids: list[str] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        return runtime.generate_character_assets(project_id, asset_ids=asset_ids, force=force)

    @tools.tool(
        name="generate_scene_assets",
        phase=Phase.PHASE_B,
        description="Generate locked empty-scene anchor images via ComfyUI Qwen2.1-Turbo.",
        input_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "asset_ids": {"type": "array", "items": {"type": "string"}},
                "force": {"type": "boolean"},
            },
            "required": ["project_id"],
        },
    )
    def _tool_gen_scenes(
        project_id: str,
        asset_ids: list[str] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        return runtime.generate_scene_assets(project_id, asset_ids=asset_ids, force=force)

    @tools.tool(
        name="generate_prop_assets",
        phase=Phase.PHASE_B,
        description="Generate isolated studio anchor images for recurring plot-important props.",
        input_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "asset_ids": {"type": "array", "items": {"type": "string"}},
                "force": {"type": "boolean"},
            },
            "required": ["project_id"],
        },
    )
    def _tool_gen_props(
        project_id: str,
        asset_ids: list[str] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        return runtime.generate_prop_assets(project_id, asset_ids=asset_ids, force=force)

    @tools.tool(
        name="inspect_visual_asset",
        phase=Phase.PHASE_C,
        description="Inspect generated character, scene, and prop assets using VLM vision.",
        input_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "asset_id": {"type": "string"},
                "pass_score": {"type": "integer"},
            },
            "required": ["project_id"],
        },
    )
    def _tool_inspect(
        project_id: str,
        asset_id: str | None = None,
        pass_score: int | None = None,
    ) -> dict[str, Any]:
        return runtime.inspect_visual_asset(project_id, asset_id=asset_id, pass_score=pass_score)

    @tools.tool(
        name="inspect_shot_keyframe",
        phase=Phase.PHASE_C,
        description="Inspect and score a composed shot keyframe using VLM vision.",
        input_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "shot_id": {"type": "integer"},
            },
            "required": ["project_id", "shot_id"],
        },
    )
    def _tool_inspect_kf(project_id: str, shot_id: int) -> dict[str, Any]:
        return runtime.inspect_shot_keyframe(project_id, shot_id)

    @tools.tool(
        name="compose_shot_keyframe",
        phase=Phase.PHASE_B,
        description="Compose shot keyframe images combining character and scene anchors.",
        input_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "shot_ids": {"type": "array", "items": {"type": "integer"}},
                "force": {"type": "boolean"},
            },
            "required": ["project_id"],
        },
    )
    def _tool_compose_kf(
        project_id: str,
        shot_ids: list[int] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        return runtime.compose_shot_keyframe(project_id, shot_ids=shot_ids, force=force)

    def _handle_phase_b_assets(ctx: StageContext) -> StageOutcome:
        c_res = ctx.invoke_tool(
            "generate_character_assets",
            {"project_id": ctx.project_id},
            thought="Generate character anchor images via ComfyUI.",
        )
        if not c_res.ok:
            raise RuntimeError(c_res.error or "generate_character_assets failed")

        s_res = ctx.invoke_tool(
            "generate_scene_assets",
            {"project_id": ctx.project_id},
            thought="Generate empty scene anchor images via ComfyUI.",
        )
        if not s_res.ok:
            raise RuntimeError(s_res.error or "generate_scene_assets failed")

        p_res = ctx.invoke_tool(
            "generate_prop_assets",
            {"project_id": ctx.project_id},
            thought="Generate isolated prop reference anchor images via ComfyUI.",
        )
        if not p_res.ok:
            raise RuntimeError(p_res.error or "generate_prop_assets failed")

        return StageOutcome(
            status="completed",
            message="Character, scene, and prop assets generated",
            data={"characters": c_res.output, "scenes": s_res.output, "props": p_res.output},
        )

    def _handle_phase_c_asset_qa(ctx: StageContext) -> StageOutcome:
        qa_res = ctx.invoke_tool(
            "inspect_visual_asset",
            {"project_id": ctx.project_id},
            thought="Run VLM vision critic on newly generated character, scene, and prop assets.",
        )
        if not qa_res.ok:
            raise RuntimeError(qa_res.error or "inspect_visual_asset failed")

        out = qa_res.output or {}
        failed_ids = out.get("failed_ids") or []
        retries_used = ctx.state.stage_retries.get(Stage.PHASE_C_ASSET_QA.value, 0)
        if failed_ids and retries_used < engine.max_stage_retries:
            return StageOutcome(
                status="jump",
                next_stage=Stage.PHASE_B_ASSETS,
                message=f"Visual QA failed for {failed_ids}; bouncing back to PHASE_B_ASSETS.",
                data=out,
            )

        # Lock passed assets (and if retries exhausted, keep failed annotations for GATE_ASSETS review)
        bible = ctx.store.load_asset_bible(ctx.project_id)
        if bible is not None:
            for item in (*bible.characters, *bible.scenes, *bible.props):
                if AssetStatus(item.status) == AssetStatus.QA_PASSED:
                    item.status = AssetStatus.LOCKED
            ctx.store.save_asset_bible(ctx.project_id, bible)

        return StageOutcome(
            status="completed",
            message="Asset QA finished",
            data=out,
        )

    def _handle_phase_b_keyframes(ctx: StageContext) -> StageOutcome:
        res = ctx.invoke_tool(
            "compose_shot_keyframe",
            {"project_id": ctx.project_id},
            thought="Compose keyframe fusion images for cut/initial shots.",
        )
        if not res.ok:
            raise RuntimeError(res.error or "compose_shot_keyframe failed")
        return StageOutcome(
            status="completed",
            message="Shot keyframes composed",
            data=res.output or {},
        )

    engine.register_stage(Stage.PHASE_B_ASSETS, _handle_phase_b_assets)
    engine.register_stage(Stage.PHASE_C_ASSET_QA, _handle_phase_c_asset_qa)
    engine.register_stage(Stage.PHASE_B_KEYFRAMES, _handle_phase_b_keyframes)
    return runtime


def run_milestone3_assets_and_keyframes(
    project_id: str,
    *,
    store: ProjectStore,
    resources: ResourceOrchestrator,
    engine: PipelineEngine,
    stop_all_after: bool = True,
    refresh_shots: bool = False,
) -> dict[str, Any]:
    """Execute Milestone 3 stages (PHASE_B_ASSETS -> QA -> KEYFRAMES) safely."""
    try:
        if refresh_shots:
            state = store.load_state(project_id)
            state.completed_stages = [
                s for s in state.completed_stages if Stage(s) != Stage.PHASE_C_SCRIPT_SHOTS
            ]
            store.save_state(state)

        state = engine.run_project(project_id, stop_after_stage=Stage.PHASE_B_KEYFRAMES)
        if state.status not in (ProjectStatus.PAUSED_AT_GATE.value, ProjectStatus.PAUSED_AT_GATE):
            state = store.load_state(project_id)
            if Stage(state.current_stage) == Stage.PHASE_D_RENDER:
                state.status = ProjectStatus.CREATED
                store.save_state(state)

        bible = store.load_asset_bible(project_id)
        sb = store.load_storyboard(project_id)
        return {
            "project_id": project_id,
            "status": state.status,
            "current_stage": state.current_stage,
            "active_gate": state.active_gate,
            "characters": [
                {
                    "asset_id": c.asset_id,
                    "status": c.status,
                    "qa_score": c.qa_score,
                    "image_path": c.image_path,
                }
                for c in (bible.characters if bible else [])
            ],
            "scenes": [
                {
                    "asset_id": s.asset_id,
                    "status": s.status,
                    "qa_score": s.qa_score,
                    "image_path": s.image_path,
                }
                for s in (bible.scenes if bible else [])
            ],
            "keyframes": [
                {"shot_id": sh.shot_id, "status": sh.status, "keyframe_path": sh.keyframe_path}
                for sh in (sb.shots if sb else [])
                if AnchorMode(sh.anchor_mode) == AnchorMode.KEYFRAME
            ],
        }
    finally:
        if stop_all_after:
            resources.shutdown_all()
