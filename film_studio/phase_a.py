"""Milestone 2: Phase A semantic understanding, bounded ReAct planning, bibles, and storyboard splitting."""
from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any

from .engine import PipelineEngine, StageContext, StageOutcome
from .h3_prompt_compiler import (
    compile_h3_ref2va_prompt,
    detect_major_camera_cut,
    sanitize_asset_tags,
    strip_midjourney_flags as _strip_midjourney_flags,
)
from .models import (
    AnchorMode,
    AssetBible,
    AssetStatus,
    AudioAsset,
    AudioMode,
    CharacterAsset,
    DeliveryTarget,
    IntentSpec,
    Phase,
    PictureBinding,
    ProjectState,
    ProjectStatus,
    PropAsset,
    RunMode,
    SceneAsset,
    ShotSpec,
    Stage,
    Storyboard,
    TaskDAG,
    TaskItem,
    WorkflowMode,
    align_h3_frames,
)
from .prompts import (
    BIBLES_SCRIPT_SYSTEM_PROMPT,
    DAG_SYSTEM_PROMPT,
    INTENT_SYSTEM_PROMPT,
    STORYBOARD_SYSTEM_PROMPT,
    build_storyboard_system_prompt,
)
from .react_agent import BoundedReActAgent
from .resources import ResourceOrchestrator
from .store import ProjectStore
from .tools import ToolRegistry
from .vlm_client import VLMClient

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Flat Draft-7 JSON Schemas (safe for llama.cpp strict grammar compilation)
# ---------------------------------------------------------------------------

INTENT_VLM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "genre": {"type": "string"},
        "visual_style": {"type": "string"},
        "aspect_ratio": {
            "type": "string",
            "enum": ["16:9", "9:16", "1:1", "4:3", "3:4"],
        },
        "target_duration_sec": {"type": "number"},
        "default_shot_sec": {"type": "integer"},
        "spoken_dialogue_needed": {"type": "boolean"},
        "language": {"type": "string", "enum": ["en", "zh"]},
        "summary": {"type": "string"},
        "ref_image_notes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ref_index": {"type": "integer"},
                    "ref_role": {
                        "type": "string",
                        "enum": ["character", "scene", "style", "other"],
                    },
                    "visual_description": {"type": "string"},
                    "suggested_role": {"type": "string"},
                },
                "required": ["ref_index", "ref_role", "visual_description", "suggested_role"],
                "additionalProperties": False,
            },
        },
        "clarifying_questions": {
            "type": "array",
            "items": {"type": "string"},
        },
        "clarifying_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "options": {"type": "array", "items": {"type": "string"}},
                    "default_option": {"type": "string"},
                },
                "required": ["question", "options", "default_option"],
                "additionalProperties": False,
            },
        },
        "recommended_defaults_zh": {"type": "string"},
    },
    "required": [
        "title",
        "genre",
        "visual_style",
        "aspect_ratio",
        "target_duration_sec",
        "default_shot_sec",
        "spoken_dialogue_needed",
        "language",
        "summary",
        "ref_image_notes",
        "clarifying_questions",
        "clarifying_items",
        "recommended_defaults_zh",
    ],
    "additionalProperties": False,
}

TASK_DAG_VLM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "story_outline": {"type": "string"},
        "estimated_shots": {"type": "integer"},
        "characters_planned": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string"},
                    "name": {"type": "string"},
                    "role_summary": {"type": "string"},
                    "uses_upload_index": {"type": "integer"},
                },
                "required": ["asset_id", "name", "role_summary", "uses_upload_index"],
                "additionalProperties": False,
            },
        },
        "scenes_planned": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string"},
                    "name": {"type": "string"},
                    "location_summary": {"type": "string"},
                    "lighting_time": {"type": "string"},
                },
                "required": ["asset_id", "name", "location_summary", "lighting_time"],
                "additionalProperties": False,
            },
        },
        "needs_voice_ref": {"type": "boolean"},
        "narrative_beats": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "beat_id": {"type": "string"},
                    "scene_id": {"type": "string"},
                    "summary": {"type": "string"},
                    "duration_sec": {"type": "number"},
                },
                "required": ["beat_id", "scene_id", "summary", "duration_sec"],
                "additionalProperties": False,
            },
        },
    },
    "required": [
        "story_outline",
        "estimated_shots",
        "characters_planned",
        "scenes_planned",
        "needs_voice_ref",
        "narrative_beats",
    ],
    "additionalProperties": False,
}

BIBLES_AND_SCRIPT_VLM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "style_anchor": {"type": "string"},
        "characters": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string"},
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "visual_traits": {"type": "string"},
                    "generation_prompt": {"type": "string"},
                    "uses_upload_index": {"type": "integer"},
                },
                "required": [
                    "asset_id",
                    "name",
                    "description",
                    "visual_traits",
                    "generation_prompt",
                    "uses_upload_index",
                ],
                "additionalProperties": False,
            },
        },
        "scenes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string"},
                    "name": {"type": "string"},
                    "location_desc": {"type": "string"},
                    "lighting_time": {"type": "string"},
                    "spatial_layout": {"type": "string"},
                    "fixed_props": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "generation_prompt": {"type": "string"},
                },
                "required": [
                    "asset_id",
                    "name",
                    "location_desc",
                    "lighting_time",
                    "spatial_layout",
                    "fixed_props",
                    "generation_prompt",
                ],
                "additionalProperties": False,
            },
        },
        "audios": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string"},
                    "name": {"type": "string"},
                    "speaker": {"type": "string"},
                    "notes": {"type": "string"},
                },
                "required": ["asset_id", "name", "speaker", "notes"],
                "additionalProperties": False,
            },
        },
        "props": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string"},
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "owner_or_scene": {"type": "string"},
                    "generation_prompt": {"type": "string"},
                    "uses_upload_index": {"type": "integer"},
                },
                "required": [
                    "asset_id",
                    "name",
                    "description",
                    "owner_or_scene",
                    "generation_prompt",
                    "uses_upload_index",
                ],
                "additionalProperties": False,
            },
        },
        "script_markdown": {"type": "string"},
    },
    "required": ["style_anchor", "characters", "scenes", "props", "audios", "script_markdown"],
    "additionalProperties": False,
}

STORYBOARD_CHUNK_VLM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "chunk_summary_zh": {"type": "string"},
        "carryover_state_zh": {"type": "string"},
        "shots": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "shot_title_zh": {"type": "string"},
                    "scene_id": {"type": "string"},
                    "duration_sec": {"type": "integer"},
                    "characters": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "props": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "anchor_mode": {
                        "type": "string",
                        "enum": ["keyframe", "prev_tail", "ref_only"],
                    },
                    "keyframe_prompt": {"type": "string"},
                    "start_state_zh": {"type": "string"},
                    "action_zh": {"type": "string"},
                    "end_state_zh": {"type": "string"},
                    "dialogue": {"type": "string"},
                    "speaker": {"type": "string"},
                    "audio_mode": {
                        "type": "string",
                        "enum": ["ambient_only", "h3_ref_audio", "tts_guide"],
                    },
                    "camera_and_audio_zh": {"type": "string"},
                    "h3_prompt": {"type": "string"},
                    "soundscape_en": {"type": "string"},
                    "music_en": {"type": "string"},
                },
                "required": [
                    "shot_title_zh",
                    "scene_id",
                    "duration_sec",
                    "characters",
                    "props",
                    "anchor_mode",
                    "keyframe_prompt",
                    "start_state_zh",
                    "action_zh",
                    "end_state_zh",
                    "dialogue",
                    "speaker",
                    "audio_mode",
                    "camera_and_audio_zh",
                    "h3_prompt",
                    "soundscape_en",
                    "music_en",
                ],
                "additionalProperties": False,
            },
        },
    },
    "required": ["chunk_summary_zh", "carryover_state_zh", "shots"],
    "additionalProperties": False,
}

# System prompts are defined in film_studio.prompts and re-exported above.


# ---------------------------------------------------------------------------
# Deterministic Helpers (Chunking, Validation & <Picture i> Compiler)
# ---------------------------------------------------------------------------

def split_script_chunks(script_md: str, max_chars: int = 350) -> list[str]:
    """Split script markdown along section/paragraph/sentence boundaries."""
    cleaned = script_md.replace("\r\n", "\n").strip()
    if not cleaned:
        return []

    sections = [s.strip() for s in re.split(r"\n(?=#{1,4})", cleaned) if s.strip()]
    units: list[str] = []
    for sec in sections:
        if len(sec) <= max_chars:
            units.append(sec)
            continue
        paras = [p.strip() for p in re.split(r"\n{2,}", sec) if p.strip()]
        for para in paras:
            if len(para) <= max_chars:
                units.append(para)
                continue
            parts = re.split(r"(?<=[。！？!?；;\n])", para)
            buf = ""
            for part in parts:
                if not part:
                    continue
                if len(buf) + len(part) <= max_chars:
                    buf += part
                else:
                    if buf:
                        units.append(buf.strip())
                    buf = part
            if buf.strip():
                units.append(buf.strip())

    chunks: list[str] = []
    cur = ""
    for u in units:
        sep = "\n\n" if cur else ""
        if len(cur) + len(sep) + len(u) <= max_chars:
            cur = f"{cur}{sep}{u}"
        else:
            if cur:
                chunks.append(cur)
            cur = u
    if cur:
        chunks.append(cur)
    return chunks


def _sanitize_asset_id(raw_id: str, prefix: str, index: int) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", (raw_id or "").strip().lower()).strip("_")
    if not cleaned:
        return f"{prefix}_{index:02d}"
    return cleaned


def _clean_fixed_props(raw_props: Any) -> list[str]:
    """Filter out hallucinated instruction keys/long prose from SceneAsset.fixed_props."""
    out: list[str] = []
    for item in raw_props or []:
        text = str(item).strip()
        if not text:
            continue
        low = text.lower()
        if any(bad in low for bad in ("generation_prompt", "use_below", "with_suffix", "base_text")):
            continue
        out.append(text)
    return out


def sanitize_character_prompt(prompt: str) -> str:
    """Strip accidentally leaked empty-scene / no-people clauses and MJ flags from character prompts."""
    cleaned = _strip_midjourney_flags(prompt or "")
    cleaned = re.sub(
        r"\b(?:empty\s+scene|no\s+people|no\s+characters?|no\s+humans?|no\s+chairs\s+occupied)\b",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[,;，；]\s*(?:[,;，；]\s*)+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;，；")
    return cleaned


def _ensure_empty_scene_prompt(prompt: str, name: str, location_desc: str, lighting: str, style: str) -> str:
    base = _strip_midjourney_flags(prompt or "")
    if not base:
        parts = [p for p in (style, location_desc, lighting, name) if p]
        base = ", ".join(parts) if parts else f"detailed interior scene of {name}"
    lower = base.lower()
    if "no people" not in lower and "empty scene" not in lower:
        base = f"{base}, empty scene, no people, no characters, architectural background shot"
    return base


def _ensure_prop_isolated_prompt(prompt: str, name: str, description: str, style: str) -> str:
    base = _strip_midjourney_flags(prompt or "")
    if not base:
        parts = [p for p in (style, description, name) if p]
        base = ", ".join(parts) if parts else f"studio product shot of {name}"
    lower = base.lower()
    if "no people" not in lower and "isolated single object" not in lower:
        base = f"{base}, isolated single object on clean neutral studio background, no people, no hands"
    return base


def _build_bible_lock_block(bible: AssetBible, intent: IntentSpec) -> str:
    lines = [
        f"【全片视觉画风锚点】{bible.style_anchor or intent.visual_style or 'cinematic realism'}",
        f"【目标画幅与语言】画幅={intent.aspect_ratio} | h3_prompt语言={'英文' if intent.language == 'en' else '中文'}",
        "",
        "【角色圣经（Character Bible）】",
    ]
    for c in bible.characters:
        lines.append(f"- {c.asset_id} ({c.name}): {c.description}")
    lines += ["", "【场景圣经（Scene Bible — 严禁擅自更改光照时段与空间布局）】"]
    for s in bible.scenes:
        props = "、".join(s.fixed_props) if s.fixed_props else "无特别道具"
        lines.append(
            f"- {s.asset_id} ({s.name}): 地点={s.location_desc} | 光照={s.lighting_time} | 布局={s.spatial_layout} | 固定道具={props}"
        )
    if bible.props:
        lines += ["", "【重要道具圣经（Prop Bible — 跨镜头锁定材质、造型与细节）】"]
        for p in bible.props:
            owner_hint = f"（关联：{p.owner_or_scene}）" if p.owner_or_scene else ""
            lines.append(f"- {p.asset_id} ({p.name}){owner_hint}: {p.description}")
    if bible.audios:
        lines += ["", "【声线资产】"]
        for a in bible.audios:
            lines.append(f"- {a.asset_id} ({a.name}, speaker={a.speaker}): {a.notes}")
    return "\n".join(lines)


def validate_and_repair_storyboard(
    raw_shots: list[dict[str, Any]],
    bible: AssetBible,
    intent: IntentSpec,
    *,
    workflow_mode: WorkflowMode = WorkflowMode.STANDARD,
    max_direct_clip_sec: float = 10.0,
    delivery_target: DeliveryTarget = DeliveryTarget.VIDEO,
) -> Storyboard:
    """Enforce scene locks, per-shot PictureBinding (1..9), anchor modes, and 17k+5 frame alignment."""
    valid_scene_ids = {s.asset_id: s for s in bible.scenes}
    valid_char_ids = {c.asset_id: c for c in bible.characters}
    valid_prop_ids = {p.asset_id: p for p in bible.props}
    char_name_to_id = {c.name.lower(): c.asset_id for c in bible.characters if c.name}
    prop_name_to_id = {p.name.lower(): p.asset_id for p in bible.props if p.name}
    is_direct = workflow_mode == WorkflowMode.H3_DIRECT
    is_ref_workflow = workflow_mode in (WorkflowMode.REF_ONLY, WorkflowMode.H3_DIRECT)
    is_keyframes_delivery = DeliveryTarget(delivery_target) == DeliveryTarget.KEYFRAMES
    max_dur = max(5.0, min(15.0, float(max_direct_clip_sec))) if is_direct else 10.0

    default_scene_id = bible.scenes[0].asset_id if bible.scenes else "scene_01"
    repaired_shots: list[ShotSpec] = []
    prev_scene_id: str | None = None

    for idx, raw in enumerate(raw_shots, 1):
        # 1. Resolve & lock scene_id
        raw_scene = str(raw.get("scene_id") or "").strip()
        if raw_scene in valid_scene_ids:
            scene_id = raw_scene
        else:
            scene_id = prev_scene_id or default_scene_id

        scene_obj = valid_scene_ids.get(scene_id)

        # 2. Resolve appearing characters (deduped, ordered)
        raw_chars = raw.get("characters") or []
        h3_raw = str(raw.get("h3_prompt") or "").strip()
        resolved_chars: list[str] = []
        for ch in raw_chars:
            ch_str = str(ch).strip()
            cid = None
            if ch_str in valid_char_ids:
                cid = ch_str
            elif ch_str.lower() in char_name_to_id:
                cid = char_name_to_id[ch_str.lower()]
            if cid and cid not in resolved_chars:
                resolved_chars.append(cid)

        # Also detect any character ID explicitly referenced in h3_prompt (including adjacent to Chinese text)
        for cid in valid_char_ids:
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(cid)}(?![A-Za-z0-9_])", h3_raw) and cid not in resolved_chars:
                resolved_chars.append(cid)

        # 2b. Resolve appearing plot props (deduped, ordered)
        raw_props = raw.get("props") or []
        kf_raw_str = str(raw.get("keyframe_prompt") or "")
        resolved_props: list[str] = []
        for pr in raw_props:
            pr_str = str(pr).strip()
            pid = None
            if pr_str in valid_prop_ids:
                pid = pr_str
            elif pr_str.lower() in prop_name_to_id:
                pid = prop_name_to_id[pr_str.lower()]
            if pid and pid not in resolved_props:
                resolved_props.append(pid)
        for pid in valid_prop_ids:
            pat = rf"(?<![A-Za-z0-9_]){re.escape(pid)}(?![A-Za-z0-9_])"
            if (re.search(pat, h3_raw) or re.search(pat, kf_raw_str)) and pid not in resolved_props:
                resolved_props.append(pid)

        # 3. Build deterministic per-shot PictureBinding (max 9 slots)
        # Slots 1..k = appearing characters; next = props; final = locked scene anchor.
        # In H3_DIRECT mode, only bind assets that actually carry a visual image/ref.
        bindings: list[PictureBinding] = []
        id_to_slot: dict[str, int] = {}
        slot_num = 1
        for cid in resolved_chars[:7]:  # reserve slots for props & scene anchor
            ch_obj = valid_char_ids[cid]
            if is_direct and not (ch_obj.image_path or ch_obj.source_ref_path):
                continue
            bindings.append(PictureBinding(slot=slot_num, asset_id=cid, role="character"))
            id_to_slot[cid] = slot_num
            slot_num += 1

        for pid in resolved_props:
            if slot_num >= 9:  # keep last slot open for scene_id
                break
            prop_obj = valid_prop_ids[pid]
            if is_direct and not (prop_obj.image_path or prop_obj.source_ref_path):
                continue
            bindings.append(PictureBinding(slot=slot_num, asset_id=pid, role="prop"))
            id_to_slot[pid] = slot_num
            slot_num += 1

        if scene_id in valid_scene_ids and slot_num <= 9:
            has_scene_img = bool(scene_obj and (scene_obj.image_path or scene_obj.source_ref_path))
            if not is_direct or has_scene_img:
                bindings.append(PictureBinding(slot=slot_num, asset_id=scene_id, role="scene"))
                id_to_slot[scene_id] = slot_num

        # 4. Enforce anchor_mode consistency (standard forces keyframe on scene/angle cuts; ref_only & h3_direct skip keyframes)
        raw_anchor = str(raw.get("anchor_mode") or "ref_only").strip()
        try:
            anchor_mode = AnchorMode(raw_anchor)
        except ValueError:
            anchor_mode = AnchorMode.REF_ONLY

        known_id_identity = {cid: cid for cid in valid_char_ids}
        known_id_identity.update({sid: sid for sid in valid_scene_ids})
        known_id_identity.update({pid: pid for pid in valid_prop_ids})

        if is_keyframes_delivery:
            anchor_mode = AnchorMode.KEYFRAME
        elif is_ref_workflow:
            anchor_mode = AnchorMode.REF_ONLY
            keyframe_prompt = ""
        else:
            is_scene_cut = prev_scene_id is None or scene_id != prev_scene_id
            cut_signal_text = " ".join(
                [
                    str(raw.get("shot_title_zh") or ""),
                    str(raw.get("action_zh") or ""),
                    str(raw.get("camera_and_audio_zh") or ""),
                    h3_raw,
                ]
            )
            if is_scene_cut or (anchor_mode == AnchorMode.PREV_TAIL and detect_major_camera_cut(cut_signal_text)):
                anchor_mode = AnchorMode.KEYFRAME

        if anchor_mode == AnchorMode.REF_ONLY:
            keyframe_prompt = ""
        else:
            keyframe_prompt = sanitize_asset_tags(
                str(raw.get("keyframe_prompt") or ""),
                known_id_identity,
                fallback_scene_label=scene_id,
                fallback_char_label=(resolved_chars[0] if resolved_chars else (bible.characters[0].asset_id if bible.characters else "")),
            )
            if anchor_mode == AnchorMode.KEYFRAME and not keyframe_prompt:
                scene_hint = (
                    f"{scene_obj.location_desc}, {scene_obj.lighting_time}"
                    if scene_obj
                    else scene_id
                )
                start_hint = str(raw.get("start_state_zh") or raw.get("action_zh") or "").strip()
                keyframe_prompt = f"{bible.style_anchor or intent.visual_style}, {scene_hint}, {start_hint}".strip(", ")

        # 5. Duration & 17k+5 frame alignment
        try:
            dur = float(raw.get("duration_sec") or intent.default_shot_sec or 5)
        except (TypeError, ValueError):
            dur = 5.0
        dur = max(4.0, min(max_dur, round(dur)))
        aligned = align_h3_frames(dur)

        # 6. Dialogue & AudioMode normalization
        dialogue = str(raw.get("dialogue") or "").strip()
        speaker = str(raw.get("speaker") or "").strip()
        raw_audio_mode = str(raw.get("audio_mode") or "ambient_only").strip()
        try:
            audio_mode = AudioMode(raw_audio_mode)
        except ValueError:
            audio_mode = AudioMode.AMBIENT_ONLY

        audio_asset_id: str | None = None
        if not dialogue:
            audio_mode = AudioMode.AMBIENT_ONLY
        else:
            if bible.audios:
                matched = next(
                    (
                        a
                        for a in bible.audios
                        if speaker and (a.speaker == speaker or a.asset_id == speaker)
                    ),
                    bible.audios[0],
                )
                audio_asset_id = matched.asset_id
                if audio_mode == AudioMode.AMBIENT_ONLY:
                    audio_mode = AudioMode.H3_REF_AUDIO

        # 7. Compile official 6-section MiniMax H3 Ref2VA prompt
        compiled_h3 = compile_h3_ref2va_prompt(
            raw_body=h3_raw,
            bible=bible,
            intent=intent,
            bindings=bindings,
            anchor_mode=anchor_mode,
            soundscape_en=str(raw.get("soundscape_en") or "").strip(),
            music_en=str(raw.get("music_en") or "").strip(),
            dialogue=dialogue,
            speaker=speaker,
            audio_asset_id=audio_asset_id,
            shot_summary_hint=str(raw.get("action_zh") or raw.get("shot_title_zh") or "").strip(),
        )

        repaired_shots.append(
            ShotSpec(
                shot_id=idx,
                shot_title_zh=str(raw.get("shot_title_zh") or f"镜头 {idx}").strip(),
                scene_id=scene_id,
                duration_sec=dur,
                aligned_frames=aligned,
                characters=resolved_chars,
                props=resolved_props,
                picture_bindings=bindings,
                anchor_mode=anchor_mode,
                keyframe_prompt=keyframe_prompt,
                start_state_zh=str(raw.get("start_state_zh") or "").strip(),
                action_zh=str(raw.get("action_zh") or "").strip(),
                end_state_zh=str(raw.get("end_state_zh") or "").strip(),
                dialogue=dialogue,
                speaker=speaker,
                audio_mode=audio_mode,
                audio_asset_id=audio_asset_id,
                camera_and_audio_zh=str(raw.get("camera_and_audio_zh") or "").strip(),
                h3_prompt=compiled_h3,
            )
        )
        prev_scene_id = scene_id

    total_sec = sum(s.duration_sec for s in repaired_shots)
    target_sec = float(intent.target_duration_sec or 0.0)
    if target_sec > 0.0 and total_sec > target_sec * 1.15 and len(repaired_shots) > 1:
        scale = target_sec / total_sec
        rescale_cap = int(round(max_dur)) if is_direct else 8
        for sh in repaired_shots:
            sh.duration_sec = float(max(4, min(rescale_cap, round(sh.duration_sec * scale))))
            sh.aligned_frames = align_h3_frames(sh.duration_sec)
        total_sec = sum(s.duration_sec for s in repaired_shots)

    return Storyboard(
        aspect_ratio=intent.aspect_ratio,
        estimated_total_sec=total_sec,
        shots=repaired_shots,
    )


def render_storyboard_markdown(storyboard: Storyboard, bible: AssetBible) -> str:
    """Render human-readable storyboard table + per-shot H3 prompt breakdown."""
    lines = [
        "# 分镜可执行清单（Storyboard）",
        "",
        f"- 画幅：`{storyboard.aspect_ratio}`",
        f"- 镜头总数：**{len(storyboard.shots)} 镜**（预计总时长 **{storyboard.estimated_total_sec:.0f} 秒**）",
        "",
        "## 资产圣经摘要",
        "",
    ]
    for c in bible.characters:
        lines.append(f"- 角色 `{c.asset_id}`（{c.name}）：{c.description}")
    for s in bible.scenes:
        lines.append(f"- 场景 `{s.asset_id}`（{s.name}）：{s.location_desc}｜{s.lighting_time}")
    for p in bible.props:
        lines.append(f"- 道具 `{p.asset_id}`（{p.name}）：{p.description}")

    lines += [
        "",
        "## 镜头总览",
        "",
        "| 镜号 | 场景 | 接力模式 | 时长 / 帧数 | 标题 | 动作摘要 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for sh in storyboard.shots:
        act = sh.action_zh.replace("\n", " ")
        lines.append(
            f"| #{sh.shot_id} | `{sh.scene_id}` | `{sh.anchor_mode}` | "
            f"{sh.duration_sec:.0f}s / {sh.aligned_frames}f | {sh.shot_title_zh} | {act} |"
        )

    lines += ["", "## 逐镜绑定与 H3 提示词", ""]
    for sh in storyboard.shots:
        binds = ", ".join(f"<Picture {b.slot}>={b.asset_id}({b.role})" for b in sh.picture_bindings) or "无"
        lines += [
            f"### 镜头 #{sh.shot_id}：{sh.shot_title_zh}（{sh.duration_sec:.0f}s / {sh.aligned_frames}f）",
            f"- **场景与接力**：`{sh.scene_id}` · `{sh.anchor_mode}`",
            f"- **参考图绑定**：{binds}",
            f"- **起始状态**：{sh.start_state_zh}",
            f"- **结束状态**：{sh.end_state_zh}",
            f"- **运镜与音频**：{sh.camera_and_audio_zh}（{sh.audio_mode}）",
            f"- **对白**：{sh.dialogue or '（无）'}",
        ]
        if sh.keyframe_prompt:
            lines.append(f"- **首帧图提示词**：`{sh.keyframe_prompt}`")
        lines += ["", "```text", sh.h3_prompt, "```", ""]
    return "\n".join(lines)


def _collect_director_feedback(state: ProjectState, limit: int = 5) -> str:
    """Collect recent explicit director feedback from gate decisions."""
    notes: list[str] = []
    for cp in state.checkpoints:
        fb = (cp.feedback or "").strip()
        if not fb or fb == "Auto-approved in full-auto mode.":
            continue
        gate_val = cp.gate.value if isinstance(cp.gate, Stage) else str(cp.gate)
        notes.append(f"- [{gate_val} | {cp.status}] {fb}")
    if not notes:
        return ""
    return "\n".join(notes[-limit:])


def _format_director_answers(intent: IntentSpec | None) -> str:
    """Format saved director clarifying Q&A selections for downstream VLM prompts."""
    if intent is None:
        return ""
    answers = (intent.constraints or {}).get("director_answers") or []
    lines: list[str] = []
    for item in answers:
        if not isinstance(item, dict):
            continue
        q = str(item.get("question") or "").strip()
        a = str(item.get("answer") or "").strip()
        if q and a:
            lines.append(f"- 问题：{q} → 导演选择：{a}")
    return "\n".join(lines)


def _infer_ref_roles(intent: IntentSpec) -> dict[int, str]:
    """Return 1-based upload index -> normalized role ('character'|'scene'|'style'|'other')."""
    roles: dict[int, str] = {}
    notes = (intent.constraints or {}).get("ref_image_notes") or []
    raw_indices: list[int] = []
    for note in notes:
        if isinstance(note, dict) and note.get("ref_index") is not None:
            try:
                raw_indices.append(int(note.get("ref_index")))
            except (TypeError, ValueError):
                pass
    offset = 1 if 0 in raw_indices else 0

    for note in notes:
        if not isinstance(note, dict):
            continue
        try:
            raw_idx = int(note.get("ref_index"))
        except (TypeError, ValueError):
            continue
        idx = raw_idx + offset
        if idx <= 0:
            continue
        role = str(note.get("ref_role") or "").strip().lower()
        if role not in ("character", "scene", "prop", "style", "other"):
            sugg = str(note.get("suggested_role") or "").lower()
            if any(k in sugg for k in ("scene", "background", "environment", "interior", "场景", "环境", "空镜", "背景")):
                role = "scene"
            elif any(k in sugg for k in ("prop", "object", "item", "weapon", "道具", "物品", "信物", "器物")):
                role = "prop"
            elif any(k in sugg for k in ("style", "palette", "画风", "色调")):
                role = "style"
            elif any(k in sugg for k in ("character", "person", "girl", "woman", "man", "portrait", "角色", "人物", "主角", "模特")):
                role = "character"
            else:
                role = "other"
        roles[idx] = role
    return roles


# ---------------------------------------------------------------------------
# Phase A Tool Implementations & Stage Handlers
# ---------------------------------------------------------------------------

class PhaseARuntime:
    """Encapsulates Phase A & Storyboard tools wired to Store, Resources, and VLMClient."""

    def __init__(
        self,
        *,
        store: ProjectStore,
        resources: ResourceOrchestrator,
        vlm: VLMClient,
        tools: ToolRegistry,
        react_max_steps: int = 6,
    ) -> None:
        self.store = store
        self.resources = resources
        self.vlm = vlm
        self.tools = tools
        self.react_agent = BoundedReActAgent(
            vlm=vlm,
            tools=tools,
            store=store,
            max_steps=react_max_steps,
        )

    def analyze_user_intent(self, project_id: str) -> dict[str, Any]:
        """Analyze user prompt and uploaded reference images into IntentSpec."""
        state = self.store.load_state(project_id)
        refs = self.store.list_uploaded_refs(project_id)
        self.resources.ensure_vlm_phase("vision" if refs else "text")

        ref_list_text = (
            "\n".join(f"- 参考图 {idx}: {p.name}" for idx, p in enumerate(refs, 1))
            if refs
            else "（未上传参考图）"
        )
        director_fb = _collect_director_feedback(state)
        from .director_copilot import build_director_context_block

        mem_ctx = build_director_context_block(
            self.store,
            project_id,
            enabled=self.vlm.config.vlm.enable_director_memory,
        )
        user_text = (
            f"【用户原始需求】\n{state.user_prompt}\n\n"
            f"【已上传参考图列表】\n{ref_list_text}\n"
        )
        if mem_ctx:
            user_text += f"\n{mem_ctx}\n"
        if director_fb:
            user_text += f"\n【导演补充反馈（必须优先采纳）】\n{director_fb}\n"
        user_text += "\n请分析用户意图与参考图内容，产出结构化的 IntentSpec JSON。"
        raw = self.vlm.chat_json(
            system_prompt=INTENT_SYSTEM_PROMPT,
            user_text=user_text,
            schema_name="intent_spec_result",
            json_schema=INTENT_VLM_SCHEMA,
            image_paths=refs or None,
            temperature=0.35,
            max_tokens=1600,
        )

        try:
            dur = float(raw.get("target_duration_sec") or 20.0)
        except (TypeError, ValueError):
            dur = 20.0
        dur = max(5.0, min(300.0, dur))

        try:
            shot_sec = int(raw.get("default_shot_sec") or 5)
        except (TypeError, ValueError):
            shot_sec = 5
        shot_sec = max(4, min(10, shot_sec))

        clarifying_items: list[dict[str, Any]] = []
        for raw_item in (raw.get("clarifying_items") or [])[:3]:
            if not isinstance(raw_item, dict):
                continue
            q_txt = str(raw_item.get("question") or "").strip()
            if not q_txt:
                continue
            opts = [str(o).strip() for o in (raw_item.get("options") or []) if str(o).strip()][:4]
            def_opt = str(raw_item.get("default_option") or (opts[0] if opts else "")).strip()
            clarifying_items.append({"question": q_txt, "options": opts, "default_option": def_opt})

        clarifying_qs = [
            str(q).strip() for q in (raw.get("clarifying_questions") or []) if str(q).strip()
        ][:3]
        if not clarifying_qs and clarifying_items:
            clarifying_qs = [it["question"] for it in clarifying_items]

        intent = IntentSpec(
            title=str(raw.get("title") or state.title).strip() or state.title,
            genre=str(raw.get("genre") or "").strip(),
            visual_style=str(raw.get("visual_style") or "").strip(),
            aspect_ratio=str(raw.get("aspect_ratio") or "16:9").strip(),
            target_duration_sec=dur,
            default_shot_sec=float(shot_sec),
            spoken_dialogue_needed=bool(raw.get("spoken_dialogue_needed", False)),
            language=str(raw.get("language") or "en").strip(),
            summary=str(raw.get("summary") or state.user_prompt).strip(),
            clarifying_questions=clarifying_qs,
            uploaded_ref_paths=[str(p) for p in refs],
            constraints={
                "ref_image_notes": raw.get("ref_image_notes") or [],
                "clarifying_items": clarifying_items,
                "recommended_defaults_zh": str(raw.get("recommended_defaults_zh") or "").strip(),
            },
        )
        self.store.save_intent(project_id, intent)
        if intent.title:
            state = self.store.load_state(project_id)
            state.title = intent.title
            self.store.save_state(state)

        self.store.record_event(
            project_id,
            "intent.analyzed",
            {
                "title": intent.title,
                "aspect_ratio": intent.aspect_ratio,
                "target_duration_sec": intent.target_duration_sec,
                "uploaded_refs": len(refs),
            },
        )
        return {
            "title": intent.title,
            "aspect_ratio": intent.aspect_ratio,
            "target_duration_sec": intent.target_duration_sec,
            "clarifying_questions": intent.clarifying_questions,
        }

    def plan_production_tasks(self, project_id: str, focus_notes: str = "") -> dict[str, Any]:
        """Plan TaskDAG from IntentSpec."""
        state = self.store.load_state(project_id)
        intent = self.store.load_intent(project_id)
        if intent is None:
            raise ValueError("intent_spec.json does not exist yet; run analyze_user_intent first.")

        self.resources.ensure_vlm_phase("text")
        director_fb = _collect_director_feedback(state)
        director_ans = _format_director_answers(intent)
        from .director_copilot import build_director_context_block

        mem_ctx = build_director_context_block(
            self.store,
            project_id,
            enabled=self.vlm.config.vlm.enable_director_memory,
        )
        user_text = (
            f"【用户原始需求】{state.user_prompt}\n"
            f"【已确认规格 IntentSpec】\n{intent.model_dump_json(indent=2)}\n"
        )
        if mem_ctx:
            user_text += f"\n{mem_ctx}\n"
        if director_ans:
            user_text += f"\n【导演对追问的明确选择（必须严格遵守）】\n{director_ans}\n"
        if director_fb:
            user_text += f"\n【导演补充反馈（必须落实）】\n{director_fb}\n"
        if focus_notes:
            user_text += f"\n【导演补充要求】{focus_notes}\n"
        user_text += "\n请输出制作任务规划 TaskDAG JSON。"

        raw = self.vlm.chat_json(
            system_prompt=DAG_SYSTEM_PROMPT,
            user_text=user_text,
            schema_name="task_dag_result",
            json_schema=TASK_DAG_VLM_SCHEMA,
            temperature=0.4,
            max_tokens=1800,
        )

        tasks: list[TaskItem] = []
        char_ids: list[str] = []
        for idx, ch in enumerate(raw.get("characters_planned") or [], 1):
            cid = _sanitize_asset_id(str(ch.get("asset_id") or ""), "char", idx)
            char_ids.append(cid)
            tasks.append(
                TaskItem(
                    task_id=f"asset_{cid}",
                    kind="character",
                    description=f"{ch.get('name', cid)}: {ch.get('role_summary', '')}",
                    metadata={"asset_id": cid, "uses_upload_index": int(ch.get("uses_upload_index") or 0)},
                )
            )

        scene_ids: list[str] = []
        for idx, sc in enumerate(raw.get("scenes_planned") or [], 1):
            sid = _sanitize_asset_id(str(sc.get("asset_id") or ""), "scene", idx)
            scene_ids.append(sid)
            tasks.append(
                TaskItem(
                    task_id=f"asset_{sid}",
                    kind="scene",
                    description=f"{sc.get('name', sid)}: {sc.get('location_summary', '')} ({sc.get('lighting_time', '')})",
                    metadata={"asset_id": sid, "lighting_time": sc.get("lighting_time", "")},
                )
            )

        if raw.get("needs_voice_ref") or intent.spoken_dialogue_needed:
            tasks.append(
                TaskItem(
                    task_id="asset_audio_01",
                    kind="audio",
                    description="Primary speaker voice profile",
                    metadata={"asset_id": "audio_01"},
                )
            )

        asset_deps = [t.task_id for t in tasks]
        tasks.append(
            TaskItem(
                task_id="write_script",
                kind="script",
                description="Write CharacterBible, SceneBible, and script.md",
                dependencies=asset_deps,
            )
        )

        for idx, beat in enumerate(raw.get("narrative_beats") or [], 1):
            bid = _sanitize_asset_id(str(beat.get("beat_id") or ""), "beat", idx)
            tasks.append(
                TaskItem(
                    task_id=bid,
                    kind="shot_group",
                    description=str(beat.get("summary") or ""),
                    dependencies=["write_script"],
                    metadata={
                        "scene_id": str(beat.get("scene_id") or (scene_ids[0] if scene_ids else "scene_01")),
                        "duration_sec": float(beat.get("duration_sec") or intent.default_shot_sec),
                    },
                )
            )

        est_shots = int(raw.get("estimated_shots") or max(1, round(intent.target_duration_sec / max(4.0, intent.default_shot_sec))))
        dag = TaskDAG(
            story_outline=str(raw.get("story_outline") or "").strip(),
            estimated_shots=max(1, est_shots),
            tasks=tasks,
        )
        self.store.save_task_dag(project_id, dag)
        self.store.record_event(
            project_id,
            "task_dag.planned",
            {"estimated_shots": dag.estimated_shots, "tasks": len(dag.tasks)},
        )
        return {
            "estimated_shots": dag.estimated_shots,
            "characters": char_ids,
            "scenes": scene_ids,
            "task_count": len(dag.tasks),
        }

    def write_script_and_bibles(self, project_id: str, revision_notes: str = "") -> dict[str, Any]:
        """Generate CharacterBible, SceneBible, and script.md."""
        state = self.store.load_state(project_id)
        intent = self.store.load_intent(project_id)
        dag = self.store.load_task_dag(project_id)
        if intent is None:
            raise ValueError("intent_spec.json missing.")
        refs = self.store.list_uploaded_refs(project_id)
        self.resources.ensure_vlm_phase("vision" if refs else "text")

        ref_note = (
            "\n".join(f"- 上传参考图 {idx}: {p.name}" for idx, p in enumerate(refs, 1))
            if refs
            else "（无上传参考图）"
        )
        dag_summary = dag.model_dump_json(indent=2) if dag else "（无前置 TaskDAG）"
        director_fb = _collect_director_feedback(state)
        director_ans = _format_director_answers(intent)
        from .director_copilot import build_director_context_block

        mem_ctx = build_director_context_block(
            self.store,
            project_id,
            enabled=self.vlm.config.vlm.enable_director_memory,
        )
        user_text = (
            f"【用户原始需求】{state.user_prompt}\n"
            f"【确认规格 IntentSpec】\n{intent.model_dump_json(indent=2)}\n\n"
            f"【任务规划 TaskDAG】\n{dag_summary}\n\n"
            f"【上传参考图】\n{ref_note}\n"
        )
        if mem_ctx:
            user_text += f"\n{mem_ctx}\n"
        if director_ans:
            user_text += f"\n【导演对追问的明确选择（必须严格遵守）】\n{director_ans}\n"
        if director_fb:
            user_text += f"\n【导演补充反馈（必须落实）】\n{director_fb}\n"
        if revision_notes:
            user_text += f"\n【修改意见】{revision_notes}\n"
        user_text += "\n请生成角色圣经、场景圣经与完整分段剧本 JSON。"

        raw = self.vlm.chat_json(
            system_prompt=BIBLES_SCRIPT_SYSTEM_PROMPT,
            user_text=user_text,
            schema_name="bibles_and_script_result",
            json_schema=BIBLES_AND_SCRIPT_VLM_SCHEMA,
            image_paths=refs or None,
            temperature=0.45,
            max_tokens=2800,
        )

        style_anchor = str(raw.get("style_anchor") or intent.visual_style or "cinematic warm realism").strip()
        ref_roles = _infer_ref_roles(intent)

        # Normalize characters
        chars: list[CharacterAsset] = []
        seen_char_ids: set[str] = set()
        for idx, rc in enumerate(raw.get("characters") or [], 1):
            cid = _sanitize_asset_id(str(rc.get("asset_id") or ""), "char", idx)
            while cid in seen_char_ids:
                cid = f"{cid}_{idx:02d}"
            seen_char_ids.add(cid)

            up_idx = int(rc.get("uses_upload_index") or 0)
            src_ref: str | None = None
            if 1 <= up_idx <= len(refs) and ref_roles.get(up_idx) not in ("scene", "style"):
                src_ref = str(refs[up_idx - 1])

            desc = str(rc.get("description") or "").strip()
            traits = str(rc.get("visual_traits") or "").strip()
            full_desc = f"{desc}; {traits}".strip("; ") if traits and traits not in desc else desc
            gen_prompt = sanitize_character_prompt(
                str(rc.get("generation_prompt") or "").strip() or f"{style_anchor}, {full_desc}"
            )
            if not gen_prompt:
                gen_prompt = f"{style_anchor}, {full_desc or cid}"

            chars.append(
                CharacterAsset(
                    asset_id=cid,
                    name=str(rc.get("name") or cid).strip(),
                    description=full_desc or str(rc.get("name") or cid),
                    generation_prompt=gen_prompt,
                    source_ref_path=src_ref,
                    status=AssetStatus.PENDING,
                )
            )

        char_ref_indices = [
            i for i in range(1, len(refs) + 1)
            if ref_roles.get(i) == "character" or (not ref_roles and i == 1)
        ]
        if char_ref_indices and chars and not any(c.source_ref_path for c in chars):
            chars[0].source_ref_path = str(refs[char_ref_indices[0] - 1])
        elif char_ref_indices and not chars:
            chars.append(
                CharacterAsset(
                    asset_id="char_01",
                    name="Protagonist",
                    description="Main character matching uploaded reference image",
                    generation_prompt=f"{style_anchor}, portrait of main character matching reference",
                    source_ref_path=str(refs[char_ref_indices[0] - 1]),
                    status=AssetStatus.PENDING,
                )
            )

        # Normalize scenes (always at least 1 locked empty scene)
        scenes: list[SceneAsset] = []
        seen_scene_ids: set[str] = set()
        for idx, rs in enumerate(raw.get("scenes") or [], 1):
            sid = _sanitize_asset_id(str(rs.get("asset_id") or ""), "scene", idx)
            while sid in seen_scene_ids:
                sid = f"{sid}_{idx:02d}"
            seen_scene_ids.add(sid)

            loc = str(rs.get("location_desc") or rs.get("name") or "Indoor setting").strip()
            light = str(rs.get("lighting_time") or "warm natural daylight").strip()
            layout = str(rs.get("spatial_layout") or "").strip()
            props = _clean_fixed_props(rs.get("fixed_props") or [])
            gen_prompt = _ensure_empty_scene_prompt(
                str(rs.get("generation_prompt") or ""),
                str(rs.get("name") or sid),
                loc,
                light,
                style_anchor,
            )
            scenes.append(
                SceneAsset(
                    asset_id=sid,
                    name=str(rs.get("name") or sid).strip(),
                    location_desc=loc,
                    lighting_time=light,
                    spatial_layout=layout,
                    fixed_props=props,
                    generation_prompt=gen_prompt,
                    status=AssetStatus.PENDING,
                )
            )

        if not scenes:
            scenes.append(
                SceneAsset(
                    asset_id="scene_01",
                    name="Main Scene",
                    location_desc=intent.summary or state.user_prompt,
                    lighting_time="warm cinematic lighting",
                    spatial_layout="balanced foreground and background",
                    fixed_props=[],
                    generation_prompt=_ensure_empty_scene_prompt(
                        "", "Main Scene", intent.summary or state.user_prompt, "warm cinematic lighting", style_anchor
                    ),
                    status=AssetStatus.PENDING,
                )
            )

        scene_ref_indices = [i for i in range(1, len(refs) + 1) if ref_roles.get(i) == "scene"]
        for sc_obj, ref_idx in zip(scenes, scene_ref_indices):
            sc_obj.source_ref_path = str(refs[ref_idx - 1])

        # Normalize plot props (0..4 items)
        props: list[PropAsset] = []
        seen_prop_ids: set[str] = set()
        for idx, rp in enumerate((raw.get("props") or [])[:4], 1):
            pid = _sanitize_asset_id(str(rp.get("asset_id") or ""), "prop", idx)
            while pid in seen_prop_ids:
                pid = f"{pid}_{idx:02d}"
            seen_prop_ids.add(pid)
            pname = str(rp.get("name") or pid).strip()
            pdesc = str(rp.get("description") or pname).strip()
            owner_or_scene = str(rp.get("owner_or_scene") or "").strip()
            up_idx = int(rp.get("uses_upload_index") or 0)
            src_ref: str | None = None
            if 1 <= up_idx <= len(refs) and ref_roles.get(up_idx) not in ("character", "scene", "style"):
                src_ref = str(refs[up_idx - 1])
            gen_prompt = _ensure_prop_isolated_prompt(
                str(rp.get("generation_prompt") or ""),
                pname,
                pdesc,
                style_anchor,
            )
            props.append(
                PropAsset(
                    asset_id=pid,
                    name=pname,
                    description=pdesc,
                    owner_or_scene=owner_or_scene,
                    generation_prompt=gen_prompt,
                    source_ref_path=src_ref,
                    status=AssetStatus.PENDING,
                )
            )

        prop_ref_indices = [i for i in range(1, len(refs) + 1) if ref_roles.get(i) == "prop"]
        if prop_ref_indices and props and not any(p.source_ref_path for p in props):
            props[0].source_ref_path = str(refs[prop_ref_indices[0] - 1])
        elif prop_ref_indices and not props:
            props.append(
                PropAsset(
                    asset_id="prop_01",
                    name="Key Prop",
                    description="Key story prop matching uploaded reference image",
                    generation_prompt=f"{style_anchor}, key story prop matching reference, isolated single object on clean neutral studio background, no people, no hands",
                    source_ref_path=str(refs[prop_ref_indices[0] - 1]),
                    status=AssetStatus.PENDING,
                )
            )

        audios: list[AudioAsset] = []
        for idx, ra in enumerate(raw.get("audios") or [], 1):
            aid = _sanitize_asset_id(str(ra.get("asset_id") or ""), "audio", idx)
            audios.append(
                AudioAsset(
                    asset_id=aid,
                    name=str(ra.get("name") or aid).strip(),
                    speaker=str(ra.get("speaker") or "").strip(),
                    notes=str(ra.get("notes") or "").strip(),
                    status=AssetStatus.PENDING,
                )
            )

        bible = AssetBible(
            characters=chars,
            scenes=scenes,
            props=props,
            audios=audios,
            style_anchor=style_anchor,
        )
        script_md = str(raw.get("script_markdown") or "").strip()
        if not script_md:
            script_md = f"# {intent.title}\n\n## Scene 1 [{scenes[0].asset_id}]\n{dag.story_outline if dag else intent.summary}\n"

        self.store.save_asset_bible(project_id, bible)
        self.store.save_script(project_id, script_md)
        self.store.record_event(
            project_id,
            "bibles_and_script.written",
            {
                "characters": [c.asset_id for c in chars],
                "scenes": [s.asset_id for s in scenes],
                "props": [p.asset_id for p in props],
                "script_chars": len(script_md),
            },
        )
        return {
            "characters": [c.asset_id for c in chars],
            "scenes": [s.asset_id for s in scenes],
            "script_chars": len(script_md),
        }

    def split_storyboard_shots(self, project_id: str, max_chunk_chars: int = 350) -> dict[str, Any]:
        """Split script.md into locked, frame-aligned shots.json and storyboard.md."""
        state = self.store.load_state(project_id)
        intent = self.store.load_intent(project_id)
        bible = self.store.load_asset_bible(project_id)
        script_md = self.store.load_script(project_id)
        if intent is None or bible is None or not script_md:
            raise ValueError("intent_spec.json, asset_bible.json, and script.md are all required before splitting shots.")

        director_fb = _collect_director_feedback(state)

        anchor_images: list[Path] = []
        for asset in (*bible.characters, *bible.scenes):
            candidate = getattr(asset, "image_path", None) or getattr(asset, "source_ref_path", None)
            if candidate:
                p = Path(candidate)
                if p.is_file() and p not in anchor_images:
                    anchor_images.append(p)
        anchor_images = anchor_images[:4]

        self.resources.ensure_vlm_phase("vision" if anchor_images else "text")

        lock_block = _build_bible_lock_block(bible, intent)
        wf_mode = WorkflowMode(state.workflow_mode)
        delivery_target = DeliveryTarget(state.delivery_target)
        max_direct = max(5.0, min(15.0, float(getattr(self.vlm.config.vlm, "max_direct_clip_sec", 10.0) or 10.0)))
        if wf_mode == WorkflowMode.H3_DIRECT:
            clip_count = max(1, math.ceil(float(intent.target_duration_sec or 5.0) / max_direct))
            target_shot_sec = max(
                4,
                min(int(round(max_direct)), int(round(float(intent.target_duration_sec or 5.0) / clip_count))),
            )
            target_total_shots = clip_count
            chunks = (
                [script_md]
                if clip_count <= 3
                else (split_script_chunks(script_md, max_chars=max(max_chunk_chars, 500)) or [script_md])
            )
        else:
            target_shot_sec = max(4, min(10, int(round(intent.default_shot_sec or 5))))
            target_total_shots = max(1, round(intent.target_duration_sec / target_shot_sec))
            eff_chunk_chars = (
                max(max_chunk_chars, 1200)
                if target_total_shots <= 5
                else max(max_chunk_chars, (len(script_md) // max(1, target_total_shots)) + 80)
            )

            chunks = split_script_chunks(script_md, max_chars=eff_chunk_chars)
            if not chunks:
                chunks = [script_md]

        raw_shots: list[dict[str, Any]] = []
        carryover = "故事开场，暂无前置画面。"
        accumulated_sec = 0.0

        for idx, chunk in enumerate(chunks, 1):
            if idx > 1 and accumulated_sec >= intent.target_duration_sec and len(raw_shots) >= target_total_shots:
                break
            remaining_sec = max(float(target_shot_sec), intent.target_duration_sec - accumulated_sec)
            remaining_shots = max(1, target_total_shots - len(raw_shots))
            est_chunk_shots = (
                max(1, round(remaining_shots / max(1, (len(chunks) - idx + 1))))
                if wf_mode == WorkflowMode.H3_DIRECT
                else max(
                    1,
                    min(remaining_shots, round(remaining_sec / max(1, (len(chunks) - idx + 1)) / target_shot_sec)),
                )
            )
            lang_hint = (
                "h3_prompt 必须用自然、具象、无空洞形容词的英文书写（约 60~120 词），使用 <char_01>/<scene_01> 语义 ID；"
                "若有对白请保持原语种放进 <d>[Chinese] ...</d> 或 <d>[English] ...</d>；并填写英文 soundscape_en 与 music_en（无配乐填 N/A）。"
            )
            mode_instruction = ""
            if delivery_target == DeliveryTarget.KEYFRAMES:
                mode_instruction = (
                    "- 【分镜画册模式（仅出分镜图）】请为每一镜都填写静态起势构图的 `keyframe_prompt`（含环境位置、人物姿势、表情视线与景别机位），系统将为全部镜头渲染高清分镜图。\n"
                )
            elif wf_mode == WorkflowMode.H3_DIRECT:
                mode_instruction = (
                    f"- 【H3 极速直出模式】所有片段的 anchor_mode 必须一律设为 \"ref_only\"，keyframe_prompt 留空 \"\"（跳过首帧融合与接力）。\n"
                    f"- 请将总时长 {intent.target_duration_sec:.0f}s 打包拆为 {target_total_shots} 个 H3 直出视频段（每段约 {target_shot_sec} 秒，上限 {int(round(max_direct))} 秒）；\n"
                    "- 若同一段视频内需要切换景别/机位，请在英文 h3_prompt 中按官方 Ref2VA 多镜时间戳语法书写：例如 `[Shot 1] ...` 换行 `[Shot 2] At 00:04.000, the camera cuts to ...`。\n"
                )
            elif wf_mode == WorkflowMode.REF_ONLY:
                mode_instruction = (
                    "- 【纯 Ref2V 免首帧模式】本片全部镜头均直接由 MiniMax H3 参考图生成，所有镜头的 anchor_mode 必须设为 \"ref_only\"，keyframe_prompt 留空 \"\"（不使用 keyframe 或 prev_tail）。\n"
                )

            fb_parts: list[str] = []
            from .director_copilot import build_director_context_block

            mem_ctx = build_director_context_block(
                self.store,
                project_id,
                enabled=self.vlm.config.vlm.enable_director_memory,
            )
            if mem_ctx:
                fb_parts.append(mem_ctx)
            director_ans = _format_director_answers(intent)
            if director_ans:
                fb_parts.append(f"【导演对追问的明确选择（必须严格遵守）】\n{director_ans}")
            if director_fb:
                fb_parts.append(f"【导演补充反馈（必须落实）】\n{director_fb}")
            fb_block = ("\n" + "\n\n".join(fb_parts) + "\n") if fb_parts else ""
            user_text = (
                f"{lock_block}\n\n"
                f"{fb_block}"
                f"【上一幕结尾状态（必须自然衔接）】\n{carryover}\n\n"
                f"【本段拆镜要求（第 {idx}/{len(chunks)} 段）】\n"
                f"- 全片总预算约 {intent.target_duration_sec:.0f} 秒（约 {target_total_shots} 镜），本段建议拆出约 {est_chunk_shots} 镜，每镜约 {target_shot_sec} 秒。\n"
                f"{mode_instruction}"
                f"- 严禁编造圣经之外的场景或人物；scene_id 必须填上述场景圣经中的 ID（如 {bible.scenes[0].asset_id}）。\n"
                f"- {lang_hint}\n\n"
                f"【本段剧本内容】\n{chunk}"
            )
            prompt_wf = WorkflowMode.STANDARD if delivery_target == DeliveryTarget.KEYFRAMES else wf_mode
            parsed = self.vlm.chat_json(
                system_prompt=build_storyboard_system_prompt(prompt_wf, max_direct_clip_sec=max_direct),
                user_text=user_text,
                schema_name="storyboard_chunk_result",
                json_schema=STORYBOARD_CHUNK_VLM_SCHEMA,
                image_paths=anchor_images if idx == 1 and anchor_images else None,
                temperature=0.3,
                max_tokens=3600,
            )
            carryover = str(parsed.get("carryover_state_zh") or carryover).strip()
            chunk_shots = parsed.get("shots") or []
            for s in chunk_shots:
                raw_shots.append(s)
                try:
                    accumulated_sec += float(s.get("duration_sec") or target_shot_sec)
                except (TypeError, ValueError):
                    accumulated_sec += target_shot_sec

        storyboard = validate_and_repair_storyboard(
            raw_shots,
            bible,
            intent,
            workflow_mode=wf_mode,
            max_direct_clip_sec=max_direct,
            delivery_target=delivery_target,
        )
        self.store.save_storyboard(project_id, storyboard)
        md_text = render_storyboard_markdown(storyboard, bible)
        self.store.save_storyboard_markdown(project_id, md_text)

        self.store.record_event(
            project_id,
            "storyboard.split",
            {
                "total_shots": len(storyboard.shots),
                "estimated_total_sec": storyboard.estimated_total_sec,
            },
        )
        return {
            "total_shots": len(storyboard.shots),
            "estimated_total_sec": storyboard.estimated_total_sec,
        }


def register_phase_a_runtime(
    engine: PipelineEngine,
    tools: ToolRegistry,
    vlm_client: VLMClient,
    *,
    react_max_steps: int = 6,
) -> PhaseARuntime:
    """Register Milestone 2 tools and stage handlers onto PipelineEngine and ToolRegistry."""
    runtime = PhaseARuntime(
        store=engine.store,
        resources=engine.resources,
        vlm=vlm_client,
        tools=tools,
        react_max_steps=react_max_steps,
    )

    @tools.tool(
        name="analyze_user_intent",
        phase=Phase.PHASE_A,
        description="Analyze user prompt and uploaded reference images into IntentSpec.",
        input_schema={
            "type": "object",
            "properties": {"project_id": {"type": "string"}},
            "required": ["project_id"],
        },
    )
    def _tool_analyze(project_id: str) -> dict[str, Any]:
        return runtime.analyze_user_intent(project_id)

    @tools.tool(
        name="plan_production_tasks",
        phase=Phase.PHASE_A,
        description="Plan TaskDAG (characters, scenes, beats) from IntentSpec.",
        input_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "focus_notes": {"type": "string"},
            },
            "required": ["project_id"],
        },
    )
    def _tool_plan(project_id: str, focus_notes: str = "") -> dict[str, Any]:
        return runtime.plan_production_tasks(project_id, focus_notes=focus_notes)

    @tools.tool(
        name="write_script_and_bibles",
        phase=Phase.PHASE_A,
        description="Write CharacterBible, SceneBible (empty scene locks), and script.md.",
        input_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "revision_notes": {"type": "string"},
            },
            "required": ["project_id"],
        },
    )
    def _tool_bibles(project_id: str, revision_notes: str = "") -> dict[str, Any]:
        return runtime.write_script_and_bibles(project_id, revision_notes=revision_notes)

    @tools.tool(
        name="split_storyboard_shots",
        phase=Phase.PHASE_C,
        description="Split script.md into scene-locked shots.json and storyboard.md.",
        input_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "max_chunk_chars": {"type": "integer"},
            },
            "required": ["project_id"],
        },
    )
    def _tool_split(project_id: str, max_chunk_chars: int = 350) -> dict[str, Any]:
        return runtime.split_storyboard_shots(project_id, max_chunk_chars=max_chunk_chars)

    def _handle_phase_a_intent(ctx: StageContext) -> StageOutcome:
        res = ctx.invoke_tool(
            "analyze_user_intent",
            {"project_id": ctx.project_id},
            thought="Clarify user prompt and inspect any uploaded reference images.",
        )
        if not res.ok:
            raise RuntimeError(res.error or "analyze_user_intent failed")
        return StageOutcome(status="completed", message="IntentSpec generated", data=res.output or {})

    def _handle_phase_a_plan(ctx: StageContext) -> StageOutcome:
        refs = ctx.store.list_uploaded_refs(ctx.project_id)
        ctx.resources.ensure_vlm_phase("vision" if refs else "text")
        intent = ctx.store.load_intent(ctx.project_id)

        # Streamlined 1-hop planning for short films (<= 25s) reduces small-model drift across multiple hops.
        if runtime.vlm.config.vlm.short_film_direct_plan and intent is not None and intent.target_duration_sec <= 25.0:
            res = ctx.invoke_tool(
                "write_script_and_bibles",
                {"project_id": ctx.project_id},
                thought="Direct 1-hop bible & script generation for short film.",
            )
            if not res.ok:
                raise RuntimeError(res.error or "write_script_and_bibles failed")

            if ctx.store.load_task_dag(ctx.project_id) is None:
                bible = ctx.store.load_asset_bible(ctx.project_id)
                synth_tasks: list[TaskItem] = []
                asset_deps: list[str] = []
                if bible is not None:
                    for ch in bible.characters:
                        tid = f"asset_{ch.asset_id}"
                        asset_deps.append(tid)
                        synth_tasks.append(
                            TaskItem(
                                task_id=tid,
                                kind="character",
                                description=f"{ch.name}: {ch.description}",
                                metadata={"asset_id": ch.asset_id},
                            )
                        )
                    for sc in bible.scenes:
                        tid = f"asset_{sc.asset_id}"
                        asset_deps.append(tid)
                        synth_tasks.append(
                            TaskItem(
                                task_id=tid,
                                kind="scene",
                                description=f"{sc.name}: {sc.location_desc} ({sc.lighting_time})",
                                metadata={"asset_id": sc.asset_id, "lighting_time": sc.lighting_time},
                            )
                        )
                synth_tasks.append(
                    TaskItem(
                        task_id="write_script",
                        kind="script",
                        description="Direct short-film CharacterBible, SceneBible, and script.md",
                        dependencies=asset_deps,
                    )
                )
                shot_sec = max(4.0, float(intent.default_shot_sec or 5.0))
                est_shots = max(1, round(intent.target_duration_sec / shot_sec))
                ctx.store.save_task_dag(
                    ctx.project_id,
                    TaskDAG(
                        story_outline=intent.summary or ctx.state.user_prompt,
                        estimated_shots=est_shots,
                        tasks=synth_tasks,
                    ),
                )

            return StageOutcome(
                status="completed",
                message="Direct short-film plan & script ready.",
                data={"direct_short_plan": True, **(res.output or {})},
            )

        def _digest() -> str:
            intent = ctx.store.load_intent(ctx.project_id)
            dag = ctx.store.load_task_dag(ctx.project_id)
            bible = ctx.store.load_asset_bible(ctx.project_id)
            script = ctx.store.load_script(ctx.project_id)
            return (
                f"用户需求: {ctx.state.user_prompt}\n"
                f"IntentSpec就绪: {intent is not None} "
                f"({intent.title if intent else ''}, {intent.target_duration_sec if intent else 0}s)\n"
                f"TaskDAG就绪: {dag is not None}\n"
                f"AssetBible就绪: {bible is not None}\n"
                f"script.md就绪: {bool(script)}"
            )

        def _satisfied() -> tuple[bool, str]:
            missing = []
            if ctx.store.load_task_dag(ctx.project_id) is None:
                missing.append("task_dag.json (需调用 plan_production_tasks)")
            if ctx.store.load_asset_bible(ctx.project_id) is None:
                missing.append("asset_bible.json (需调用 write_script_and_bibles)")
            if not ctx.store.load_script(ctx.project_id):
                missing.append("script.md (需调用 write_script_and_bibles)")
            if missing:
                return False, "; ".join(missing)
            return True, "TaskDAG, AssetBible, and script.md are all ready."

        res = runtime.react_agent.run(
            project_id=ctx.project_id,
            phase=Phase.PHASE_A,
            stage=Stage.PHASE_A_PLAN,
            goal="先调用 plan_production_tasks 生成 TaskDAG，再调用 write_script_and_bibles 生成角色/场景圣经与剧本 script.md，完成后选择 finish。",
            allowed_tool_names=["plan_production_tasks", "write_script_and_bibles"],
            state_digest_fn=_digest,
            is_goal_satisfied_fn=_satisfied,
            image_paths=refs or None,
        )
        if not res.completed:
            raise RuntimeError(f"BoundedReActAgent did not complete PHASE_A_PLAN: {res.summary}")
        return StageOutcome(
            status="completed",
            message=res.summary,
            data={"react_steps": len(res.steps)},
        )

    def _handle_phase_c_script_shots(ctx: StageContext) -> StageOutcome:
        res = ctx.invoke_tool(
            "split_storyboard_shots",
            {"project_id": ctx.project_id},
            thought="Split script.md into locked storyboard shots bound to AssetBible.",
        )
        if not res.ok:
            raise RuntimeError(res.error or "split_storyboard_shots failed")
        return StageOutcome(status="completed", message="Storyboard split complete", data=res.output or {})

    engine.register_stage(Stage.PHASE_A_INTENT, _handle_phase_a_intent)
    engine.register_stage(Stage.PHASE_A_PLAN, _handle_phase_a_plan)
    engine.register_stage(Stage.PHASE_C_SCRIPT_SHOTS, _handle_phase_c_script_shots)
    return runtime


def run_milestone2_planning(
    project_id: str,
    *,
    store: ProjectStore,
    resources: ResourceOrchestrator,
    tools: ToolRegistry,
    engine: PipelineEngine,
    stop_vlm_after: bool = True,
) -> dict[str, Any]:
    """Execute Milestone 2 planning pipeline (Phase A -> Storyboard) on a warm VLM session."""
    try:
        state = engine.run_project(project_id, stop_after_stage=Stage.PHASE_A_PLAN)
        if state.status == ProjectStatus.PAUSED_AT_GATE.value or state.status == ProjectStatus.PAUSED_AT_GATE:
            return {
                "project_id": project_id,
                "status": state.status,
                "active_gate": state.active_gate,
                "artifacts": store.artifact_summary(project_id),
            }

        # Now run PHASE_C_SCRIPT_SHOTS directly for Milestone 2 (before Milestone 3 asset generation exists).
        cur_state = store.load_state(project_id)
        if Stage.PHASE_C_SCRIPT_SHOTS.value not in cur_state.completed_stages:
            store.mark_stage_started(project_id, Stage.PHASE_C_SCRIPT_SHOTS)
            store.record_event(
                project_id,
                "stage.started",
                {"stage": Stage.PHASE_C_SCRIPT_SHOTS.value, "phase": Phase.PHASE_C.value},
            )
            res = tools.invoke(
                "split_storyboard_shots",
                {"project_id": project_id},
                allowed_phase=Phase.PHASE_C,
                project_store=store,
                project_id=project_id,
                stage=Stage.PHASE_C_SCRIPT_SHOTS,
                thought="Generate initial storyboard shots.json for Milestone 2 planning output.",
            )
            if not res.ok:
                raise RuntimeError(res.error or "split_storyboard_shots failed")

            store.mark_stage_completed(project_id, Stage.PHASE_C_SCRIPT_SHOTS)
            store.record_event(
                project_id,
                "stage.completed",
                {
                    "stage": Stage.PHASE_C_SCRIPT_SHOTS.value,
                    "next_stage": Stage.GATE_SHOTS.value,
                    "data": res.output,
                },
            )
        # Keep state cleanly positioned before Phase B asset generation when Milestone 3 arrives.
        final_state = store.load_state(project_id)
        final_state.status = ProjectStatus.CREATED
        final_state.current_stage = Stage.PHASE_B_ASSETS
        store.save_state(final_state)

        sb = store.load_storyboard(project_id)
        return {
            "project_id": project_id,
            "status": "planned",
            "total_shots": len(sb.shots) if sb else 0,
            "estimated_total_sec": sb.estimated_total_sec if sb else 0.0,
            "artifacts": store.artifact_summary(project_id),
        }
    finally:
        if stop_vlm_after:
            resources.stop_vlm()
