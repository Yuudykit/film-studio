"""MiniMax H3 Ref2VA 6-section prompt compiler aligned with official h3-prompt-writing skill."""
from __future__ import annotations

import re
from typing import Any, Iterable

from .models import (
    AnchorMode,
    AssetBible,
    AudioAsset,
    CharacterAsset,
    IntentSpec,
    PictureBinding,
    PropAsset,
    SceneAsset,
    ShotSpec,
)
from .prompts import SHOT_REVISE_SYSTEM_PROMPT, SHOT_REWRITE_SYSTEM_PROMPT

_MAJOR_CUT_RE = re.compile(
    r"(?:俯拍|俯视|仰拍|高角度|低角度|反打|切换视角|画面切换|极近特写|"
    r"overhead|high[- ]angle|bird['’]?s[- ]eye|low[- ]angle|reverse\s+shot|\bcuts?\s+to\b|\bswitches?\s+to\b)",
    re.IGNORECASE,
)

_RUBRIC_HEADING_RE = re.compile(
    r"(?:场景光影|角色起始与动作演进|角色动作|表情神态|运镜方式|真实环境音效)\s*[：:]\s*"
)


def strip_midjourney_flags(prompt: str) -> str:
    """Remove hallucinated Midjourney CLI flags such as --ar 3:4, --style raw, --q 2."""
    cleaned = re.sub(
        r"\s+--(?:ar|style|q|quality|v|version|s|stylize|chaos|c|seed|iw|weird)\s+\S+",
        "",
        prompt or "",
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+--(?:niji|raw|tile)\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+--no\b[^,.;\n]*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;")
    return cleaned


def detect_major_camera_cut(text: str) -> bool:
    """Return True when shot metadata describes a dramatic angle or viewpoint change."""
    return bool(_MAJOR_CUT_RE.search(text or ""))


def sanitize_asset_tags(
    text: str,
    id_to_label: dict[str, str],
    *,
    fallback_scene_label: str = "",
    fallback_char_label: str = "",
    fallback_prop_label: str = "",
) -> str:
    """Replace valid semantic asset IDs and hallucinated scene_02/char_02/prop_01/audio_01 tags."""
    out = strip_midjourney_flags(text or "")
    for asset_id, label in id_to_label.items():
        out = re.sub(
            rf"(?:<|\[)?(?<![A-Za-z0-9_]){re.escape(asset_id)}(?![A-Za-z0-9_])(?:>|\])?",
            label,
            out,
        )

    # Catch hallucinated unresolved tags like <scene_02>, <scene-02>, [scene_02], char_09
    out = re.sub(
        r"(?:<|\[)?(?<![A-Za-z0-9_])scene[-_]\d+(?![A-Za-z0-9_])(?:>|\])?",
        fallback_scene_label,
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"(?:<|\[)?(?<![A-Za-z0-9_])char[-_]\d+(?![A-Za-z0-9_])(?:>|\])?",
        fallback_char_label,
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"(?:<|\[)?(?<![A-Za-z0-9_])prop[-_]\d+(?![A-Za-z0-9_])(?:>|\])?",
        fallback_prop_label,
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(r"(?:<|\[)?(?<![A-Za-z0-9_])(?:aud|audio)[-_]\d*(?![A-Za-z0-9_])(?:>|\])?", "", out, flags=re.IGNORECASE)
    out = _RUBRIC_HEADING_RE.sub("", out)
    out = re.sub(r"[\r\n]+", " ", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


def _short_clause(text: str, max_len: int = 180) -> str:
    cleaned = re.sub(r"[\r\n]+", " ", (text or "").strip())
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" .。;；,，")
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[:max_len].rstrip(" ,;.") + "..."


def _clean_style_anchor(bible: AssetBible, intent: IntentSpec) -> str:
    raw = (bible.style_anchor or intent.visual_style or "realistic live-action photography with soft natural light").strip()
    return _short_clause(raw, 160)


def _contains_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text or ""))


def compile_h3_ref2va_prompt(
    *,
    raw_body: str,
    bible: AssetBible,
    intent: IntentSpec,
    bindings: Iterable[PictureBinding],
    anchor_mode: AnchorMode,
    soundscape_en: str = "",
    music_en: str = "",
    dialogue: str = "",
    speaker: str = "",
    audio_asset_id: str | None = None,
    shot_summary_hint: str = "",
) -> str:
    """Compile a shot prompt into the official 6-section MiniMax H3 Ref2VA format."""
    binding_list = sorted(bindings, key=lambda b: b.slot)
    id_to_subject: dict[str, str] = {}
    fallback_scene_sub = ""
    fallback_char_sub = ""
    fallback_prop_sub = ""

    subject_lines: list[str] = []
    retention_specs: list[tuple[str, str]] = []
    char_subjects: list[str] = []
    scene_subjects: list[str] = []
    prop_subjects: list[str] = []

    for b in binding_list:
        sub_label = f"<Subject {b.slot}>"
        pic_label = f"<Picture {b.slot}>"
        id_to_subject[b.asset_id] = sub_label
        asset = bible.get_asset(b.asset_id)
        if b.role == "scene":
            if not fallback_scene_sub:
                fallback_scene_sub = sub_label
            scene_subjects.append(sub_label)
            if isinstance(asset, SceneAsset):
                desc = _short_clause(f"{asset.location_desc}, lighting: {asset.lighting_time}", 190)
                subject_lines.append(f"{sub_label} is the environment ({asset.name}) in {pic_label}: {desc}.")
            else:
                subject_lines.append(f"{sub_label} is the scene environment shown in {pic_label}.")
            retention_specs.append(
                (sub_label, "fully_preserved - location layout, furniture, props, and lighting remain consistent.")
            )
        elif b.role == "prop":
            if not fallback_prop_sub:
                fallback_prop_sub = sub_label
            prop_subjects.append(sub_label)
            if isinstance(asset, PropAsset):
                desc = _short_clause(asset.description, 190)
                subject_lines.append(f"{sub_label} is the key prop ({asset.name}) in {pic_label}: {desc}.")
            else:
                subject_lines.append(f"{sub_label} is the key story prop shown in {pic_label}.")
            retention_specs.append(
                (sub_label, f"fully_preserved - exact shape, material, color, and markings from {pic_label} remain consistent.")
            )
        else:
            if not fallback_char_sub:
                fallback_char_sub = sub_label
            char_subjects.append(sub_label)
            if isinstance(asset, CharacterAsset):
                desc = _short_clause(asset.description, 190)
                subject_lines.append(f"{sub_label} is the character ({asset.name}) in {pic_label}: {desc}.")
            else:
                subject_lines.append(f"{sub_label} is the character shown in {pic_label}.")
            retention_specs.append(
                (sub_label, f"fully_preserved - face, hairstyle, body proportions, and outfit from {pic_label} are preserved.")
            )

    audio_label = ""
    audio_retention_line = ""
    speaker_sub = char_subjects[0] if char_subjects else "The speaker"
    if audio_asset_id:
        audio_label = "<Audio 1>"
        aud_obj = bible.get_asset(audio_asset_id)
        aud_notes = _short_clause(aud_obj.notes if isinstance(aud_obj, AudioAsset) else "", 120)
        subject_lines.append(
            f"{audio_label} is the voice-timbre reference for {speaker_sub} (S1){(': ' + aud_notes) if aud_notes else ''}."
        )
        audio_retention_line = (
            f"{audio_label}: reference - its vocal timbre and delivery guide {speaker_sub} (S1) without copying original words."
        )

    unbound_id_to_text: dict[str, str] = {}
    for ch in bible.characters:
        if ch.asset_id not in id_to_subject:
            unbound_id_to_text[ch.asset_id] = _short_clause(f"{ch.name} ({ch.description})", 110) or ch.name
    for sc in bible.scenes:
        if sc.asset_id not in id_to_subject:
            unbound_id_to_text[sc.asset_id] = _short_clause(
                f"{sc.name}, {sc.location_desc}, {sc.lighting_time}", 110
            ) or sc.name
    for pr in bible.props:
        if pr.asset_id not in id_to_subject:
            unbound_id_to_text[pr.asset_id] = _short_clause(f"{pr.name} ({pr.description})", 110) or pr.name

    # Idempotency: if caller/user already provided a full 6-section H3 prompt, preserve its structure while scrubbing stray tags
    if "subject_definitions:" in (raw_body or "") and "detailed_description:" in (raw_body or ""):
        cleaned = sanitize_asset_tags(
            raw_body,
            unbound_id_to_text,
            fallback_scene_label=fallback_scene_sub or "<Subject 1>",
            fallback_char_label=fallback_char_sub or "<Subject 1>",
            fallback_prop_label=fallback_prop_sub,
        )
        return cleaned

    compiled_body = sanitize_asset_tags(
        raw_body,
        {**unbound_id_to_text, **id_to_subject},
        fallback_scene_label=fallback_scene_sub,
        fallback_char_label=fallback_char_sub,
        fallback_prop_label=fallback_prop_sub,
    )
    if not compiled_body:
        compiled_body = _short_clause(shot_summary_hint, 200) or "The subject performs the planned shot action smoothly."

    # Normalize clamp of any stray <Picture N> tags inside body if user wrote them directly
    max_slot = len(binding_list)

    def _clamp_pic(match: re.Match[str]) -> str:
        num = int(match.group(1))
        if 1 <= num <= max_slot:
            return f"<Picture {num}>"
        return f"<Picture {max_slot}>" if max_slot > 0 else ""

    if max_slot > 0:
        compiled_body = re.sub(r"<Picture\s+(\d+)>", _clamp_pic, compiled_body)
    else:
        compiled_body = re.sub(r"<Picture\s+\d+>", "", compiled_body)

    # Ensure every bound <Subject k> is referenced in detailed_description when omitted
    present_subjects = set(re.findall(r"<Subject\s+\d+>", compiled_body))
    missing_refs: list[str] = []
    for sub in scene_subjects + char_subjects + prop_subjects:
        if sub not in present_subjects and f"<Picture {sub.split()[-1]}" not in compiled_body:
            missing_refs.append(sub)
    if missing_refs:
        compiled_body = f"Involving {', '.join(missing_refs)}: {compiled_body}"

    # Attach dialogue in official <d>[Language] ...</d> format if provided cleanly outside <d>
    dl_clean = (dialogue or "").strip()
    if dl_clean and "<d>" not in compiled_body:
        lang_tag = "Chinese" if _contains_cjk(dl_clean) else "English"
        spk_prefix = f"{speaker_sub} (S1)" if char_subjects else (f"{speaker or 'Speaker'} (S1)")
        compiled_body = f'{compiled_body.rstrip(".")}. {spk_prefix} says: <d>[{lang_tag}] {dl_clean}</d>'

    task_tag = "[keyframe completion + reference generation]" if anchor_mode in (AnchorMode.KEYFRAME, AnchorMode.PREV_TAIL) else "[reference generation]"
    sub_list_str = ", ".join(char_subjects + prop_subjects + scene_subjects) or "the target subject"
    summary_hint = _short_clause(shot_summary_hint, 140)
    summary_line = (
        f"{task_tag} The shot depicts {sub_list_str}"
        + (f": {summary_hint}." if summary_hint else ".")
    )

    style_line = f"The target video uses {_clean_style_anchor(bible, intent)}."
    body_text = compiled_body if compiled_body.lstrip().startswith("[Shot 1]") else f"[Shot 1] {compiled_body}"
    body_text = re.sub(r"\s+(\[Shot\s+(?:[2-9]|\d{2,})\])", r"\n\1", body_text)
    detected_shots = list(dict.fromkeys(re.findall(r"\[Shot\s+\d+\]", body_text))) or ["[Shot 1]"]
    shot_span = ", ".join(detected_shots)

    retention_lines = [
        f"{sub_label} (appears in {shot_span}): {desc}"
        for sub_label, desc in retention_specs
    ]
    if audio_retention_line:
        retention_lines.append(audio_retention_line)

    sound_clean = strip_midjourney_flags(soundscape_en or "").strip()
    if not sound_clean:
        sound_clean = "Natural indoor ambient room tone and subtle physical movement sounds continue throughout the shot."

    music_clean = strip_midjourney_flags(music_en or "").strip() or "N/A"

    sections = [
        "subject_definitions:",
        *(subject_lines or ["No external visual reference subjects are bound for this shot."]),
        "",
        "summary:",
        summary_line,
        "",
        "retention_analysis:",
        *(retention_lines or ["No external reference retention constraints."]),
        "",
        "detailed_description:",
        style_line,
        body_text,
        "",
        "overall_soundscape:",
        sound_clean,
        "",
        "non_diegetic_music:",
        music_clean,
    ]
    return "\n".join(sections).strip()


SHOT_REWRITE_VLM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "h3_body_en": {"type": "string"},
        "soundscape_en": {"type": "string"},
        "music_en": {"type": "string"},
    },
    "required": ["h3_body_en", "soundscape_en", "music_en"],
    "additionalProperties": False,
}

SHOT_REVISE_VLM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "shot_title_zh": {"type": "string"},
        "start_state_zh": {"type": "string"},
        "action_zh": {"type": "string"},
        "end_state_zh": {"type": "string"},
        "camera_and_audio_zh": {"type": "string"},
        "keyframe_prompt": {"type": "string"},
        "h3_body_en": {"type": "string"},
        "soundscape_en": {"type": "string"},
        "music_en": {"type": "string"},
    },
    "required": [
        "shot_title_zh",
        "start_state_zh",
        "action_zh",
        "end_state_zh",
        "camera_and_audio_zh",
        "keyframe_prompt",
        "h3_body_en",
        "soundscape_en",
        "music_en",
    ],
    "additionalProperties": False,
}


def rewrite_single_shot_h3_en(
    vlm: Any,
    shot: ShotSpec,
    bible: AssetBible,
    intent: IntentSpec | None,
) -> str:
    """Translate a shot's Chinese director fields into an official 6-section MiniMax H3 Ref2VA prompt."""
    effective_intent = intent or IntentSpec(aspect_ratio="16:9", visual_style=bible.style_anchor)
    char_list = ", ".join(f"{c.asset_id} ({c.name})" for c in bible.characters) or "char_01"
    scene_obj = bible.get_asset(shot.scene_id)
    scene_desc = (
        f"{shot.scene_id} ({scene_obj.name}): {scene_obj.location_desc}, lighting: {scene_obj.lighting_time}"
        if isinstance(scene_obj, SceneAsset)
        else shot.scene_id
    )
    user_text = (
        f"[Visual Style] {bible.style_anchor or effective_intent.visual_style}\n"
        f"[Available IDs] characters={char_list}; scene={scene_desc}\n"
        f"[Shot Metadata] shot_id={shot.shot_id}, duration={shot.duration_sec}s, anchor_mode={shot.anchor_mode}\n"
        f"[起势画面 start_state_zh] {shot.start_state_zh}\n"
        f"[核心动作 action_zh] {shot.action_zh}\n"
        f"[落幅状态 end_state_zh] {shot.end_state_zh}\n"
        f"[运镜与音效 camera_and_audio_zh] {shot.camera_and_audio_zh}\n"
        f"[对白 dialogue] {shot.dialogue or '（无对白）'}\n\n"
        "Convert the director notes above into concrete English `h3_body_en`, `soundscape_en`, and `music_en` JSON."
    )
    raw = vlm.chat_json(
        system_prompt=SHOT_REWRITE_SYSTEM_PROMPT,
        user_text=user_text,
        schema_name="shot_h3_rewrite",
        json_schema=SHOT_REWRITE_VLM_SCHEMA,
        temperature=0.35,
        max_tokens=900,
    )
    return compile_h3_ref2va_prompt(
        raw_body=str(raw.get("h3_body_en") or "").strip(),
        bible=bible,
        intent=effective_intent,
        bindings=shot.picture_bindings,
        anchor_mode=AnchorMode(shot.anchor_mode),
        soundscape_en=str(raw.get("soundscape_en") or "").strip(),
        music_en=str(raw.get("music_en") or "").strip(),
        dialogue=shot.dialogue,
        speaker=shot.speaker,
        audio_asset_id=shot.audio_asset_id,
        shot_summary_hint=shot.action_zh or shot.shot_title_zh,
    )


def revise_single_shot_with_feedback(
    vlm: Any,
    shot: ShotSpec,
    bible: AssetBible,
    intent: IntentSpec | None,
    feedback: str,
    *,
    director_context: str = "",
) -> dict[str, str]:
    """Revise Chinese storyboard fields, keyframe_prompt, and compiled 6-section H3 prompt from feedback."""
    fb_clean = (feedback or "").strip()
    if not fb_clean:
        raise ValueError("Revision feedback cannot be empty.")

    effective_intent = intent or IntentSpec(aspect_ratio="16:9", visual_style=bible.style_anchor)
    char_list = ", ".join(f"{c.asset_id} ({c.name}): {c.description}" for c in bible.characters) or "char_01"
    prop_list = ", ".join(f"{p.asset_id} ({p.name}): {p.description}" for p in bible.props)
    scene_obj = bible.get_asset(shot.scene_id)
    scene_desc = (
        f"{shot.scene_id} ({scene_obj.name}): {scene_obj.location_desc}, lighting: {scene_obj.lighting_time}"
        if isinstance(scene_obj, SceneAsset)
        else shot.scene_id
    )
    user_text = (
        f"[Visual Style] {bible.style_anchor or effective_intent.visual_style}\n"
        f"[Available IDs] characters={char_list}; scene={scene_desc}"
        + (f"; props={prop_list}" if prop_list else "")
        + "\n"
        f"[Shot Metadata] shot_id={shot.shot_id}, duration={shot.duration_sec}s, anchor_mode={shot.anchor_mode}\n"
        f"[当前镜号标题 shot_title_zh] {shot.shot_title_zh}\n"
        f"[当前起势画面 start_state_zh] {shot.start_state_zh}\n"
        f"[当前核心动作 action_zh] {shot.action_zh}\n"
        f"[当前落幅状态 end_state_zh] {shot.end_state_zh}\n"
        f"[当前运镜与音效 camera_and_audio_zh] {shot.camera_and_audio_zh}\n"
        f"[当前首帧图提示词 keyframe_prompt] {shot.keyframe_prompt or '（无）'}\n"
        f"[当前对白 dialogue] {shot.dialogue or '（无对白）'}\n\n"
        + (f"{director_context.strip()}\n\n" if (director_context or "").strip() else "")
        + f"【导演修改意见（必须逐项落实，聚焦动作、运镜、环境与表情）】\n{fb_clean}\n\n"
        "请根据导演修改意见，输出更新后的 JSON（包含中文分镜字段、keyframe_prompt 与英文 h3_body_en / soundscape_en / music_en）。"
    )
    raw = vlm.chat_json(
        system_prompt=SHOT_REVISE_SYSTEM_PROMPT,
        user_text=user_text,
        schema_name="shot_h3_revise",
        json_schema=SHOT_REVISE_VLM_SCHEMA,
        temperature=0.35,
        max_tokens=1400,
    )

    known_identity = {c.asset_id: c.asset_id for c in bible.characters}
    known_identity.update({s.asset_id: s.asset_id for s in bible.scenes})
    known_identity.update({p.asset_id: p.asset_id for p in bible.props})
    mode = AnchorMode(shot.anchor_mode)
    if mode == AnchorMode.KEYFRAME:
        raw_kf = str(raw.get("keyframe_prompt") or shot.keyframe_prompt or "").strip()
        clean_kf = sanitize_asset_tags(
            raw_kf,
            known_identity,
            fallback_scene_label=shot.scene_id,
            fallback_char_label=(shot.characters[0] if shot.characters else (bible.characters[0].asset_id if bible.characters else "")),
        )
    else:
        clean_kf = ""

    next_title = str(raw.get("shot_title_zh") or shot.shot_title_zh).strip()
    next_start = str(raw.get("start_state_zh") or shot.start_state_zh).strip()
    next_action = str(raw.get("action_zh") or shot.action_zh).strip()
    next_end = str(raw.get("end_state_zh") or shot.end_state_zh).strip()
    next_cam = str(raw.get("camera_and_audio_zh") or shot.camera_and_audio_zh).strip()

    compiled_h3 = compile_h3_ref2va_prompt(
        raw_body=str(raw.get("h3_body_en") or "").strip(),
        bible=bible,
        intent=effective_intent,
        bindings=shot.picture_bindings,
        anchor_mode=mode,
        soundscape_en=str(raw.get("soundscape_en") or "").strip(),
        music_en=str(raw.get("music_en") or "").strip(),
        dialogue=shot.dialogue,
        speaker=shot.speaker,
        audio_asset_id=shot.audio_asset_id,
        shot_summary_hint=next_action or next_title,
    )
    return {
        "shot_title_zh": next_title,
        "start_state_zh": next_start,
        "action_zh": next_action,
        "end_state_zh": next_end,
        "camera_and_audio_zh": next_cam,
        "keyframe_prompt": clean_kf,
        "h3_prompt": compiled_h3,
    }
