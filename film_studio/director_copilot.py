"""Project-wide Director Memory helper and always-on AI Director Copilot runtime."""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from .config import StudioConfig
from .h3_prompt_compiler import compile_h3_ref2va_prompt, sanitize_asset_tags
from .models import (
    AnchorMode,
    AssetBible,
    CharacterAsset,
    DirectorChatMessage,
    DirectorMemory,
    IntentSpec,
    PropAsset,
    SceneAsset,
    ShotSpec,
)
from .prompts import DIRECTOR_COPILOT_SYSTEM_PROMPT
from .resources import ResourceOrchestrator
from .store import ProjectStore
from .vlm_client import VLMClient

DIRECTOR_COPILOT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reply_zh": {"type": "string"},
        "memory_notes": {"type": "array", "items": {"type": "string"}},
        "shot_updates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "shot_id": {"type": "integer"},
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
                    "shot_id",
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
            },
        },
        "asset_updates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string"},
                    "description": {"type": "string"},
                    "generation_prompt": {"type": "string"},
                },
                "required": ["asset_id", "description", "generation_prompt"],
                "additionalProperties": False,
            },
        },
        "script_update_md": {"type": "string"},
    },
    "required": [
        "reply_zh",
        "memory_notes",
        "shot_updates",
        "asset_updates",
        "script_update_md",
    ],
    "additionalProperties": False,
}


def build_director_context_block(
    store: ProjectStore,
    project_id: str,
    *,
    enabled: bool = True,
) -> str:
    """Format persistent DirectorMemory into a concise context block for VLM/LLM steps."""
    if not enabled:
        return ""
    mem = store.load_director_memory(project_id)
    lines: list[str] = []
    if mem.user_preferences:
        lines.append("- 导演累计偏好与修正要求：")
        for note in mem.user_preferences[-12:]:
            lines.append(f"  * {note}")
    if mem.style_rules:
        lines.append("- 视觉与镜头风格规则：")
        for rule in mem.style_rules[-8:]:
            lines.append(f"  * {rule}")
    if mem.continuity_notes:
        lines.append("- 已观察画面与接力连戏记录：")
        for k, v in list(mem.continuity_notes.items())[-8:]:
            lines.append(f"  * [{k}] {v}")
    recent_user_cmds = [m.content for m in mem.chat_history if m.role == "user"][-3:]
    if recent_user_cmds:
        lines.append("- 最近导演副手对话指令：")
        for cmd in recent_user_cmds:
            lines.append(f"  * {cmd[:140]}")
    if not lines:
        return ""
    return "【项目全程导演记忆（请全程遵循，不与本次核心指令冲突时务必严格落实）】\n" + "\n".join(lines)


def _extract_mentioned_shot_ids(message: str) -> list[int]:
    ids: list[int] = []
    for m in re.finditer(r"(?:#|第\s*)(\d{1,2})\s*(?:镜)?", message or ""):
        try:
            sid = int(m.group(1))
        except ValueError:
            continue
        if sid > 0 and sid not in ids:
            ids.append(sid)
    return ids[:4]


def _ensure_empty_scene_suffix(prompt: str) -> str:
    clean = (prompt or "").strip()
    if "empty scene" not in clean.lower():
        clean = clean.rstrip(",. ") + ", empty scene, no people, no characters"
    return clean


class DirectorCopilotRuntime:
    """Always-on project-wide AI Director Copilot with multi-turn memory and batch edits."""

    def __init__(
        self,
        *,
        store: ProjectStore,
        resources: ResourceOrchestrator,
        vlm: VLMClient,
        config: StudioConfig,
    ) -> None:
        self.store = store
        self.resources = resources
        self.vlm = vlm
        self.config = config

    def get_memory(self, project_id: str) -> DirectorMemory:
        self.store.load_state(project_id)
        return self.store.load_director_memory(project_id)

    def clear_memory(
        self,
        project_id: str,
        *,
        scope: str = "chat",
        note: str | None = None,
    ) -> DirectorMemory:
        self.store.load_state(project_id)
        mem = self.store.load_director_memory(project_id)
        if scope == "all":
            mem = DirectorMemory()
        elif scope == "note":
            target = (note or "").strip()
            if target:
                mem.user_preferences = [x for x in mem.user_preferences if x != target]
                mem.style_rules = [x for x in mem.style_rules if x != target]
                mem.continuity_notes.pop(target, None)
        else:
            mem.chat_history = []
        self.store.save_director_memory(project_id, mem)
        return mem

    def _build_project_snapshot_text(self, project_id: str) -> str:
        state = self.store.load_state(project_id)
        intent = self.store.load_intent(project_id)
        bible = self.store.load_asset_bible(project_id)
        script = self.store.load_script(project_id) or ""
        sb = self.store.load_storyboard(project_id)

        parts: list[str] = [
            f"【项目】{state.title or state.project_id} ({state.project_id})",
            f"- 流程模式：{getattr(state.workflow_mode, 'value', state.workflow_mode)} | 交付终点：{getattr(state.delivery_target, 'value', state.delivery_target)} | 当前阶段：{getattr(state.current_stage, 'value', state.current_stage)}",
            f"- 原始需求：{state.user_prompt}",
        ]
        if intent:
            parts.append(
                f"【规格 IntentSpec】{intent.summary} | 画幅={intent.aspect_ratio}, 时长={intent.target_duration_sec}s, 视觉风格={intent.visual_style}"
            )
        if bible:
            parts.append("【资产圣经 AssetBible】")
            for c in bible.characters:
                parts.append(f"  - {c.asset_id} ({c.name}): {c.description[:140]} | prompt={c.generation_prompt[:140]}")
            for s in bible.scenes:
                parts.append(f"  - {s.asset_id} ({s.name}): {s.location_desc[:120]}, 光照={s.lighting_time} | prompt={s.generation_prompt[:120]}")
            for p in bible.props:
                parts.append(f"  - {p.asset_id} ({p.name}): {p.description[:120]} | prompt={p.generation_prompt[:120]}")
        if script.strip():
            parts.append("【当前剧本 script.md】\n" + script.strip()[:1600])
        if sb and sb.shots:
            parts.append(f"【当前分镜 Storyboard（共 {len(sb.shots)} 镜）】")
            for sh in sorted(sb.shots, key=lambda x: x.shot_id):
                parts.append(
                    f"  - #{sh.shot_id} [{sh.shot_title_zh}] ({sh.duration_sec}s, {getattr(sh.anchor_mode, 'value', sh.anchor_mode)}, 状态={getattr(sh.status, 'value', sh.status)})\n"
                    f"    起势={sh.start_state_zh} | 动作={sh.action_zh} | 落幅={sh.end_state_zh} | 运镜音效={sh.camera_and_audio_zh}\n"
                    f"    首帧词={sh.keyframe_prompt[:160]}"
                )
        mem_block = build_director_context_block(self.store, project_id, enabled=True)
        if mem_block:
            parts.append(mem_block)
        return "\n".join(parts)

    def _collect_relevant_images(
        self,
        project_id: str,
        message: str,
        attach_shot_ids: list[int] | None,
    ) -> list[Path]:
        if not self.config.resolved_vlm().supports_vision:
            return []
        sb = self.store.load_storyboard(project_id)
        if sb is None:
            return []

        target_ids = list(attach_shot_ids or []) or _extract_mentioned_shot_ids(message)
        if not target_ids:
            return []
        shot_map = {s.shot_id: s for s in sb.shots}
        paths: list[Path] = []
        for sid in target_ids:
            sh = shot_map.get(sid)
            if sh is None:
                continue
            for cand in (sh.keyframe_path, sh.last_frame_path):
                if cand and Path(cand).is_file() and Path(cand) not in paths:
                    paths.append(Path(cand))
                if len(paths) >= 4:
                    return paths
        return paths

    def chat(
        self,
        project_id: str,
        message: str,
        *,
        attach_shot_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        """Run a multi-turn copilot conversation and apply any structured edits."""
        msg_clean = (message or "").strip()
        if not msg_clean:
            raise ValueError("导演指令不能为空。")

        state = self.store.load_state(project_id)
        if not state.project_id:
            raise FileNotFoundError(project_id)

        imgs = self._collect_relevant_images(project_id, msg_clean, attach_shot_ids)
        self.resources.ensure_vlm_phase("vision" if imgs else "text")

        mem = self.store.load_director_memory(project_id)
        history_msgs = [
            {"role": m.role, "content": m.content}
            for m in mem.chat_history[-10:]
        ]
        snapshot_text = self._build_project_snapshot_text(project_id)
        user_text = (
            f"{snapshot_text}\n\n"
            + (f"（已附带 {len(imgs)} 张关联镜头的当前画面供你参考）\n" if imgs else "")
            + f"【本次导演指令】\n{msg_clean}"
        )

        raw = self.vlm.chat_json(
            system_prompt=DIRECTOR_COPILOT_SYSTEM_PROMPT,
            user_text=user_text,
            schema_name="director_copilot_reply",
            json_schema=DIRECTOR_COPILOT_SCHEMA,
            image_paths=imgs or None,
            history_messages=history_msgs or None,
            temperature=0.35,
            max_tokens=2200,
        )

        reply_zh = str(raw.get("reply_zh") or "已收到指令并完成评估。").strip()
        actions: list[str] = []

        # 1. Remember new long-term preferences
        for note in raw.get("memory_notes") or []:
            clean_note = str(note).strip()
            if clean_note:
                mem = self.store.record_director_note(project_id, clean_note)
                actions.append(f"记住偏好：{clean_note[:40]}")

        # 2. Apply asset updates
        from .phase_a import _ensure_prop_isolated_prompt, render_storyboard_markdown, sanitize_character_prompt

        updated_assets: list[str] = []
        raw_asset_updates = [u for u in (raw.get("asset_updates") or []) if isinstance(u, dict)]
        if raw_asset_updates:
            bible = self.store.load_asset_bible(project_id)
            if bible is not None:
                for upd in raw_asset_updates:
                    aid = str(upd.get("asset_id") or "").strip()
                    asset = bible.get_asset(aid) if aid else None
                    if asset is None:
                        continue
                    desc = str(upd.get("description") or "").strip()
                    gen_p = str(upd.get("generation_prompt") or "").strip()
                    changed = False
                    if isinstance(asset, CharacterAsset):
                        if desc:
                            asset.description = desc
                            changed = True
                        if gen_p:
                            asset.generation_prompt = sanitize_character_prompt(gen_p)
                            changed = True
                    elif isinstance(asset, SceneAsset):
                        if desc:
                            asset.location_desc = desc
                            changed = True
                        if gen_p:
                            asset.generation_prompt = _ensure_empty_scene_suffix(gen_p)
                            changed = True
                    elif isinstance(asset, PropAsset):
                        if desc:
                            asset.description = desc
                            changed = True
                        if gen_p:
                            asset.generation_prompt = _ensure_prop_isolated_prompt(gen_p, asset.name, asset.description, "")
                            changed = True
                    if changed:
                        updated_assets.append(aid)
                if updated_assets:
                    self.store.save_asset_bible(project_id, bible)
                    actions.append(f"更新资产 {', '.join(updated_assets)}")

        # 3. Apply shot updates + recompile 6-section H3 prompt
        updated_shots: list[int] = []
        raw_shot_updates = [u for u in (raw.get("shot_updates") or []) if isinstance(u, dict)]
        if raw_shot_updates:
            sb = self.store.load_storyboard(project_id)
            bible = self.store.load_asset_bible(project_id)
            intent = self.store.load_intent(project_id)
            if sb is not None and bible is not None:
                shot_map = {s.shot_id: s for s in sb.shots}
                known_identity = {c.asset_id: c.asset_id for c in bible.characters}
                known_identity.update({s.asset_id: s.asset_id for s in bible.scenes})
                known_identity.update({p.asset_id: p.asset_id for p in bible.props})
                eff_intent = intent or IntentSpec(aspect_ratio=sb.aspect_ratio or "16:9", visual_style=bible.style_anchor)
                for upd in raw_shot_updates:
                    try:
                        sid = int(upd.get("shot_id") or 0)
                    except (TypeError, ValueError):
                        continue
                    sh = shot_map.get(sid)
                    if sh is None:
                        continue
                    changed = False
                    for fld in (
                        "shot_title_zh",
                        "start_state_zh",
                        "action_zh",
                        "end_state_zh",
                        "camera_and_audio_zh",
                    ):
                        val = str(upd.get(fld) or "").strip()
                        if val:
                            setattr(sh, fld, val)
                            changed = True

                    kf_val = str(upd.get("keyframe_prompt") or "").strip()
                    if kf_val and AnchorMode(sh.anchor_mode) == AnchorMode.KEYFRAME:
                        sh.keyframe_prompt = sanitize_asset_tags(
                            kf_val,
                            known_identity,
                            fallback_scene_label=sh.scene_id,
                            fallback_char_label=(sh.characters[0] if sh.characters else ""),
                        )
                        changed = True

                    body_en = str(upd.get("h3_body_en") or "").strip()
                    sound_en = str(upd.get("soundscape_en") or "").strip()
                    music_en = str(upd.get("music_en") or "").strip()
                    if body_en or sound_en or music_en or changed:
                        fallback_body = (
                            body_en
                            or f"{sh.start_state_zh} {sh.action_zh} {sh.end_state_zh} {sh.camera_and_audio_zh}".strip()
                        )
                        sh.h3_prompt = compile_h3_ref2va_prompt(
                            raw_body=fallback_body,
                            bible=bible,
                            intent=eff_intent,
                            bindings=sh.picture_bindings,
                            anchor_mode=AnchorMode(sh.anchor_mode),
                            soundscape_en=sound_en,
                            music_en=music_en or "N/A",
                            dialogue=sh.dialogue,
                            speaker=sh.speaker,
                            audio_asset_id=sh.audio_asset_id,
                            shot_summary_hint=sh.action_zh or sh.shot_title_zh,
                        )
                        changed = True
                    if changed and sid not in updated_shots:
                        updated_shots.append(sid)

                if updated_shots:
                    self.store.save_storyboard(project_id, sb)
                    self.store.save_storyboard_markdown(project_id, render_storyboard_markdown(sb, bible))
                    actions.append(f"修改第 {', '.join('#' + str(i) for i in updated_shots)} 镜")

        # 4. Apply script update
        script_updated = False
        script_new = str(raw.get("script_update_md") or "").strip()
        if script_new:
            self.store.save_script(project_id, script_new)
            script_updated = True
            actions.append("更新分段剧本")

        # Reload memory (in case memory_notes saved above), append chat turn, persist
        mem = self.store.load_director_memory(project_id)
        mem.chat_history.append(DirectorChatMessage(role="user", content=msg_clean))
        mem.chat_history.append(
            DirectorChatMessage(role="assistant", content=reply_zh, actions_summary=actions)
        )
        mem.chat_history = mem.chat_history[-24:]
        self.store.save_director_memory(project_id, mem)

        self.store.record_event(
            project_id,
            "copilot.replied",
            {
                "updated_shots": updated_shots,
                "updated_assets": updated_assets,
                "script_updated": script_updated,
                "actions": actions,
            },
        )
        return {
            "reply_zh": reply_zh,
            "actions_summary": actions,
            "updated_shots": updated_shots,
            "updated_assets": updated_assets,
            "script_updated": script_updated,
            "memory": mem.model_dump(),
        }
