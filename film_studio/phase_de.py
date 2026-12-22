"""Milestone 4: Phase D video rendering (Ref2V + AddGuide) and Phase E FFmpeg assembly."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

import av

from .backends.base import VideoBackendRegistry, VideoGenRequest
from .comfy_client import resolve_image_dimensions
from .config import StudioConfig
from .engine import PipelineEngine, StageContext, StageOutcome
from .h3_prompt_compiler import strip_midjourney_flags
from .models import (
    AnchorMode,
    AudioAsset,
    CharacterAsset,
    Phase,
    ProjectStatus,
    PropAsset,
    SceneAsset,
    ShotSpec,
    ShotStatus,
    Stage,
)
from .phase_bc import normalize_qa_score
from .prompts import CLIP_QA_SYSTEM_PROMPT, TAIL_CONTINUITY_SYSTEM_PROMPT
from .resources import ResourceOrchestrator
from .store import ProjectStore
from .tools import ToolRegistry
from .vlm_client import VLMClient

TAIL_CONTINUITY_VLM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tail_observation_zh": {"type": "string"},
        "needs_adjustment": {"type": "boolean"},
        "adjusted_h3_prompt": {"type": "string"},
        "adjustment_note_zh": {"type": "string"},
    },
    "required": [
        "tail_observation_zh",
        "needs_adjustment",
        "adjusted_h3_prompt",
        "adjustment_note_zh",
    ],
    "additionalProperties": False,
}

CLIP_QA_VLM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "passed": {"type": "boolean"},
        "score": {"type": "integer"},
        "issues": {"type": "array", "items": {"type": "string"}},
        "fix_hint_zh": {"type": "string"},
        "observation_zh": {"type": "string"},
    },
    "required": ["passed", "score", "issues", "fix_hint_zh", "observation_zh"],
    "additionalProperties": False,
}

logger = logging.getLogger(__name__)


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as SRT timestamp HH:MM:SS,mmm."""
    total_ms = max(0, int(round(seconds * 1000)))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_subtitles_srt(entries: list[tuple[float, float, str]], out_srt: Path) -> Path:
    """Write timed dialogue lines into a standard UTF-8 .srt file."""
    out_srt.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for idx, (start_s, end_s, text) in enumerate(entries, 1):
        lines.append(str(idx))
        lines.append(f"{format_srt_timestamp(start_s)} --> {format_srt_timestamp(end_s)}")
        lines.append(text.strip())
        lines.append("")
    out_srt.write_text("\n".join(lines), encoding="utf-8")
    return out_srt


def probe_clip_info(mp4_path: Path) -> tuple[float, bool]:
    """Return (duration_sec, has_audio_stream) for an MP4 file via PyAV."""
    with av.open(str(mp4_path)) as container:
        has_audio = len(container.streams.audio) > 0
        vstream = container.streams.video[0] if container.streams.video else None
        dur = 0.0
        if vstream is not None and vstream.duration and vstream.time_base:
            dur = float(vstream.duration * vstream.time_base)
        elif container.duration:
            dur = float(container.duration) / 1_000_000.0
        if dur <= 0.0:
            dur = 5.0
        return dur, has_audio


def extract_last_frame(mp4_path: Path, out_png: Path, ffmpeg_bin: Path) -> Path:
    """Extract the final frame of mp4_path to out_png via FFmpeg (with PyAV fallback)."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    if ffmpeg_bin.is_file():
        cmd = [
            str(ffmpeg_bin),
            "-y",
            "-sseof",
            "-0.15",
            "-i",
            str(mp4_path),
            "-update",
            "1",
            "-frames:v",
            "1",
            str(out_png),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode == 0 and out_png.is_file() and out_png.stat().st_size > 0:
            return out_png

    last_frame = None
    with av.open(str(mp4_path)) as container:
        for frame in container.decode(video=0):
            last_frame = frame
    if last_frame is None:
        raise RuntimeError(f"Unable to extract last frame from {mp4_path}")
    last_frame.to_image().save(out_png)
    return out_png


def extract_clip_sample_frames(
    mp4_path: Path,
    out_dir: Path,
    ffmpeg_bin: Path,
    prefix: str,
) -> list[Path]:
    """Extract up to 3 representative frames (start/mid/end) from mp4_path via FFmpeg."""
    if not mp4_path.is_file() or not ffmpeg_bin.is_file():
        return []
    try:
        dur, _ = probe_clip_info(mp4_path)
    except Exception:
        dur = 5.0
    dur = max(0.3, float(dur))
    ratios = (0.15, 0.50, 0.88)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[Path] = []
    for idx, r in enumerate(ratios, 1):
        ts = max(0.0, min(dur - 0.05, dur * r))
        dest = out_dir / f"{prefix}_sample_{idx:02d}.png"
        cmd = [
            str(ffmpeg_bin),
            "-y",
            "-ss",
            f"{ts:.3f}",
            "-i",
            str(mp4_path),
            "-frames:v",
            "1",
            str(dest),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if res.returncode == 0 and dest.is_file() and dest.stat().st_size > 0:
                frames.append(dest)
        except Exception:
            continue
    return frames


def resolve_video_canvas(aspect_ratio: str, megapixels: float = 0.5) -> tuple[int, int]:
    """Return video canvas dimensions matching H3 ResolutionSelector (0.5MP 16:9 -> 960x544)."""
    if megapixels <= 0.6:
        small_map = {
            "16:9": (960, 544),
            "9:16": (544, 960),
            "1:1": (704, 704),
            "4:3": (800, 608),
            "3:4": (608, 800),
        }
        return small_map.get((aspect_ratio or "16:9").strip(), (960, 544))
    return resolve_image_dimensions(aspect_ratio, megapixels=1.0)


def stitch_clips_ffmpeg(
    clip_paths: list[Path],
    out_mp4: Path,
    *,
    ffmpeg_bin: Path,
    width: int,
    height: int,
    enable_loudnorm: bool = True,
) -> Path:
    """Concatenate clips with uniform scaling, silent audio fill, and optional EBU R128 loudnorm."""
    if not ffmpeg_bin.is_file():
        raise FileNotFoundError(f"FFmpeg binary not found: {ffmpeg_bin}")
    if not clip_paths:
        raise ValueError("No rendered video clips to assemble.")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(ffmpeg_bin), "-y"]
    filter_parts: list[str] = []
    concat_inputs: list[str] = []

    for idx, clip in enumerate(clip_paths):
        cmd += ["-i", str(clip)]
        dur, has_audio = probe_clip_info(clip)
        filter_parts.append(
            f"[{idx}:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,fps=24,format=yuv420p,setsar=1[v{idx}]"
        )
        if has_audio:
            filter_parts.append(
                f"[{idx}:a]aresample=32000,aformat=sample_fmts=fltp:channel_layouts=stereo[a{idx}]"
            )
        else:
            filter_parts.append(
                f"anullsrc=channel_layout=stereo:sample_rate=32000:duration={dur:.3f}[a{idx}]"
            )
        concat_inputs.append(f"[v{idx}][a{idx}]")

    n = len(clip_paths)
    filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=1[vout][aout]")
    audio_map = "[aout]"
    if enable_loudnorm:
        filter_parts.append("[aout]loudnorm=I=-16:TP=-1.5:LRA=11[anorm]")
        audio_map = "[anorm]"

    cmd += [
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        "[vout]",
        "-map",
        audio_map,
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg assembly failed:\n{res.stderr[-2000:]}")
    return out_mp4


def _apply_clip_qa_fix(
    h3_prompt: str,
    *,
    fix_hint_zh: str,
    issues: list[str],
    attempt: int,
) -> str:
    """Append the latest clip QA correction note without infinitely stacking old blocks."""
    base = re.sub(
        r"\n\[QA Retry #\d+ Corrections\]:.*$",
        "",
        (h3_prompt or "").rstrip(),
        flags=re.DOTALL,
    ).rstrip()
    hint = (fix_hint_zh or "; ".join(issues)).strip()
    if not hint:
        return base
    return strip_midjourney_flags(f"{base}\n[QA Retry #{attempt} Corrections]: {hint}")


class PhaseDERuntime:
    """Encapsulates Phase D (serial H3 rendering) and Phase E (FFmpeg post-production)."""

    def __init__(
        self,
        *,
        store: ProjectStore,
        resources: ResourceOrchestrator,
        video_backends: VideoBackendRegistry,
        config: StudioConfig,
        vlm_client: VLMClient | None = None,
    ) -> None:
        self.store = store
        self.resources = resources
        self.video_backends = video_backends
        self.config = config
        self.vlm = vlm_client

    def render_h3_shot(
        self,
        project_id: str,
        *,
        shot_ids: list[int] | None = None,
        force: bool = False,
        max_shots: int = 0,
        steps: int | None = None,
        megapixels: float | None = None,
        backend_override: str | None = None,
        max_clip_retries: int | None = None,
    ) -> dict[str, Any]:
        """Render storyboard shots sequentially via pluggable VideoBackend with frame relay."""
        sb = self.store.load_storyboard(project_id)
        bible = self.store.load_asset_bible(project_id)
        if sb is None or bible is None:
            raise ValueError("shots.json and asset_bible.json are required before rendering video.")

        ordered_shots = sorted(sb.shots, key=lambda s: s.shot_id)
        if max_shots > 0:
            ordered_shots = ordered_shots[:max_shots]
        if not ordered_shots:
            raise ValueError("No shots present in storyboard.")

        id_filter = set(shot_ids) if shot_ids else None
        targets: list[ShotSpec] = []
        for sh in ordered_shots:
            if id_filter is not None and sh.shot_id not in id_filter:
                continue
            already_done = (
                not force
                and ShotStatus(sh.status) == ShotStatus.RENDERED
                and sh.clip_path
                and Path(sh.clip_path).is_file()
            )
            if not already_done:
                targets.append(sh)

        if not targets:
            return {"rendered": [], "skipped": len(ordered_shots)}

        self.resources.ensure_comfy_phase("video")
        pdir = self.store.project_dir(project_id)
        preset_cfg = self.config.backends.video_presets.get(
            backend_override or self.config.backends.video_default,
            {},
        )
        target_mp = float(megapixels or preset_cfg.get("megapixels", 0.5))
        target_steps = int(steps or preset_cfg.get("steps", 12))
        rendered_ids: list[int] = []

        shot_by_id = {s.shot_id: s for s in sb.shots}
        for sh in targets:
            self.resources.guard_resources(
                min_ram_gib=self.config.resources.min_ram_gib_shot_guard,
                min_vram_mib=None,
            )

            # Resolve ordered <Picture 1..9> reference image paths
            ref_image_paths: list[Path] = []
            for binding in sorted(sh.picture_bindings, key=lambda b: b.slot):
                asset = bible.get_asset(binding.asset_id)
                if isinstance(asset, (CharacterAsset, SceneAsset, PropAsset)):
                    cand = asset.image_path or asset.source_ref_path
                else:
                    cand = None
                if cand and Path(cand).is_file():
                    ref_image_paths.append(Path(cand))

            # Resolve optional <Audio 1..3> reference audio
            ref_audio_paths: list[Path] = []
            if sh.audio_asset_id:
                aud_asset = bible.get_asset(sh.audio_asset_id)
                if isinstance(aud_asset, AudioAsset) and aud_asset.audio_path:
                    ap = Path(aud_asset.audio_path)
                    if ap.is_file():
                        ref_audio_paths.append(ap)

            # Resolve guide frame according to anchor_mode
            guide_path: Path | None = None
            mode = AnchorMode(sh.anchor_mode)
            if mode == AnchorMode.KEYFRAME:
                if sh.keyframe_path and Path(sh.keyframe_path).is_file():
                    guide_path = Path(sh.keyframe_path)
            elif mode == AnchorMode.PREV_TAIL:
                prev_shot = shot_by_id.get(sh.shot_id - 1)
                if prev_shot is not None:
                    if prev_shot.last_frame_path and Path(prev_shot.last_frame_path).is_file():
                        guide_path = Path(prev_shot.last_frame_path)
                    elif prev_shot.clip_path and Path(prev_shot.clip_path).is_file():
                        extracted = pdir / "keyframes" / f"last_frame_{prev_shot.shot_id:02d}.png"
                        guide_path = extract_last_frame(
                            Path(prev_shot.clip_path),
                            extracted,
                            self.config.paths.ffmpeg_bin,
                        )
                        prev_shot.last_frame_path = str(guide_path)

            # Always-on cloud vision supervision: inspect previous shot's real tail frame and refine next H3 opening
            rv = self.config.resolved_vlm()
            if (
                mode == AnchorMode.PREV_TAIL
                and guide_path is not None
                and guide_path.is_file()
                and self.vlm is not None
                and self.config.vlm.enable_tail_continuity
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
                    cont_text = (
                        f"【尾帧接力连续性检查】正在准备渲染第 #{sh.shot_id} 镜（{sh.shot_title_zh}，时长 {sh.duration_sec}s）\n"
                        f"- 传入图片为上一镜实际抽出的最后一帧（即本镜 0.00 秒起始画面）\n"
                        f"- 计划起势：{sh.start_state_zh}\n"
                        f"- 计划动作：{sh.action_zh}\n"
                        + (f"\n{mem_ctx}\n" if mem_ctx else "")
                        + f"\n【当前计划中的 MiniMax H3 英文提示词】\n{sh.h3_prompt}"
                    )
                    cont = self.vlm.chat_json(
                        system_prompt=TAIL_CONTINUITY_SYSTEM_PROMPT,
                        user_text=cont_text,
                        schema_name="tail_continuity_result",
                        json_schema=TAIL_CONTINUITY_VLM_SCHEMA,
                        image_paths=[guide_path],
                        temperature=0.25,
                        max_tokens=1400,
                    )
                    tail_obs = str(cont.get("tail_observation_zh") or "").strip()
                    if tail_obs and prev_shot is not None and self.config.vlm.enable_director_memory:
                        self.store.record_continuity_note(
                            project_id,
                            f"shot_{prev_shot.shot_id:02d}_tail",
                            tail_obs,
                        )
                    needs_adj = bool(cont.get("needs_adjustment"))
                    adj_prompt = strip_midjourney_flags(str(cont.get("adjusted_h3_prompt") or "").strip())
                    adj_note = str(cont.get("adjustment_note_zh") or "").strip()
                    if needs_adj and adj_prompt:
                        sh.h3_prompt = adj_prompt
                        sh.qa_notes = f"尾帧接力微调: {adj_note or tail_obs}"
                        self.store.save_storyboard(project_id, sb)
                        self.store.record_event(
                            project_id,
                            "shot.continuity_adjusted",
                            {
                                "shot_id": sh.shot_id,
                                "prev_shot_id": prev_shot.shot_id if prev_shot else None,
                                "note": adj_note or tail_obs,
                            },
                        )
                except Exception:
                    logger.warning("Remote tail continuity check failed for shot %s; using original H3 prompt.", sh.shot_id, exc_info=True)

            clip_dest = pdir / "clips" / f"shot_{sh.shot_id:02d}.mp4"
            last_frame_dest = pdir / "keyframes" / f"last_frame_{sh.shot_id:02d}.png"
            clip_qa_active = (
                self.vlm is not None
                and self.config.vlm.enable_clip_qa
                and rv.mode == "remote"
                and rv.supports_vision
            )
            raw_budget = (
                self.config.vlm.max_clip_retries
                if max_clip_retries is None
                else max_clip_retries
            )
            clip_retry_budget = max(0, min(2, int(raw_budget))) if clip_qa_active else 0

            best_clip_tmp = pdir / "clips" / f".shot_{sh.shot_id:02d}_best.mp4"
            best_lf_tmp = pdir / "keyframes" / f".last_frame_{sh.shot_id:02d}_best.png"
            best_score = -1
            best_qa: dict[str, Any] | None = None
            best_prompt = sh.h3_prompt
            best_seed = sh.seed

            try:
                for attempt in range(clip_retry_budget + 1):
                    self.video_backends.generate(
                        VideoGenRequest(
                            prompt=sh.h3_prompt,
                            dest_path=clip_dest,
                            aspect_ratio=sb.aspect_ratio or "16:9",
                            megapixels=target_mp,
                            duration_sec=sh.duration_sec,
                            ref_image_paths=ref_image_paths,
                            ref_audio_paths=ref_audio_paths,
                            guide_frame_path=guide_path,
                            guide_frame_idx=0,
                            steps=target_steps,
                            seed=sh.seed,
                            filename_prefix=f"FS_{project_id}_s{sh.shot_id:02d}",
                            backend_override=backend_override,
                        )
                    )

                    extract_last_frame(clip_dest, last_frame_dest, self.config.paths.ffmpeg_bin)

                    sh.clip_path = str(clip_dest)
                    sh.last_frame_path = str(last_frame_dest)
                    sh.status = ShotStatus.RENDERED
                    self.store.save_storyboard(project_id, sb)
                    self.store.record_event(
                        project_id,
                        "shot.rendered",
                        {
                            "shot_id": sh.shot_id,
                            "attempt": attempt,
                            "clip_path": str(clip_dest),
                            "guide_frame": str(guide_path) if guide_path else None,
                        },
                    )

                    if not clip_qa_active:
                        break

                    try:
                        qa = self.inspect_rendered_clip(project_id, sh.shot_id)
                        # Sync in-memory fields so subsequent save_storyboard calls never clobber QA scores.
                        sh.qa_score = qa["score"]
                        sh.qa_notes = qa["qa_notes"]
                    except Exception:
                        logger.warning(
                            "Remote clip QA failed for shot %s; keeping rendered clip.",
                            sh.shot_id,
                            exc_info=True,
                        )
                        break

                    if qa["score"] > best_score:
                        best_score = int(qa["score"])
                        best_qa = qa
                        best_prompt = sh.h3_prompt
                        best_seed = sh.seed
                        if clip_retry_budget > 0:
                            if clip_dest.is_file():
                                best_clip_tmp.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copy2(clip_dest, best_clip_tmp)
                            if last_frame_dest.is_file():
                                best_lf_tmp.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copy2(last_frame_dest, best_lf_tmp)

                    if (
                        qa["passed"]
                        or attempt >= clip_retry_budget
                        or not (qa.get("fix_hint_zh") or qa.get("issues"))
                    ):
                        break

                    next_attempt = attempt + 1
                    sh.h3_prompt = _apply_clip_qa_fix(
                        sh.h3_prompt,
                        fix_hint_zh=str(qa.get("fix_hint_zh") or ""),
                        issues=list(qa.get("issues") or []),
                        attempt=next_attempt,
                    )
                    if sh.seed >= 0:
                        sh.seed = sh.seed + 1
                    self.store.save_storyboard(project_id, sb)
                    self.store.record_event(
                        project_id,
                        "shot.qa_retry",
                        {
                            "shot_id": sh.shot_id,
                            "from_attempt": attempt,
                            "next_attempt": next_attempt,
                            "prev_score": qa["score"],
                            "fix_hint_zh": qa.get("fix_hint_zh") or "",
                            "new_seed": sh.seed,
                        },
                    )

                if (
                    clip_retry_budget > 0
                    and best_qa is not None
                    and sh.qa_score is not None
                    and sh.qa_score < best_score
                    and best_clip_tmp.is_file()
                ):
                    shutil.copy2(best_clip_tmp, clip_dest)
                    if best_lf_tmp.is_file():
                        shutil.copy2(best_lf_tmp, last_frame_dest)
                    prev_final_score = sh.qa_score
                    sh.qa_score = best_score
                    sh.qa_notes = f"{best_qa['qa_notes']} [已保留最高分版本]"
                    sh.h3_prompt = best_prompt
                    sh.seed = best_seed
                    self.store.save_storyboard(project_id, sb)
                    self.store.record_event(
                        project_id,
                        "shot.qa_best_restored",
                        {
                            "shot_id": sh.shot_id,
                            "restored_score": best_score,
                            "discarded_score": prev_final_score,
                        },
                    )
            finally:
                for tmp_file in (best_clip_tmp, best_lf_tmp):
                    if tmp_file.exists():
                        try:
                            tmp_file.unlink()
                        except OSError:
                            pass

            rendered_ids.append(sh.shot_id)

        return {"rendered": rendered_ids, "count": len(rendered_ids)}

    def inspect_rendered_clip(self, project_id: str, shot_id: int) -> dict[str, Any]:
        """Inspect and score (0-10) a rendered video clip using sampled frames + VLM vision."""
        if self.vlm is None:
            raise RuntimeError("VLM client is not configured for clip inspection.")
        sb = self.store.load_storyboard(project_id)
        bible = self.store.load_asset_bible(project_id)
        if sb is None or bible is None:
            raise ValueError("shots.json and asset_bible.json are required.")
        sh = next((s for s in sb.shots if s.shot_id == shot_id), None)
        if sh is None:
            raise KeyError(f"Shot #{shot_id} not found.")
        if not sh.clip_path or not Path(sh.clip_path).is_file():
            if not sh.last_frame_path or not Path(sh.last_frame_path).is_file():
                raise FileNotFoundError(f"Shot #{shot_id} has no rendered video clip.")

        pdir = self.store.project_dir(project_id)
        sample_imgs: list[Path] = []
        if sh.clip_path and Path(sh.clip_path).is_file():
            sample_imgs = extract_clip_sample_frames(
                Path(sh.clip_path),
                pdir / "keyframes" / "qa_samples",
                self.config.paths.ffmpeg_bin,
                prefix=f"shot_{sh.shot_id:02d}",
            )
        if not sample_imgs and sh.last_frame_path and Path(sh.last_frame_path).is_file():
            sample_imgs = [Path(sh.last_frame_path)]
        if not sample_imgs:
            raise RuntimeError(f"Unable to sample frames from shot #{shot_id} clip.")

        self.resources.ensure_vlm_phase("vision")
        from .director_copilot import build_director_context_block

        mem_ctx = build_director_context_block(
            self.store,
            project_id,
            enabled=self.config.vlm.enable_director_memory,
        )
        prop_desc = ", ".join(getattr(sh, "props", []) or []) or "无"
        user_text = (
            f"【第 #{sh.shot_id} 镜成片视频抽帧质检】{sh.shot_title_zh}（{sh.duration_sec}s）\n"
            f"- 场景：{sh.scene_id} | 出场人物：{', '.join(sh.characters) or '无'} | 重要道具：{prop_desc}\n"
            f"- 计划起势：{sh.start_state_zh}\n"
            f"- 计划动作：{sh.action_zh}\n"
            f"- 计划落幅：{sh.end_state_zh}\n"
            f"- 运镜要求：{sh.camera_and_audio_zh}\n"
            + (f"\n{mem_ctx}\n" if mem_ctx else "")
            + f"\n以上共 {len(sample_imgs)} 张图依次为该段视频的前/中/后抽帧画面，请结合设定图要求打分(0~10)并给出改进建议。"
        )
        qa = self.vlm.chat_json(
            system_prompt=CLIP_QA_SYSTEM_PROMPT,
            user_text=user_text,
            schema_name="clip_qa_result",
            json_schema=CLIP_QA_VLM_SCHEMA,
            image_paths=sample_imgs,
            temperature=0.2,
            max_tokens=800,
        )
        score = normalize_qa_score(qa.get("score"), context_label=f"clip:{sh.shot_id}")
        threshold = int(self.config.image_gen.qa_pass_score)
        passed = bool(qa.get("passed")) and score >= threshold
        issues = [str(x).strip() for x in (qa.get("issues") or []) if str(x).strip()]
        fix_hint = str(qa.get("fix_hint_zh") or "").strip()
        obs = str(qa.get("observation_zh") or "").strip()

        sh.qa_score = score
        detail = fix_hint or ("; ".join(issues) if issues else obs)
        sh.qa_notes = f"视频QA({'通过' if passed else '待改进'} {score}分)" + (f": {detail}" if detail else "")
        self.store.save_storyboard(project_id, sb)

        if obs and self.config.vlm.enable_director_memory:
            self.store.record_continuity_note(project_id, f"shot_{sh.shot_id:02d}_clip_qa", obs)
        self.store.record_event(
            project_id,
            "shot.inspected",
            {
                "shot_id": sh.shot_id,
                "passed": passed,
                "score": score,
                "issues": issues,
                "fix_hint_zh": fix_hint,
                "observation_zh": obs,
            },
        )
        return {
            "target": "clip",
            "shot_id": sh.shot_id,
            "passed": passed,
            "score": score,
            "issues": issues,
            "qa_notes": sh.qa_notes,
            "fix_hint_zh": fix_hint,
            "observation_zh": obs,
        }

    def assemble_final_film(
        self,
        project_id: str,
        *,
        enable_loudnorm: bool = True,
        megapixels: float | None = None,
    ) -> dict[str, Any]:
        """Release GPU resources, generate subtitles.srt, and stitch clips via FFmpeg."""
        sb = self.store.load_storyboard(project_id)
        if sb is None:
            raise ValueError("shots.json missing.")

        self.resources.ensure_cpu_phase()
        pdir = self.store.project_dir(project_id)
        ordered = sorted(sb.shots, key=lambda s: s.shot_id)

        clip_paths: list[Path] = []
        srt_entries: list[tuple[float, float, str]] = []
        cursor_sec = 0.0

        for sh in ordered:
            if sh.clip_path and Path(sh.clip_path).is_file():
                cp = Path(sh.clip_path)
                clip_paths.append(cp)
                dur, _ = probe_clip_info(cp)
                if sh.dialogue.strip():
                    srt_entries.append((cursor_sec + 0.1, cursor_sec + max(0.5, dur - 0.1), sh.dialogue.strip()))
                cursor_sec += dur

        if not clip_paths:
            raise ValueError("No rendered clip files found to assemble.")

        preset_cfg = self.config.backends.video_presets.get(self.config.backends.video_default, {})
        target_mp = float(megapixels or preset_cfg.get("megapixels", 0.5))
        w, h = resolve_video_canvas(sb.aspect_ratio or "16:9", megapixels=target_mp)

        srt_path = pdir / "final" / "subtitles.srt"
        if srt_entries:
            write_subtitles_srt(srt_entries, srt_path)
        else:
            srt_path.parent.mkdir(parents=True, exist_ok=True)
            srt_path.write_text("", encoding="utf-8")

        final_mp4 = pdir / "final" / "final_merged.mp4"
        stitch_clips_ffmpeg(
            clip_paths,
            final_mp4,
            ffmpeg_bin=self.config.paths.ffmpeg_bin,
            width=w,
            height=h,
            enable_loudnorm=enable_loudnorm,
        )

        report = {
            "project_id": project_id,
            "clips_stitched": len(clip_paths),
            "total_duration_sec": round(cursor_sec, 2),
            "resolution": f"{w}x{h}",
            "loudnorm": enable_loudnorm,
            "final_mp4": str(final_mp4),
            "subtitles_srt": str(srt_path),
            "subtitle_count": len(srt_entries),
        }
        (pdir / "final" / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.store.record_event(project_id, "film.assembled", report)
        return report


def register_phase_de_runtime(
    engine: PipelineEngine,
    tools: ToolRegistry,
    video_backends: VideoBackendRegistry,
    config: StudioConfig,
    vlm_client: VLMClient | None = None,
) -> PhaseDERuntime:
    """Register Milestone 4 tools and PHASE_D_RENDER / PHASE_E_ASSEMBLE handlers."""
    runtime = PhaseDERuntime(
        store=engine.store,
        resources=engine.resources,
        video_backends=video_backends,
        config=config,
        vlm_client=vlm_client,
    )

    @tools.tool(
        name="render_h3_shot",
        phase=Phase.PHASE_D,
        description="Render storyboard video clips via configured VideoBackend and extract last frames.",
        input_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "shot_ids": {"type": "array", "items": {"type": "integer"}},
                "force": {"type": "boolean"},
                "max_shots": {"type": "integer"},
            },
            "required": ["project_id"],
        },
    )
    def _tool_render(
        project_id: str,
        shot_ids: list[int] | None = None,
        force: bool = False,
        max_shots: int = 0,
    ) -> dict[str, Any]:
        return runtime.render_h3_shot(
            project_id,
            shot_ids=shot_ids,
            force=force,
            max_shots=max_shots,
        )

    @tools.tool(
        name="inspect_rendered_clip",
        phase=Phase.PHASE_D,
        description="Inspect and score (0-10) a rendered video clip using sampled frames + VLM vision.",
        input_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "shot_id": {"type": "integer"},
            },
            "required": ["project_id", "shot_id"],
        },
    )
    def _tool_inspect_clip(project_id: str, shot_id: int) -> dict[str, Any]:
        return runtime.inspect_rendered_clip(project_id, shot_id)

    @tools.tool(
        name="assemble_final_film",
        phase=Phase.PHASE_E,
        description="Assemble rendered clips with FFmpeg loudnorm and export subtitles.srt.",
        input_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "enable_loudnorm": {"type": "boolean"},
            },
            "required": ["project_id"],
        },
    )
    def _tool_assemble(project_id: str, enable_loudnorm: bool = True) -> dict[str, Any]:
        return runtime.assemble_final_film(project_id, enable_loudnorm=enable_loudnorm)

    def _handle_phase_d_render(ctx: StageContext) -> StageOutcome:
        res = ctx.invoke_tool(
            "render_h3_shot",
            {"project_id": ctx.project_id},
            thought="Render all pending storyboard shots sequentially via VideoBackend.",
        )
        if not res.ok:
            raise RuntimeError(res.error or "render_h3_shot failed")
        return StageOutcome(status="completed", message="Shots rendered", data=res.output or {})

    def _handle_phase_e_assemble(ctx: StageContext) -> StageOutcome:
        res = ctx.invoke_tool(
            "assemble_final_film",
            {"project_id": ctx.project_id},
            thought="Assemble final film and subtitles via CPU FFmpeg.",
        )
        if not res.ok:
            raise RuntimeError(res.error or "assemble_final_film failed")
        return StageOutcome(status="completed", message="Final film assembled", data=res.output or {})

    engine.register_stage(Stage.PHASE_D_RENDER, _handle_phase_d_render)
    engine.register_stage(Stage.PHASE_E_ASSEMBLE, _handle_phase_e_assemble)
    return runtime


def run_milestone4_render_and_assemble(
    project_id: str,
    *,
    store: ProjectStore,
    resources: ResourceOrchestrator,
    tools: ToolRegistry,
    engine: PipelineEngine,
    max_shots: int = 0,
    stop_all_after: bool = True,
    enable_loudnorm: bool = True,
) -> dict[str, Any]:
    """Execute Milestone 4 video rendering (full or capped max_shots) and FFmpeg assembly."""
    try:
        if max_shots > 0:
            r_res = tools.invoke(
                "render_h3_shot",
                {"project_id": project_id, "max_shots": max_shots},
                allowed_phase=Phase.PHASE_D,
                project_store=store,
                project_id=project_id,
                stage=Stage.PHASE_D_RENDER,
                thought=f"Render first {max_shots} shots for Milestone 4 verification.",
            )
            if not r_res.ok:
                raise RuntimeError(r_res.error or "render_h3_shot failed")

            a_res = tools.invoke(
                "assemble_final_film",
                {"project_id": project_id, "enable_loudnorm": enable_loudnorm},
                allowed_phase=Phase.PHASE_E,
                project_store=store,
                project_id=project_id,
                stage=Stage.PHASE_E_ASSEMBLE,
                thought="Assemble rendered clips into final_merged.mp4.",
            )
            if not a_res.ok:
                raise RuntimeError(a_res.error or "assemble_final_film failed")

            return {
                "project_id": project_id,
                "mode": "partial",
                "max_shots": max_shots,
                "render": r_res.output,
                "assemble": a_res.output,
            }

        state = engine.run_project(project_id)
        report_path = store.project_dir(project_id) / "final" / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
        return {
            "project_id": project_id,
            "mode": "full",
            "status": state.status,
            "current_stage": state.current_stage,
            "active_gate": state.active_gate,
            "report": report,
        }
    finally:
        if stop_all_after:
            resources.shutdown_all()
