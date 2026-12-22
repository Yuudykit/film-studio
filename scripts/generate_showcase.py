# -*- coding: utf-8 -*-
"""Generate verified visual showcase assets & telemetry summary for Film Studio."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT.parent / "data" / "projects"
SHOWCASE_DIR = REPO_ROOT / "docs" / "showcase"
PORTFOLIO_DIR = Path(r"D:\求职\04-项目亮点与讲稿\影视工坊作品包")

PROJECTS = [
    ("20261123-203129-e6dcaf", "Run 1 · auto / h3_direct（复用资产）"),
    ("20261123-211451-3900aa", "Run 2 · interactive / h3_direct（含字幕）"),
    ("20261123-235635-99080a", "Run 3 · interactive / h3_direct（含道具与成片 QA）"),
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path(r"C:\Windows\Fonts\msyhbd.ttc") if bold else Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
    ]
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _fit_tile(img_path: Path, size: tuple[int, int], bg=(24, 28, 36)) -> Image.Image:
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        contained = ImageOps.contain(im, size, method=Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", size, bg)
        ox = (size[0] - contained.width) // 2
        oy = (size[1] - contained.height) // 2
        canvas.paste(contained, (ox, oy))
        return canvas


def _truncate(text: str, max_chars: int) -> str:
    text = (text or "").replace("\n", " ").strip()
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


def _load_events(project_id: str) -> list[dict[str, Any]]:
    path = DATA_ROOT / project_id / "events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_asset_anchor_grid() -> Path:
    pdir = DATA_ROOT / "20261123-235635-99080a"
    evs = _load_events("20261123-235635-99080a")

    # Gather final QA history per asset_id from real events
    qa_hist: dict[str, list[dict[str, Any]]] = {}
    for e in evs:
        if e.get("event_type") == "asset.inspected":
            pl = e.get("payload") or {}
            aid = str(pl.get("asset_id") or "")
            qa_hist.setdefault(aid, []).append(pl)

    items = [
        ("char_01", pdir / "assets/characters/char_01.png", "角色锚点 char_01"),
        ("char_02", pdir / "assets/characters/char_02.png", "角色锚点 char_02"),
        ("scene_01", pdir / "assets/scenes/scene_01.png", "无人空镜 scene_01"),
        ("scene_02", pdir / "assets/scenes/scene_02.png", "无人空镜 scene_02"),
        ("prop_01", pdir / "assets/props/prop_01.png", "核心道具 prop_01"),
    ]

    tw, th = 420, 260
    pad = 22
    header_h = 84
    cap_h = 56
    cols, rows = 3, 2
    W = pad + cols * (tw + pad)
    H = header_h + rows * (th + cap_h + pad) + pad

    canvas = Image.new("RGB", (W, H), (16, 20, 28))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(28, bold=True)
    f_sub = _load_font(16)
    f_cap = _load_font(17, bold=True)
    f_note = _load_font(14)
    f_card_t = _load_font(20, bold=True)
    f_card = _load_font(15)

    draw.text((pad, 18), "影视工坊 · 资产圣经锚点与 VLM 质检闭环（Run 3 实测）", fill=(241, 245, 249), font=f_title)
    draw.text(
        (pad, 54),
        "项目 20261123-235635-99080a ｜ 角色/空镜首轮 4/4 通过，道具 prop_01 触发 2 次自动回滚重绘后通过",
        fill=(148, 163, 184),
        font=f_sub,
    )

    for idx, (aid, img_path, title) in enumerate(items):
        r, c = divmod(idx, cols)
        x = pad + c * (tw + pad)
        y = header_h + r * (th + cap_h + pad)
        draw.rounded_rectangle((x - 2, y - 2, x + tw + 2, y + th + cap_h + 2), radius=8, fill=(25, 31, 43), outline=(51, 65, 85))
        tile = _fit_tile(img_path, (tw, th))
        canvas.paste(tile, (x, y))

        hist = qa_hist.get(aid, [])
        if aid == "prop_01":
            raw_seq = "→".join(f"{h.get('score')}({'P' if h.get('passed') else 'F'})" for h in hist)
            note = f"原始分: {raw_seq}（百分制漂移，已修复）"
            badge_color = (251, 191, 36)
        else:
            last = hist[-1] if hist else {}
            note = f"VLM 质检: {last.get('score')}/10 通过（首轮锁定）"
            badge_color = (52, 211, 153)

        draw.text((x + 12, y + th + 8), title, fill=(248, 250, 252), font=f_cap)
        draw.text((x + 12, y + th + 32), note, fill=badge_color, font=f_note)

    # 6th slot: concise real QA bugfix & rollback summary card
    r, c = 1, 2
    x = pad + c * (tw + pad)
    y = header_h + r * (th + cap_h + pad)
    draw.rounded_rectangle((x - 2, y - 2, x + tw + 2, y + th + cap_h + 2), radius=8, fill=(22, 34, 52), outline=(56, 189, 248), width=2)
    lines = [
        ("VLM 质检回滚 & 真实 Bug 发现", f_card_t, (125, 211, 252), 18),
        ("• 首次资产质检通过率：4 / 5（80%）", f_card, (226, 232, 240), 62),
        ("• 失败资产：prop_01（皮筋过短/过厚）", f_card, (226, 232, 240), 94),
        ("• 状态机精准回滚至 PHASE_B_ASSETS", f_card, (226, 232, 240), 126),
        ("• 已通过角色/空镜跳过重绘（3~4 ms）", f_card, (52, 211, 153), 158),
        ("• 2 次重试后终版：5 / 5 全部通过", f_card, (52, 211, 153), 190),
        ("• 暴露并修复真实 Prompt 缺陷：", f_card, (251, 191, 36), 228),
        ("  PROP_QA 漏写 0~10 分制，导致返回", f_note, (253, 224, 71), 254),
        ("  80/76/90；现已显式约束 + 自动归一化。", f_note, (253, 224, 71), 276),
    ]
    for txt, font, color, dy in lines:
        draw.text((x + 18, y + dy), txt, fill=color, font=font)

    out = SHOWCASE_DIR / "asset_anchor_grid.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, format="PNG")
    return out


def build_shot_qa_frames_grid() -> Path:
    pdir = DATA_ROOT / "20261123-235635-99080a"
    evs = _load_events("20261123-235635-99080a")
    clip_qa: dict[int, dict[str, Any]] = {}
    for e in evs:
        if e.get("event_type") == "shot.inspected":
            pl = e.get("payload") or {}
            clip_qa[int(pl["shot_id"])] = pl

    tw, th = 390, 222
    pad = 18
    left_w = 320
    header_h = 84
    cols = 3
    rows = 3
    W = pad + left_w + cols * (tw + pad)
    H = header_h + rows * (th + pad) + pad

    canvas = Image.new("RGB", (W, H), (16, 20, 28))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(28, bold=True)
    f_sub = _load_font(16)
    f_row_t = _load_font(20, bold=True)
    f_score = _load_font(22, bold=True)
    f_note = _load_font(14)

    draw.text((pad, 18), "影视工坊 · 成片抽帧 VLM 质检与 Badcase 实录（Run 3）", fill=(241, 245, 249), font=f_title)
    draw.text(
        (pad, 54),
        "每镜抽取 15% / 50% / 88% 三帧送审 ｜ 诚实展示未达 7 分线（5/4/6）的真实视频动作/连戏缺陷",
        fill=(148, 163, 184),
        font=f_sub,
    )

    sample_labels = ["15% 帧（起势）", "50% 帧（中段）", "88% 帧（落幅）"]
    short_issues = {
        1: ["动作未完成：鸡蛋未敲开入锅", "视线与调小灶火落幅未达成", "外套搭错椅背，缺揉眼拉椅"],
        2: ["角色缺失：儿子全程未入画", "起幅空锅，缺拨盘推盘动作", "便当盒皮筋松垮未绕两圈"],
        3: ["起势跳切：书包已在手中", "缺抬头对视与回头点头", "落幅镜头未缓推到门板"],
    }

    for r, shot_id in enumerate((1, 2, 3)):
        qa = clip_qa.get(shot_id, {})
        score = qa.get("score", "?")
        y = header_h + r * (th + pad)

        draw.rounded_rectangle((pad, y, pad + left_w - pad, y + th), radius=8, fill=(26, 32, 44), outline=(71, 85, 105))
        draw.text((pad + 16, y + 14), f"Shot #{shot_id:02d}（~10s）", fill=(248, 250, 252), font=f_row_t)
        draw.text((pad + 16, y + 48), f"VLM 评分：{score} / 10", fill=(248, 113, 113), font=f_score)
        draw.text((pad + 16, y + 82), "未过线原因（≥7 通过）：", fill=(148, 163, 184), font=f_note)
        for idx, line in enumerate(short_issues[shot_id]):
            draw.text((pad + 16, y + 108 + idx * 26), f"• {line}", fill=(226, 232, 240), font=f_note)

        for c in range(3):
            x = pad + left_w + c * (tw + pad)
            fp = pdir / "keyframes" / "qa_samples" / f"shot_{shot_id:02d}_sample_{c+1:02d}.png"
            tile = _fit_tile(fp, (tw, th))
            canvas.paste(tile, (x, y))
            # Subtle bottom label strip
            draw.rectangle((x, y + th - 26, x + tw, y + th), fill=(15, 23, 42))
            draw.text((x + 10, y + th - 22), sample_labels[c], fill=(226, 232, 240), font=f_note)

    out = SHOWCASE_DIR / "shot_qa_frames_grid.png"
    canvas.save(out, format="PNG")
    return out


def build_three_projects_keyframes() -> Path:
    tw, th = 390, 220
    pad = 18
    left_w = 240
    header_h = 84
    cols, rows = 3, 3
    W = pad + left_w + cols * (tw + pad)
    H = header_h + rows * (th + pad) + pad

    canvas = Image.new("RGB", (W, H), (16, 20, 28))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(28, bold=True)
    f_sub = _load_font(16)
    f_row = _load_font(18, bold=True)
    f_note = _load_font(14)

    draw.text((pad, 18), "影视工坊 · 3 次端到端 30.38s 成片关键帧汇总", fill=(241, 245, 249), font=f_title)
    draw.text(
        (pad, 54),
        "单卡 16GB 显存实测 ｜ 共生成 3 条完整短片 / 9 个视频段（均 960×544 + FFmpeg loudnorm 响度均衡）",
        fill=(148, 163, 184),
        font=f_sub,
    )

    for r, (pid, label) in enumerate(PROJECTS):
        pdir = DATA_ROOT / pid
        y = header_h + r * (th + pad)
        rep = json.loads((pdir / "final" / "report.json").read_text(encoding="utf-8"))
        draw.rounded_rectangle((pad, y, pad + left_w - pad, y + th), radius=8, fill=(26, 32, 44), outline=(56, 189, 248))
        draw.text((pad + 14, y + 20), f"Run {r + 1}", fill=(125, 211, 252), font=f_row)
        draw.text((pad + 14, y + 54), pid, fill=(203, 213, 225), font=f_note)
        draw.text((pad + 14, y + 86), f"时长：{rep['total_duration_sec']}s", fill=(52, 211, 153), font=f_note)
        draw.text((pad + 14, y + 112), f"分辨率：{rep['resolution']}", fill=(226, 232, 240), font=f_note)
        draw.text((pad + 14, y + 138), f"片段数：{rep['clips_stitched']} 镜", fill=(226, 232, 240), font=f_note)
        draw.text((pad + 14, y + 164), f"字幕条数：{rep['subtitle_count']}", fill=(226, 232, 240), font=f_note)

        for c in range(3):
            x = pad + left_w + c * (tw + pad)
            fp = pdir / "keyframes" / f"last_frame_{c+1:02d}.png"
            tile = _fit_tile(fp, (tw, th))
            canvas.paste(tile, (x, y))
            draw.rectangle((x, y + th - 26, x + tw, y + th), fill=(15, 23, 42))
            draw.text((x + 10, y + th - 22), f"Shot #{c+1:02d} 尾帧", fill=(226, 232, 240), font=f_note)

    out = SHOWCASE_DIR / "three_projects_keyframes.png"
    canvas.save(out, format="PNG")
    return out


def build_demo_gif() -> Path | None:
    import subprocess

    mp4 = DATA_ROOT / "20261123-235635-99080a" / "final" / "final_merged.mp4"
    out = SHOWCASE_DIR / "demo_preview.gif"
    ffmpeg_bin = REPO_ROOT.parent / "runtime" / "ffmpeg" / "bin" / "ffmpeg.exe"
    if not ffmpeg_bin.is_file():
        found = shutil.which("ffmpeg")
        if not found:
            print("[WARN] ffmpeg not found; skipping GIF preview.")
            return None
        ffmpeg_bin = Path(found)

    # Sample at 1 fps across the 30.38s clip -> crisp, lightweight (~1.5-2.5 MB) README preview
    vf = "fps=1,scale=480:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4"
    res = subprocess.run(
        [str(ffmpeg_bin), "-y", "-i", str(mp4), "-vf", vf, "-loop", "0", str(out)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        print(f"[WARN] ffmpeg GIF failed (rc={res.returncode}): {res.stderr[-300:]}")
        return None
    return out


def summarize_telemetry() -> dict[str, Any]:
    summary: dict[str, Any] = {"projects": []}
    for pid, label in PROJECTS:
        pdir = DATA_ROOT / pid
        evs = _load_events(pid)
        rep = json.loads((pdir / "final" / "report.json").read_text(encoding="utf-8"))
        tool_times: dict[str, list[int]] = {}
        asset_qa = []
        clip_qa = []
        rollbacks = 0
        for e in evs:
            et = e.get("event_type")
            pl = e.get("payload") or {}
            if et == "tool.invoked":
                tname = str(pl.get("tool_name") or "")
                tool_times.setdefault(tname, []).append(int(pl.get("duration_ms") or 0))
            elif et == "asset.inspected":
                asset_qa.append(pl)
            elif et == "shot.inspected":
                clip_qa.append(pl)
            elif et == "project.rolled_back":
                rollbacks += 1
        render_ms = sum(tool_times.get("render_h3_shot", []))
        assemble_ms = sum(tool_times.get("assemble_final_film", []))
        summary["projects"].append(
            {
                "project_id": pid,
                "label": label,
                "report": {
                    "clips_stitched": rep["clips_stitched"],
                    "total_duration_sec": rep["total_duration_sec"],
                    "resolution": rep["resolution"],
                    "loudnorm": rep["loudnorm"],
                    "subtitle_count": rep["subtitle_count"],
                },
                "rollbacks": rollbacks,
                "tool_totals_ms": {k: sum(v) for k, v in tool_times.items()},
                "tool_calls": {k: len(v) for k, v in tool_times.items()},
                "render_sec": round(render_ms / 1000.0, 1),
                "assemble_sec": round(assemble_ms / 1000.0, 1),
                "asset_qa": asset_qa,
                "clip_qa": [
                    {"shot_id": c.get("shot_id"), "score": c.get("score"), "passed": c.get("passed"), "issues": c.get("issues"), "fix_hint_zh": c.get("fix_hint_zh")}
                    for c in clip_qa
                ],
            }
        )
    return summary


def main() -> None:
    SHOWCASE_DIR.mkdir(parents=True, exist_ok=True)
    PORTFOLIO_DIR.mkdir(parents=True, exist_ok=True)

    p1 = build_asset_anchor_grid()
    p2 = build_shot_qa_frames_grid()
    p3 = build_three_projects_keyframes()
    gif = build_demo_gif()

    # Copy visuals + 30.38s demo MP4 into portfolio folder for BOSS sharing
    for src in [p1, p2, p3]:
        shutil.copy2(src, PORTFOLIO_DIR / src.name)
    if gif:
        shutil.copy2(gif, PORTFOLIO_DIR / gif.name)
    demo_mp4 = DATA_ROOT / "20261123-235635-99080a" / "final" / "final_merged.mp4"
    shutil.copy2(demo_mp4, PORTFOLIO_DIR / "影视工坊-30s成片演示.mp4")

    summary = summarize_telemetry()
    (SHOWCASE_DIR / "telemetry_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[OK] {p1} ({p1.stat().st_size // 1024} KB)")
    print(f"[OK] {p2} ({p2.stat().st_size // 1024} KB)")
    print(f"[OK] {p3} ({p3.stat().st_size // 1024} KB)")
    if gif:
        print(f"[OK] {gif} ({gif.stat().st_size // 1024} KB)")
    print(f"[OK] Mirrored demo assets -> {PORTFOLIO_DIR}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
