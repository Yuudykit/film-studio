# Film Studio (AI 影视全自动制片工坊)

一个面向多模态 AI 制片的工程化自动制片平台与 Web 工作台：支持**自由创意 → 需求澄清 → 角色/场景/道具视觉设定 → 剧本与分镜拆解 → 首帧合成 / 尾帧接力 → MiniMax H3 / ComfyUI 音视频生成 → VLM 视觉质检评分 → FFmpeg 成片合成**的完整闭环，并内置**图片工坊**、**可复用资产库**与**全流程 AI 导演助手 (Director Copilot)**。

## 效果演示（单卡 RTX 5080 16GB 实测）

> 3 次端到端跑通 **30.38s 成片（960×544，含 FFmpeg `loudnorm`）** ｜ 资产质检首轮 **7/8 通过**、失败道具自动回滚 2 次后 **8/8 通过** ｜ **67 项单元测试（GitHub Actions CI）** ｜ 详见 [实测与 VLM 质检报告](docs/EVAL_REPORT.md) 与 [工程决策与排障笔记](docs/ENGINEERING_NOTES.md)。

![30.38s 成片动态预览](docs/showcase/demo_preview.gif)

| 资产圣经锚点与自动回滚闭环 | 成片抽帧 VLM 质检与诚实 Badcase |
| :---: | :---: |
| ![资产锚点与质检](docs/showcase/asset_anchor_grid.png) | ![成片抽帧质检](docs/showcase/shot_qa_frames_grid.png) |

## 核心特性

- **双工作流模式**：
  - **完整电影制片管线 (`full_pipeline`)**：剧本、资产设定图（角色/场景/剧情核心道具）、分镜首帧合成、VLM 0–10 视觉质检与自动重抽、视频渲染与成片剪辑。
  - **H3 极速直出模式 (`h3_direct`)**：保留人物/场景/道具视觉锚定以防主体漂移，直出提示词与多参考图视频渲染。
- **全流程 VLM 监督与导演记忆**：
  - 支持云端 OpenAI 兼容多模态 API（及可选本地 `llama-server`）。
  - 持久化 `DirectorMemory` 与 `DirectorCopilot` 侧栏对话，支持跨阶段上下游一致性审查、单镜关键帧质检、成片片段抽帧质检 (`0–10` 评分) 与独立图片工坊质检。
- **可插拔生成后端与显存/内存守护**：
  - 生图后端：`Qwen2.1-Turbo`、`MOSS-Image`（通过 ComfyUI API）。
  - 视频后端：`MiniMax H3`（`ReferenceToVideo` / `AddGuide` 尾帧接力）。
  - `ResourceOrchestrator`：16GB VRAM / 32GB RAM 安全阈值保护与按阶段调度。
- **代码与数据彻底隔离**：
  - 代码仓库仅包含源码、测试与 `config.example.json`。
  - 运行期生成的项目数据、资产库、图片工坊产物与日志默认隔离在仓库同级的 `../data/` 目录中（可通过环境变量 `FILM_STUDIO_DATA_DIR` 或本地 `config.json` 自定义）。

## 目录结构（代码与数据隔离）

```text
workspace/
├── film-studio/            # 本 Git 仓库（纯代码、Web UI、测试与配置模板）
│   ├── film_studio/        # 核心后端与流水线模块 + Web 前端 (film_studio/web/)
│   ├── tests/              # 单元测试套件
│   ├── config.example.json # 脱敏配置模板（复制为 config.json 后使用）
│   └── studio.py           # CLI 与 Web 服务入口
├── data/                   # 默认隔离数据目录（完全脱离 Git 仓库）
│   ├── projects/           # 影片项目工程与成片产物
│   ├── library/            # 可复用角色/场景/道具资产库
│   ├── image_studio/       # 独立图片工坊历史与临时参考图
│   └── logs/               # 运行日志
└── runtime/                # 外部便携运行环境（ComfyUI、FFmpeg 等）
```

## 快速开始

### 1. 安装依赖

建议使用 Python 3.10+（或直接复用 ComfyUI 便携包自带的 `python_embeded`）：

```bash
pip install -r requirements.txt
```

并确保系统或 `../runtime/ffmpeg/bin/` 下存在 `ffmpeg` / `ffprobe`，且本地或局域网内可访问 ComfyUI（默认 `http://127.0.0.1:8188`）。

### 2. 初始化配置

复制模板生成本地配置（`config.json` 已被 `.gitignore` 忽略，不会误提交密钥）：

```bash
cp config.example.json config.json
```

在 `config.json` 中填入你的 OpenAI 兼容 VLM/LLM `base_url`、`model` 与 `api_key`（或者设置环境变量 `FILM_STUDIO_LLM_API_KEY`）。

如需自定义数据隔离目录，可在运行前设置环境变量：

```bash
# Windows PowerShell
$env:FILM_STUDIO_DATA_DIR="E:\FilmStudioData"
```

### 3. 启动服务与自检

```bash
# 检查运行环境与隔离路径
python studio.py --status

# 查看已隔离的项目列表
python studio.py --projects

# 启动 Web 工作台（默认 http://127.0.0.1:11438）
python studio.py --serve --port 11438
```

Windows 用户也可直接双击 `01-启动影视工坊服务.bat`。

## 运行测试

```bash
python -m unittest discover -s tests -v
```
