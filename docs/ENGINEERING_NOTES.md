# 工程决策与排障笔记（Engineering Notes）

本文用直白语言记录 **影视工坊** 最核心的 4 个架构取舍与真实排障经历，方便复现与技术讨论。

---

## 1. 为什么主流程用「5 阶段状态机」，而不是纯自由 ReAct Agent？

- **踩过的痛点**：视频生成涉及昂贵的长耗时任务（单镜约 2~3 分钟），如果让自由 ReAct Agent 自己决定下一步调哪个工具，极易出现跳过资产定妆直接出视频、反复调用规划工具浪费 Token、或者失败后无限重抽。
- **取舍方案**：
  - 宏观上用 **Phase A–E 有限状态机**（意图 → 规划 → 资产生成 → 资产质检 → 人工闸门 → 分镜 → 首帧/渲染 → 合成）锁死依赖顺序，并支持断点续跑与单镜重抽；
  - 仅在 `PHASE_A_PLAN` 等可控子阶段使用 `BoundedReActAgent`，严格限制**工具白名单 + JSON Schema + `max_steps`**；
  - 在 `GATE_INTENT / GATE_ASSETS / GATE_SHOTS` 保留人工闸门，避免错误资产一路烧掉十几分钟 GPU 算力。
- **实测证据**：Run 3 资产质检发现 `prop_01` 失败后，状态机精准回滚至 `PHASE_B_ASSETS` 两次，已通过的角色和空镜仅耗时 **3~4 ms** 直接跳过，避免无效重绘。

---

## 2. 单卡 16GB VRAM / 32GB RAM 怎么跑多模型不爆显存（OOM）？

- **约束现实**：本地机器是单张 RTX 5080（16GB 显存）+ 32GB 内存，同时常驻 VLM、生图模型（Qwen2.1-Turbo / MOSS）和视频模型（MiniMax H3）必然 OOM。
- **设计方案（`ResourceOrchestrator` Phase-Aware 互斥调度）**：
  - 按阶段切换显存占主：`ensure_vlm_phase()`（视觉/文本审校）→ `ensure_comfy_phase("image" | "video")`（ComfyUI 生图/生视频前释放闲置显存）→ `ensure_cpu_phase()`（FFmpeg 合成前释放 GPU 资源）；
  - 配合显存/内存阈值探测与自动清理，保证 3 条 30.38s 成片全程串行稳定跑通，无一次 OOM 崩溃。

---

## 3. 真实底层 Bug：`ComfyUI-GGUF` 的 `GGMLTensor.clone()` 原地覆写问题

- **背景**：早期接入量化视频/图像模型时使用 `ComfyUI-GGUF` 扩展，遇到推理输出异常或张量状态被污染。
- **定位思路**：从模型输出异常反查调用链，锁定 `GGMLTensor.clone()` 在特定路径下出现原地覆写行为，污染了下游复用同一份权重/张量的节点状态。
- **解决**：修复 `clone()` 语义隔离后，多节点图推理稳定性恢复（注：当前仓库已将主视频后端切换/统一至 `MiniMax H3 Ref2V / AddGuide`，保留该记录反映排障经验）。

---

## 4. 本轮代码审计新发现：`PROP_QA` 百分制评分漂移 Bug

- **发现路径**：复盘 Run 3 的 `events.jsonl` 时发现，角色/场景评分均为 `7~8`，唯独道具 `prop_01` 三轮返回了 **`80 → 76 → 90`**。
- **根因**：`PROP_QA_SYSTEM_PROMPT` 漏写了「0~10 分制」，导致模型自行按百分制打分。
- **修复**：
  1. 在 `film_studio/prompts.py` 明确写死 `0~10 分制（严禁百分制）`；
  2. 在 `film_studio/phase_bc.py` 新增 `normalize_qa_score()` 防御函数（检测到 `10 < x <= 100` 打 warning 并按 `round(x / 10)` 归一化到 `[0, 10]`，覆盖 `None`/bool/NaN/越界值），统一接入角色、场景、道具、首帧与成片质检；
  3. 在 `tests/test_props_and_qa.py` 新增单测验证 Prompt 规范与 `80/76/90/64` 等真实漂移值。

---

## 5. 为什么成片自动重试默认设为 `0`，而资产自动重试设为 `2`？

- **成本量级差异**：单张静态定妆图仅需 `~10s`，失败自动回滚重绘 2 次完全划算（Run 3 中 `prop_01` 仅耗 ~22s 就把资产拉到 `8/8`）；而单段 10s H3 视频渲染需 `140~180s` 且单卡串行，若对复杂长镜无脑开启自动重试，3 个镜头就可能额外烧掉 15 分钟显存且仍受限于单段时长瓶颈。
- **折中方案**：`VLMConfig.max_clip_retries` 默认 `0`（仅产出 VLM 报告供 Web 导演台人工一键单镜重抽），支持通过 API/配置显式设为 `1..2`；开启后自动执行「覆盖式修正提示词 → 递增 seed 重抽 → 遇退化自动回退最高分成片与尾帧」，并实时同步内存与持久化状态（避免后续 `save_storyboard` 覆写 QA 分数）。

---

## 6. 代码与数据/密钥隔离规范（开源前安全检查）

- `config.json`（含本地 API Key）与 `.env*` 已列入 `.gitignore`，仓库内仅提供脱敏的 `config.example.json`；
- 运行期项目产物、参考图与成片默认隔离在仓库同级 `../data/`，仅允许 `docs/showcase/*.png` 与 `docs/showcase/*.gif` 作为精选脱敏演示素材入库；
- 推送 GitHub 前建议再执行一次关键词扫描确认无明文密钥泄露。
