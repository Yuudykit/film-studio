"""Bounded, grammar-constrained ReAct orchestrator tailored for 9B local VLMs."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable

from .models import Phase, Stage
from .store import ProjectStore
from .tools import ToolRegistry
from .vlm_client import VLMClient


@dataclass
class ReActStepRecord:
    """Single Thought -> Action -> Observation step inside a bounded ReAct run."""

    step: int
    thought: str
    action: str
    action_reason: str
    ok: bool
    observation: str


@dataclass
class ReActRunResult:
    """Outcome summary returned by BoundedReActAgent.run."""

    completed: bool
    steps: list[ReActStepRecord] = field(default_factory=list)
    summary: str = ""


REACT_SYSTEM_PROMPT = """你是本地制片系统的受控规划调度代理（Bounded ReAct Agent）。
你的职责是在当前阶段内按顺序决定下一步应该调用的工具，直到满足本阶段目标后选择 "finish"。

严格规则：
1. 只能从给定白名单 action 枚举中选择工具或 "finish"。
2. 每次只推进一个动作；若某一步已经成功生成产物，请勿重复调用同一工具，直接推进下一步或选择 "finish"。
3. 若还没有生成必须的产物，不要提前选择 "finish"。
4. params_json 必须是一个合法的 JSON 对象字符串（通常传 "{}" 即可，系统会自动注入当前 project_id；若有补充说明可传 {"focus_notes": "..."} 或 {"revision_notes": "..."}）。
5. 仅输出严格符合 JSON Schema 的 JSON。"""


class BoundedReActAgent:
    """Executes up to max_steps of Thought -> Action -> Observation within one Phase."""

    def __init__(
        self,
        *,
        vlm: VLMClient,
        tools: ToolRegistry,
        store: ProjectStore,
        max_steps: int = 6,
    ) -> None:
        self.vlm = vlm
        self.tools = tools
        self.store = store
        self.max_steps = max(1, max_steps)

    @staticmethod
    def _build_step_schema(allowed_tool_names: list[str]) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "thought": {"type": "string"},
                "action": {
                    "type": "string",
                    "enum": [*allowed_tool_names, "finish"],
                },
                "action_reason": {"type": "string"},
                "params_json": {"type": "string"},
            },
            "required": ["thought", "action", "action_reason", "params_json"],
            "additionalProperties": False,
        }

    @staticmethod
    def _parse_params_json(raw: str) -> dict[str, Any]:
        text = (raw or "").strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        return {}

    def run(
        self,
        *,
        project_id: str,
        phase: Phase,
        stage: Stage,
        goal: str,
        allowed_tool_names: list[str],
        state_digest_fn: Callable[[], str],
        is_goal_satisfied_fn: Callable[[], tuple[bool, str]],
        extra_context: str = "",
        image_paths: list[Path] | None = None,
    ) -> ReActRunResult:
        """Run bounded ReAct steps until goal satisfied or max_steps exhausted."""
        step_schema = self._build_step_schema(allowed_tool_names)
        tool_catalog_lines = []
        for tname in allowed_tool_names:
            spec = self.tools.get(tname)
            tool_catalog_lines.append(f"- {spec.name}: {spec.description}")
        tool_catalog = "\n".join(tool_catalog_lines)

        steps: list[ReActStepRecord] = []
        succeeded_calls: set[tuple[str, str]] = set()
        recent_observations: list[str] = []

        for step_num in range(1, self.max_steps + 1):
            digest = state_digest_fn()
            history_block = "\n".join(recent_observations[-3:]) if recent_observations else "（尚无历史步骤）"
            user_text = (
                f"【当前目标】\n{goal}\n\n"
                f"【可用工具白名单】\n{tool_catalog}\n- finish: 当本阶段所有必需产物都已就绪时结束本阶段。\n\n"
                f"【当前项目状态摘要】\n{digest}\n\n"
                f"【最近步骤观察】\n{history_block}\n"
            )
            if extra_context:
                user_text += f"\n【补充约束】\n{extra_context}\n"
            user_text += f"\n当前是第 {step_num}/{self.max_steps} 步，请输出下一步决策 JSON。"

            decision = self.vlm.chat_json(
                system_prompt=REACT_SYSTEM_PROMPT,
                user_text=user_text,
                schema_name="react_step_decision",
                json_schema=step_schema,
                image_paths=image_paths if step_num == 1 else None,
                temperature=0.25,
                max_tokens=500,
            )

            thought = str(decision.get("thought", "")).strip()
            action = str(decision.get("action", "")).strip()
            action_reason = str(decision.get("action_reason", "")).strip()
            params = self._parse_params_json(str(decision.get("params_json", "{}")))

            if action == "finish":
                satisfied, reason = is_goal_satisfied_fn()
                if satisfied:
                    rec = ReActStepRecord(
                        step=step_num,
                        thought=thought,
                        action="finish",
                        action_reason=action_reason,
                        ok=True,
                        observation=reason,
                    )
                    steps.append(rec)
                    self.store.record_event(
                        project_id,
                        "react.finished",
                        {"stage": stage.value, "steps": step_num, "summary": reason},
                    )
                    return ReActRunResult(completed=True, steps=steps, summary=reason)

                obs = f"暂不能 finish，尚缺必要产物：{reason}。请继续调用对应工具补齐。"
                steps.append(
                    ReActStepRecord(
                        step=step_num,
                        thought=thought,
                        action="finish",
                        action_reason=action_reason,
                        ok=False,
                        observation=obs,
                    )
                )
                recent_observations.append(f"Step {step_num} [finish -> rejected]: {obs}")
                self.store.record_event(
                    project_id,
                    "react.step",
                    {
                        "step": step_num,
                        "stage": stage.value,
                        "action": "finish",
                        "thought": thought[:200],
                        "ok": False,
                    },
                )
                continue

            params.setdefault("project_id", project_id)
            norm_key = (action, json.dumps(params, sort_keys=True, ensure_ascii=False))

            if norm_key in succeeded_calls:
                satisfied, missing = is_goal_satisfied_fn()
                obs = (
                    f"工具 '{action}' 已在前面成功执行过，无需重复调用。"
                    + ("所有目标均已满足，下一步请调用 finish。" if satisfied else f"当前还缺：{missing}")
                )
                steps.append(
                    ReActStepRecord(
                        step=step_num,
                        thought=thought,
                        action=action,
                        action_reason=action_reason,
                        ok=False,
                        observation=obs,
                    )
                )
                recent_observations.append(f"Step {step_num} [{action} -> skipped duplicate]: {obs}")
                continue

            res = self.tools.invoke(
                action,
                params,
                allowed_phase=phase,
                project_store=self.store,
                project_id=project_id,
                stage=stage,
                thought=thought,
            )

            obs_text = (
                json.dumps(res.output, ensure_ascii=False)[:320]
                if res.ok
                else f"ERROR: {res.error}"
            )
            if res.ok:
                succeeded_calls.add(norm_key)

            steps.append(
                ReActStepRecord(
                    step=step_num,
                    thought=thought,
                    action=action,
                    action_reason=action_reason,
                    ok=res.ok,
                    observation=obs_text,
                )
            )
            recent_observations.append(
                f"Step {step_num} [{action} -> {'ok' if res.ok else 'error'}]: {obs_text}"
            )
            self.store.record_event(
                project_id,
                "react.step",
                {
                    "step": step_num,
                    "stage": stage.value,
                    "action": action,
                    "thought": thought[:200],
                    "ok": res.ok,
                },
            )

        satisfied, summary = is_goal_satisfied_fn()
        return ReActRunResult(completed=satisfied, steps=steps, summary=summary)
