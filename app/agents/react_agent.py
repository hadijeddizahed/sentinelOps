import json
import time
from typing import Any, Callable, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator

from app.rag.structured_parser import StructuredOutputParser, StructuredParsingError
from app.tools.registry import ToolRegistry

DecisionType = Literal["CALL_TOOL", "FINAL_ANSWER"]
RunStatus = Literal["COMPLETED", "MAX_STEPS_EXCEEDED", "PARSE_FAILED"]

class ReActDecision(BaseModel):
    """Structured output contract emitted by the LLM on each ReAct turn."""

    thought: str = Field(
        min_length=5, description="Step-by-step reasoning based on prior observations"
    )
    decision_type: DecisionType = Field(
        description="Either CALL_TOOL to gather evidence or FINAL_ANSWER to conclude"
    )
    tool_name: Optional[str] = Field(
        default=None, description="Registered tool name when decision_type is CALL_TOOL"
    )
    tool_arguments: Dict[str, Any] = Field(
        default_factory=dict, description="Validated arguments for the tool"
    )
    final_answer: Optional[str] = Field(
        default=None,
        description="Root-cause conclusion when decision_type is FINAL_ANSWER",
    )

    @model_validator(mode="after")
    def validate_decision_fields(self) -> "ReActDecision":
        if self.decision_type == "CALL_TOOL" and not (
            self.tool_name and self.tool_name.strip()
        ):
            raise ValueError(
                "tool_name must be provided when decision_type is 'CALL_TOOL'"
            )
        if self.decision_type == "FINAL_ANSWER" and not (
            self.final_answer and self.final_answer.strip()
        ):
            raise ValueError(
                "final_answer must be provided when decision_type is 'FINAL_ANSWER'"
            )
        return self

class ReActTraceStep(BaseModel):
    """Structured audit record for a single ReAct Thought -> Action -> Observation turn."""

    step_number: int
    thought: str
    decision_type: DecisionType
    tool_name: Optional[str] = None
    tool_arguments: Dict[str, Any] = Field(default_factory=dict)
    tool_status: Optional[str] = None
    observation: Optional[str] = None
    duplicate_blocked: bool = False
    latency_ms: float = 0.0



class AgentRunResult(BaseModel):
    """Complete execution outcome and trajectory trace of a ReAct agent run."""

    goal: str
    status: RunStatus
    final_answer: str
    steps: List[ReActTraceStep] = Field(default_factory=list)
    total_steps: int = 0
    tool_calls_made: int = 0
    blocked_actions: List[str] = Field(default_factory=list)
    error: Optional[str] = None
    
class ReActConfig(BaseModel):
    """Operational safety and resource guardrails for ReAct execution."""

    max_steps: int = Field(
        default=6, ge=1, le=25, description="Hard ceiling on reasoning/tool iterations"
    )
    max_duplicate_calls: int = Field(
        default=1,
        ge=1,
        le=5,
        description="Max times an identical (tool_name, args) call may execute before cycle interception",
    )
    max_observation_chars: int = Field(
        default=1500,
        ge=100,
        description="Truncate oversized tool outputs to protect KV cache and context budget",
    )
    max_parse_retries: int = Field(
        default=2, ge=0, le=5, description="Self-healing JSON retries per turn"
    )
    allow_mutations: bool = Field(
        default=False,
        description="Never allow MUTATING tools during autonomous investigation without explicit HITL approval",
    )

class ReActAgent:
    """Pure-Python schema-validated ReAct (Reasoning + Acting) investigation agent."""

    def __init__(self,
                 tool_registry: ToolRegistry,
                 llm_fn: Callable[[str], str],
                 config: Optional[ReActConfig] = None,
                 system_role: str = "SentinelOps Autonomous SRE Investigator"
                 ) -> None:
        self.tool_registry = tool_registry
        self.llm_fn = llm_fn
        self.config = config or ReActConfig()
        self.system_role = system_role

    @staticmethod
    def canonical_action_key(tool_name: str, arguments: Dict[str, Any]) -> str:
        """Deterministic fingerprint for detecting repeated identical tool invocations."""
        return f"{tool_name}:{json.dumps(arguments, sort_keys=True, default=str)}"

    def _truncate_observation(self, observation: str) -> str:
        """Bound observation length to protect KV cache and prevent context overflow."""
        limit = self.config.max_observation_chars
        if len(observation) <= limit:
            return observation
        return (
            observation[:limit]
            + f"\n... [TRUNCATED to {limit} chars for context hygiene]"
        )

    def build_prompt(
        self,
        goal: str,
        steps: List[ReActTraceStep],
        context: Optional[str] = None,
    ) -> str:
        """Build the structured ReAct prompt containing tools, optional RAG context, and trajectory."""
        tools_json = json.dumps(self.tool_registry.get_tool_schemas(), indent=2)
        decision_schema = json.dumps(ReActDecision.model_json_schema(), indent=2)

        sections: List[str] = [
            f"ROLE: {self.system_role}",
            f"INCIDENT GOAL: {goal}",
        ]

        if context:
            sections.append(f"=== GROUNDING CONTEXT (GRAPH RAG) ===\n{context}")

        sections.append(f"=== AVAILABLE TOOLS ===\n{tools_json}")
        sections.append(f"=== REQUIRED OUTPUT JSON SCHEMA ===\n{decision_schema}")

        if steps:
            scratchpad_lines = ["=== INVESTIGATION SCRATCHPAD (PRIOR STEPS) ==="]
            for s in steps:
                scratchpad_lines.append(f"Step {s.step_number} Thought: {s.thought}")
                if s.tool_name:
                    scratchpad_lines.append(
                        f"Step {s.step_number} Action: {s.tool_name}({json.dumps(s.tool_arguments, sort_keys=True)})"
                    )
                if s.observation:
                    scratchpad_lines.append(f"Step {s.step_number} {s.observation}")
            sections.append("\n".join(scratchpad_lines))

        sections.append(
            "INSTRUCTION: Reason carefully based on the observations above. "
            "Emit ONLY a valid JSON object matching ReActDecision. "
            "Use CALL_TOOL to gather missing telemetry, or FINAL_ANSWER once root cause is verified."
        )
        return "\n\n".join(sections)

    def run(self, goal: str, context: Optional[str] = None) -> AgentRunResult:
        """Execute the bounded ReAct loop until FINAL_ANSWER, PARSE_FAILED, or MAX_STEPS_EXCEEDED."""
        steps: List[ReActTraceStep] = []
        seen_actions: Dict[str, int] = {}
        blocked_actions: List[str] = []
        tool_calls_made = 0

        for step_num in range(1, self.config.max_steps + 1):
            turn_start = time.perf_counter()
            prompt = self.build_prompt(goal=goal, steps=steps, context=context)

            # 1. Invoke LLM & parse with Day 2 self-healing reflection loop
            raw_response = self.llm_fn(prompt)
            try:
                decision, _ = StructuredOutputParser.parse_with_repair(
                    raw_text=raw_response,
                    schema=ReActDecision,
                    repair_llm_fn=self.llm_fn,
                    max_retries=self.config.max_parse_retries,
                )
            except StructuredParsingError as exc:
                return AgentRunResult(
                    goal=goal,
                    status="PARSE_FAILED",
                    final_answer="Investigation aborted due to unrecoverable LLM schema failure.",
                    steps=steps,
                    total_steps=len(steps),
                    tool_calls_made=tool_calls_made,
                    blocked_actions=blocked_actions,
                    error=str(exc),
                )

            # 2. Check stopping condition: FINAL_ANSWER
            if decision.decision_type == "FINAL_ANSWER":
                elapsed_ms = (time.perf_counter() - turn_start) * 1000.0
                steps.append(
                    ReActTraceStep(
                        step_number=step_num,
                        thought=decision.thought,
                        decision_type="FINAL_ANSWER",
                        latency_ms=elapsed_ms,
                    )
                )
                return AgentRunResult(
                    goal=goal,
                    status="COMPLETED",
                    final_answer=decision.final_answer or "",
                    steps=steps,
                    total_steps=len(steps),
                    tool_calls_made=tool_calls_made,
                    blocked_actions=blocked_actions,
                )

            # 3. Handle CALL_TOOL with cycle guard + Day 3 ToolRegistry safety scopes
            tool_name = decision.tool_name or ""
            tool_args = decision.tool_arguments
            action_key = self.canonical_action_key(tool_name, tool_args)

            if seen_actions.get(action_key, 0) >= self.config.max_duplicate_calls:
                blocked_actions.append(f"DUPLICATE:{action_key}")
                steering_obs = (
                    f"Observation: [Cycle Guard] You already invoked '{tool_name}' with identical "
                    f"arguments {json.dumps(tool_args, sort_keys=True)}. Do NOT repeat identical calls. "
                    "Use a different diagnostic tool or emit FINAL_ANSWER based on gathered evidence."
                )
                elapsed_ms = (time.perf_counter() - turn_start) * 1000.0
                steps.append(
                    ReActTraceStep(
                        step_number=step_num,
                        thought=decision.thought,
                        decision_type="CALL_TOOL",
                        tool_name=tool_name,
                        tool_arguments=tool_args,
                        tool_status="DUPLICATE_BLOCKED",
                        observation=steering_obs,
                        duplicate_blocked=True,
                        latency_ms=elapsed_ms,
                    )
                )
                continue

            seen_actions[action_key] = seen_actions.get(action_key, 0) + 1
            tool_calls_made += 1

            tool_result = self.tool_registry.execute(
                tool_name=tool_name,
                arguments=tool_args,
                allow_mutations=self.config.allow_mutations,
            )

            if tool_result.status == "PERMISSION_DENIED":
                blocked_actions.append(f"PERMISSION_DENIED:{tool_name}")

            pruned_obs = self._truncate_observation(tool_result.observation)
            elapsed_ms = (time.perf_counter() - turn_start) * 1000.0
            steps.append(
                ReActTraceStep(
                    step_number=step_num,
                    thought=decision.thought,
                    decision_type="CALL_TOOL",
                    tool_name=tool_name,
                    tool_arguments=tool_args,
                    tool_status=tool_result.status,
                    observation=pruned_obs,
                    latency_ms=elapsed_ms,
                )
            )

        # 4. Hard stopping ceiling reached -> graceful escalation summary
        return AgentRunResult(
            goal=goal,
            status="MAX_STEPS_EXCEEDED",
            final_answer=(
                f"Reached max investigation budget ({self.config.max_steps} steps) without final "
                "convergence. Escalating collected trajectory to human on-call SRE."
            ),
            steps=steps,
            total_steps=len(steps),
            tool_calls_made=tool_calls_made,
            blocked_actions=blocked_actions,
        )
        

    