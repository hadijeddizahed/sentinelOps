# Day 08: Agent Architecture & ReAct Patterns

**Phase:** Week 2 — Agentic AI & Multi-Agent Systems (Start of Week 2)  
**Focus:** ReAct (`Reasoning + Acting`) Loops from Scratch, Structured Thought/Action Cycles, Loop & Cycle Guardrails, Stopping Conditions, and State Machines vs. Agent Loops

---

## 1. Executive Summary & Why This Matters

Welcome to **Week 2: Agentic AI & Multi-Agent Systems**!

In Week 1, you built the **SentinelOps Knowledge Intelligence Engine** (structured parsing, typed tools, hybrid Qdrant + BM25 search, Cross-Encoder reranking, NetworkX Graph RAG, and quantitative evaluation). Every Week 1 operation was a **single-shot deterministic pipeline**.

Real incident investigation is **iterative and adaptive**:
- You observe a high-latency alert on `orders-db-aurora`.
- You query CloudWatch metrics (`DatabaseConnections = 498/500`).
- Because connections are saturated, you *adapt* and inspect `check_database_pool(inspect_target="connection_slots")`, discovering 342 `idle_in_transaction` sockets.
- You check `lock_waits` to identify the blocking PID.
- Only *after* gathering concrete evidence do you synthesize a root-cause diagnosis and propose a safe remediation.

Before we touch **LangGraph** on Day 9, you will build a **ReAct (Reasoning + Acting) agent completely from scratch in pure Python**, wired directly into our Day 2 `StructuredOutputParser` and Day 3 `ToolRegistry`. Building the loop by hand teaches you *every* failure mode—infinite tool cycles, context explosion, hallucinated tool calls, and premature termination—so you will understand exactly *why* LangGraph's state-machine abstractions exist.

---

## 2. Learning Objectives

By the end of today, you will understand and be able to:
1. **Explain the ReAct Cognitive Loop (Yao et al., 2022):**
   $$\text{Prompt + History} \longrightarrow \text{Thought} \longrightarrow \text{Action (Tool + Args)} \longrightarrow \text{Observation} \longrightarrow \dots \longrightarrow \text{Final Answer}$$
2. **Replace Fragile Regex Parsing with Structured ReAct Steps:** Use our Day 2 Pydantic contracts (`AgentStep`) so the LLM emits a strictly typed decision (`CALL_TOOL` or `FINAL_ANSWER`) instead of brittle `Action: foo[bar]` string regexes.
3. **Implement Production Loop Guardrails:**
   - **Max-Step Budget (`max_steps`):** Hard termination ceiling preventing runaway token spend.
   - **Action Deduplication / Cycle Guard:** Hash `(tool_name, canonical_args_json)`—if the agent repeats an identical failing or redundant call, intercept it and inject a steering reflection observation.
   - **Safety Boundary Enforcement:** Pass `allow_mutations=False` during diagnostic investigation so a ReAct loop can *read* telemetry freely while being strictly blocked from mutating production infrastructure without human approval.
   - **Observation Context Pruning:** Truncate oversized tool outputs to protect the KV cache and prevent "lost in the middle" degradation (Day 1 lesson).
4. **Contrast Simple ReAct Loops vs. Deterministic Workflows / State Machines:** Know *when* an open-ended agent loop is the right architecture and *when* a deterministic graph (Day 9) is safer and cheaper.

---

## 3. Technical Deep-Dive

### A. Structured ReAct Execution Loop

```
[ Incident Goal + Available Tool Schemas (from Day 3 ToolRegistry) ]
                           │
                           ▼
            ┌──────────────────────────────┐
            │     Step t <= max_steps?     │──(No)──► [ Graceful Timeout Escalation ]
            └──────────────┬───────────────┘
                           │ (Yes)
                           ▼
            [ LLM Emits Typed AgentStep ]
             (Parsed via Day 2 StructuredOutputParser)
                           │
            ┌──────────────┴───────────────┐
            ▼                              ▼
   action == "FINAL_ANSWER"       action == "CALL_TOOL"
            │                              │
            ▼                              ▼
  [ Return AgentRunResult ]     [ Duplicate Action Guard? ]
                                  ├──(Repeated)──► Inject Steering Reflection
                                  └──(New)───────► [ Day 3 ToolRegistry.execute() ]
                                                    (allow_mutations=False)
                                                          │
                                                          ▼
                                                 [ Pruned Observation ]
                                                          │
                                                          └───► Append to Trajectory & Loop
```

### B. Workflows vs. Agents (Anthropic's Core Architectural Distinction)

| Dimension | Deterministic Workflow | Autonomous Agent (ReAct Loop) |
|---|---|---|
| **Control Flow** | Predefined in Python code (`Step A -> Step B -> Step C`). | Dynamically chosen by the LLM at runtime based on observations. |
| **Predictability & Cost** | 100% predictable latency, token budget, and audit trail. | Variable steps, variable cost, risk of loops or premature stops. |
| **Best Used For** | Mandatory compliance checks, PII redaction, RAG retrieval, approval gates. | Open-ended root-cause investigation where the next diagnostic check depends on what the previous tool returned. |
| **SentinelOps Hybrid Design** | **LangGraph outer skeleton** guarantees triage $\to$ investigation $\to$ policy check $\to$ HITL gate. | **Specialist ReAct sub-agents** run *inside* bounded investigation nodes with strict step limits and read-only tool scopes. |

### C. Why Classic Regex ReAct Breaks in Production
Early ReAct tutorials parsed raw text with `re.search(r"Action:\s*(\w+)\[(.*?)\]", text)`. In real SRE environments, tool arguments contain nested JSON, brackets, SQL queries, and newlines—regex breaks constantly. By forcing each ReAct turn into a Pydantic `ReActDecision` schema validated by our Day 2 `StructuredOutputParser`, every thought, tool name, and argument dictionary is **type-checked before execution**.

---

## 4. Curated Learning Resources

### High-Impact YouTube Lectures
1. **Harrison Chase (LangChain) — "ReAct: Synergizing Reasoning and Acting in Language Models"**
   - **URL:** https://www.youtube.com/watch?v=Eug2clsLTFs
   - **Channel:** LangChain
   - *Why watch:* Crisp breakdown of the original ReAct paper, why interleaving reasoning traces reduces hallucination compared to Act-only or Chain-of-Thought-only prompting.
2. **Simon Willison / AI Engineering — "Building Effective AI Agents (From Scratch to Production)"**
   - **URL:** https://www.youtube.com/watch?v=kJLiOGle3Lw
   - **Channel:** AI Engineer / Anthropic Patterns
   - *Why watch:* Explains Anthropic's seminal *Building Effective Agents* taxonomy—workflows vs. agents, tool design, and stopping conditions.
3. **Sam Witteveen — "Building a ReAct Agent from Scratch in Python"**
   - **URL:** https://www.youtube.com/watch?v=hKVhRA9kfeM
   - **Channel:** Sam Witteveen
   - *Why watch:* Practical walkthrough of the manual thought-action-observation loop, scratchpad formatting, and loop termination.

### Official Documentation & Papers
- **Yao et al. (2022):** *ReAct: Synergizing Reasoning and Acting in Language Models* (https://arxiv.org/abs/2210.03629)
- **Anthropic Engineering Blog:** *Building Effective Agents* (https://www.anthropic.com/engineering/building-effective-agents) — **Must-read** industry reference on when to use workflows vs. autonomous agents.

---

## 5. Hands-on Guided Exercise (Conceptual Prototype)

Here is the core structure of a **schema-validated ReAct loop** with duplicate-call protection:

```python
import json
from typing import Any, Dict, Literal, Optional
from pydantic import BaseModel, Field

class ReActDecision(BaseModel):
    thought: str = Field(min_length=5, description="Reasoning trace based on prior observations")
    decision_type: Literal["CALL_TOOL", "FINAL_ANSWER"]
    tool_name: Optional[str] = None
    tool_arguments: Dict[str, Any] = Field(default_factory=dict)
    final_answer: Optional[str] = None

def canonical_action_key(tool_name: str, args: Dict[str, Any]) -> str:
    """Deterministic fingerprint for detecting repeated identical tool calls."""
    return f"{tool_name}:{json.dumps(args, sort_keys=True)}"

if __name__ == "__main__":
    k1 = canonical_action_key("query_cloudwatch_metrics", {"metric": "CPU", "resource": "db-1"})
    k2 = canonical_action_key("query_cloudwatch_metrics", {"resource": "db-1", "metric": "CPU"})
    assert k1 == k2
    print("Identical canonical action fingerprint:", k1)
```

---

## 6. SentinelOps Core Implementation Plan (What We Will Code)

When you are ready to code, we will implement this step-by-step:
- **Step 1:** Define the typed ReAct trajectory & stopping models in **`app/agents/react_agent.py`**:
  - `ReActDecision` (strict Pydantic model with `@model_validator` guaranteeing `tool_name` is present when `decision_type == "CALL_TOOL"` and `final_answer` is present when `decision_type == "FINAL_ANSWER"`).
  - `ReActTraceStep` (captures `step_number`, `thought`, `tool_name`, `tool_arguments`, `tool_status`, `observation`, `latency_ms`).
  - `AgentRunResult` (captures `status`: `"COMPLETED" | "MAX_STEPS_EXCEEDED" | "PARSE_FAILED"`, `final_answer`, `steps`, `total_steps`, `tool_calls_made`, `blocked_actions`).
- **Step 2:** Implement **`ReActAgent`** inside **`app/agents/react_agent.py`**, integrating directly with:
  - Day 2 `StructuredOutputParser.parse_with_repair()` (so malformed LLM turns self-heal!).
  - Day 3 `ToolRegistry.execute(..., allow_mutations=False)` (so diagnostic ReAct agents cannot mutate live infrastructure!).
  - Duplicate action loop guard (`max_duplicate_calls`) and observation truncation (`max_observation_chars`) for KV cache hygiene.
- **Step 3:** Create and run comprehensive unit tests in **`tests/unit/test_react_agent.py`** verifying multi-step investigation convergence, duplicate-call cycle interception, blocked mutating tool handling, self-healing JSON turn recovery, and graceful `MAX_STEPS_EXCEEDED` termination.

---

## 7. Exit Criteria Checklist

- [ ] Understand the ReAct paper's `Thought -> Action -> Observation` loop and why interleaving reasoning reduces hallucination.
- [ ] Read Anthropic's *Building Effective Agents* distinction between deterministic workflows and autonomous agents.
- [ ] Understand why loop guardrails (`max_steps`, duplicate-call hashing, observation truncation, `allow_mutations=False`) are mandatory before running agents on real systems.
- [ ] Ready to build `app/agents/react_agent.py` step-by-step.

---

## 8. Senior AI Engineer Interview Prep

**Q1: Why does ReAct outperform pure Chain-of-Thought (CoT) prompting on operational/factual tasks?**  
*Model Answer:*  
Pure Chain-of-Thought (CoT) is **closed-book reasoning**: the model reasons exclusively inside its internal weights without external grounding, so one early hallucinated fact compounds across subsequent reasoning steps ("hallucination cascade"). ReAct interleaves reasoning traces (`Thought`) with external environment queries (`Action` $\to$ `Observation`). Each observation grounds the next reasoning step in live telemetry (e.g., actual `DatabaseConnections = 498` and `idle_in_transaction = 342`), dramatically reducing factual hallucination while retaining CoT's structured multi-step planning.

**Q2: When should you choose a deterministic workflow instead of an autonomous ReAct agent?**  
*Model Answer:*  
Always start with the **simplest deterministic workflow** that solves the problem. Use a deterministic workflow when the sequence of steps is known upfront (e.g., alert ingestion $\to$ PII redaction $\to$ hybrid RAG retrieval $\to$ schema validation $\to$ human approval gate), because workflows guarantee bounded latency, fixed token cost, and auditable execution. Reserve an autonomous ReAct loop strictly for **unpredictable diagnostic branches** where the next tool call genuinely depends on what the previous tool returned—and always wrap that loop inside a hard step budget, cycle detector, and read-only permission boundary.
