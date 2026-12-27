import json
from pydantic import BaseModel

from app.agents.react_agent import ReActAgent, ReActConfig
from app.tools.infrastructure_tools import infra_registry
from app.tools.registry import ToolRegistry


def test_react_multi_step_database_investigation_converges():
    """Verify multi-step Thought -> Action -> Observation convergence on RDS outage."""
    scripted_turns = [
        json.dumps(
            {
                "thought": "Check CloudWatch DatabaseConnections metric for prod-orders-cluster.",
                "decision_type": "CALL_TOOL",
                "tool_name": "query_cloudwatch_metrics",
                "tool_arguments": {
                    "namespace": "AWS/RDS",
                    "metric_name": "DatabaseConnections",
                    "resource_id": "prod-orders-cluster",
                    "period_minutes": 5,
                },
            }
        ),
        json.dumps(
            {
                "thought": "Connections are saturated at 498/500. Inspect connection_slots for idle sockets.",
                "decision_type": "CALL_TOOL",
                "tool_name": "check_database_pool",
                "tool_arguments": {
                    "cluster_id": "prod-orders-cluster",
                    "inspect_target": "connection_slots",
                },
            }
        ),
        json.dumps(
            {
                "thought": "Evidence confirms 342 idle_in_transaction sockets exhausting 498/500 slots.",
                "decision_type": "FINAL_ANSWER",
                "final_answer": (
                    "Root cause confirmed: prod-orders-cluster reached 498/500 connections due to "
                    "342 idle_in_transaction orphaned sockets. Recommend PgBouncer socket drain."
                ),
            }
        ),
    ]
    call_idx = {"i": 0}

    def mock_llm(prompt: str) -> str:
        idx = call_idx["i"]
        call_idx["i"] += 1
        # Verify prior observation was injected into the scratchpad on subsequent turns
        if idx == 1:
            assert "CRITICAL_SATURATION" in prompt
        if idx == 2:
            assert "idle_in_transaction" in prompt
        return scripted_turns[idx]

    agent = ReActAgent(tool_registry=infra_registry, llm_fn=mock_llm)
    result = agent.run(goal="Investigate orders API database timeouts on prod-orders-cluster")

    assert result.status == "COMPLETED"
    assert result.total_steps == 3
    assert result.tool_calls_made == 2
    assert result.blocked_actions == []
    assert "342 idle_in_transaction" in result.final_answer


def test_react_duplicate_action_cycle_guard_intercepts_loop():
    """Verify identical (tool_name, args) calls are blocked by Cycle Guard even if key order differs."""
    scripted_turns = [
        json.dumps(
            {
                "thought": "Inspect pod logs for payment-ingress first.",
                "decision_type": "CALL_TOOL",
                "tool_name": "fetch_pod_logs",
                "tool_arguments": {"namespace": "production", "pod_name": "payment-ingress"},
            }
        ),
        json.dumps(
            {
                "thought": "Try fetching the exact same pod logs again with reversed dict key order.",
                "decision_type": "CALL_TOOL",
                "tool_name": "fetch_pod_logs",
                "tool_arguments": {"pod_name": "payment-ingress", "namespace": "production"},
            }
        ),
        json.dumps(
            {
                "thought": "Cycle guard reminded me I already have the OOMKilled log evidence.",
                "decision_type": "FINAL_ANSWER",
                "final_answer": "Pod payment-ingress crashed due to exit_code:137 (OOMKilled).",
            }
        ),
    ]
    call_idx = {"i": 0}

    def mock_llm(prompt: str) -> str:
        idx = call_idx["i"]
        call_idx["i"] += 1
        if idx == 2:
            assert "[Cycle Guard]" in prompt
        return scripted_turns[idx]

    agent = ReActAgent(
        tool_registry=infra_registry,
        llm_fn=mock_llm,
        config=ReActConfig(max_steps=5, max_duplicate_calls=1),
    )
    result = agent.run(goal="Investigate payment-ingress CrashLoopBackOff")

    assert result.status == "COMPLETED"
    assert result.tool_calls_made == 1  # Second identical call was blocked before execution!
    assert result.steps[1].duplicate_blocked is True
    assert result.steps[1].tool_status == "DUPLICATE_BLOCKED"
    assert any(a.startswith("DUPLICATE:fetch_pod_logs") for a in result.blocked_actions)


def test_react_blocks_mutating_tool_without_human_approval():
    """Verify ReAct diagnostic loop blocks MUTATING tools and logs them in blocked_actions."""
    scripted_turns = [
        json.dumps(
            {
                "thought": "Attempt to restart payment-ingress pod immediately without approval.",
                "decision_type": "CALL_TOOL",
                "tool_name": "restart_kubernetes_pod",
                "tool_arguments": {
                    "namespace": "production",
                    "pod_name": "payment-ingress",
                    "reason": "Mitigate OOMKilled crashloop immediately",
                },
            }
        ),
        json.dumps(
            {
                "thought": "Restart was denied because it requires human approval. Escalate plan instead.",
                "decision_type": "FINAL_ANSWER",
                "final_answer": "Action blocked by policy: requesting human SRE approval to restart payment-ingress.",
            }
        ),
    ]
    call_idx = {"i": 0}

    def mock_llm(prompt: str) -> str:
        idx = call_idx["i"]
        call_idx["i"] += 1
        if idx == 1:
            assert "[Permission Denied]" in prompt
        return scripted_turns[idx]

    agent = ReActAgent(
        tool_registry=infra_registry,
        llm_fn=mock_llm,
        config=ReActConfig(allow_mutations=False),
    )
    result = agent.run(goal="Fix crashing payment-ingress pod")

    assert result.status == "COMPLETED"
    assert result.steps[0].tool_status == "PERMISSION_DENIED"
    assert "PERMISSION_DENIED:restart_kubernetes_pod" in result.blocked_actions


def test_react_self_heals_malformed_llm_json_turn():
    """Verify Day 2 StructuredOutputParser repairs a broken ReActDecision turn automatically."""
    responses = [
        # Malformed: decision_type=CALL_TOOL but missing tool_name -> fails @model_validator
        json.dumps(
            {
                "thought": "I forgot to include the tool name in this JSON response.",
                "decision_type": "CALL_TOOL",
            }
        ),
        # Repaired turn after receiving VALIDATION ERRORS reflection prompt
        json.dumps(
            {
                "thought": "Fixed schema violation; returning verified diagnosis now.",
                "decision_type": "FINAL_ANSWER",
                "final_answer": "Self-healed structured decision succeeded.",
            }
        ),
    ]
    call_idx = {"i": 0}

    def mock_llm(prompt: str) -> str:
        idx = call_idx["i"]
        call_idx["i"] += 1
        if idx == 1:
            assert "VALIDATION ERRORS" in prompt
        return responses[idx]

    agent = ReActAgent(
        tool_registry=infra_registry,
        llm_fn=mock_llm,
        config=ReActConfig(max_parse_retries=2),
    )
    result = agent.run(goal="Verify schema self-healing")

    assert result.status == "COMPLETED"
    assert result.final_answer == "Self-healed structured decision succeeded."


def test_react_respects_max_steps_ceiling():
    """Verify agent stops gracefully with MAX_STEPS_EXCEEDED when budget runs out."""
    step_counter = {"n": 0}

    def endless_llm(prompt: str) -> str:
        step_counter["n"] += 1
        return json.dumps(
            {
                "thought": f"Calling fetch_pod_logs for pod-{step_counter['n']}.",
                "decision_type": "CALL_TOOL",
                "tool_name": "fetch_pod_logs",
                "tool_arguments": {
                    "namespace": "production",
                    "pod_name": f"worker-pod-{step_counter['n']}",
                },
            }
        )

    agent = ReActAgent(
        tool_registry=infra_registry,
        llm_fn=endless_llm,
        config=ReActConfig(max_steps=3),
    )
    result = agent.run(goal="Investigate endless mystery outage")

    assert result.status == "MAX_STEPS_EXCEEDED"
    assert result.total_steps == 3
    assert result.tool_calls_made == 3
    assert "Escalating" in result.final_answer


def test_react_truncates_oversized_observations_for_kv_cache_hygiene():
    """Verify oversized tool outputs are truncated to max_observation_chars."""
    noisy_registry = ToolRegistry()

    class DumpArgs(BaseModel):
        service: str

    @noisy_registry.register(name="dump_raw_logs", scope="READ_ONLY")
    def dump_raw_logs(args: DumpArgs) -> str:
        """Return an excessively large raw log dump."""
        return "ERROR_LINE " * 500  # ~5,500 chars

    turns = [
        json.dumps(
            {
                "thought": "Fetch raw logs from noisy service.",
                "decision_type": "CALL_TOOL",
                "tool_name": "dump_raw_logs",
                "tool_arguments": {"service": "checkout"},
            }
        ),
        json.dumps(
            {
                "thought": "Logs inspected without overflowing context window.",
                "decision_type": "FINAL_ANSWER",
                "final_answer": "Inspected truncated log sample safely.",
            }
        ),
    ]
    idx = {"i": 0}

    def mock_llm(prompt: str) -> str:
        res = turns[idx["i"]]
        idx["i"] += 1
        return res

    agent = ReActAgent(
        tool_registry=noisy_registry,
        llm_fn=mock_llm,
        config=ReActConfig(max_observation_chars=200),
    )
    result = agent.run(goal="Check noisy logs")

    assert result.status == "COMPLETED"
    obs = result.steps[0].observation or ""
    assert "[TRUNCATED to 200 chars" in obs
    assert len(obs) < 300
