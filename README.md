# SentinelOps: Autonomous AI Operations & Incident Remediation Platform

SentinelOps is a production-grade, multi-agent AI incident remediation platform designed to investigate complex cloud infrastructure outages, correlate telemetry with runbooks and topological dependency graphs, coordinate specialist agents, and execute remediations with strict Human-in-the-Loop (HITL) authorization and least-privilege security.

---

## 📅 4-Week Engineering Roadmap

We follow a daily hands-on engineering methodology:  
**Theory & Literature → Implementation in Python → SentinelOps Integration → Automated Testing → Architectural Review.**

The complete 28-day roadmap and learning contract is documented in [FOUR_WEEK_PLAN.md](file:///Users/hadi/PycharmProjects/sentinelops/FOUR_WEEK_PLAN.md).

---

## 🚀 Current Status: Day 7 (Week 1 Milestone)
## 🚀 Current Status: Day 8 (Week 2 — Agentic AI & Multi-Agent Systems)

We work through the program **day by day**. Each day has its own dedicated documentation guide, hands-on coding exercises, and automated test suite:

- **Active Guide:** [Day 07 — RAG Evaluation, Benchmarking & Week 1 Milestone Review](file:///Users/hadi/PycharmProjects/sentinelops/docs/DAY07_RAG_EVALUATION_AND_BENCHMARKING.md)
  - Focus: Golden evaluation dataset design, Information Retrieval metrics (`Recall@K`, `MRR`, `nDCG@K`), Faithfulness & citation grounding, ablation comparisons, and Week 1 milestone review.
  - Video & Reading: Ragas (Faithfulness & Context Recall), Hamel Husain (Practical AI Evals), James Briggs (Recall@K, MRR & nDCG).
- **Completed:** 
- **Active Guide:** [Day 08 — Agent Architecture & ReAct Patterns](file:///Users/hadi/PycharmProjects/sentinelops/docs/DAY08_AGENT_ARCHITECTURE_AND_REACT.md)
  - Focus: Pure-Python ReAct (`Thought -> Action -> Observation`) loop wired into Day 2 `StructuredOutputParser` and Day 3 `ToolRegistry`, duplicate-call cycle guardrails, max-step stopping conditions, and Workflows vs. Agents.
  - Video & Reading: Harrison Chase (ReAct Paper), Anthropic (*Building Effective Agents*), Sam Witteveen (ReAct from Scratch).
- **Completed (Week 1 — Knowledge Intelligence Engine ✅):** 
  - [Day 01 — Transformer Architecture & LLM Internals](file:///Users/hadi/PycharmProjects/sentinelops/docs/DAY01_TRANSFORMER_ARCHITECTURE_AND_LLM_INTERNALS.md)
  - [Day 02 — Advanced Prompting & Structured Outputs](file:///Users/hadi/PycharmProjects/sentinelops/docs/DAY02_ADVANCED_PROMPTING_AND_STRUCTURED_OUTPUTS.md)
  - [Day 03 — Function Calling & Advanced Tool Use](file:///Users/hadi/PycharmProjects/sentinelops/docs/DAY03_FUNCTION_CALLING_AND_TOOL_USE.md)
  - [Day 04 — Embeddings & Vector Databases](file:///Users/hadi/PycharmProjects/sentinelops/docs/DAY04_EMBEDDINGS_AND_VECTOR_DATABASES.md)
  - [Day 05 — Advanced RAG Architecture: Hybrid Search & Reranking](file:///Users/hadi/PycharmProjects/sentinelops/docs/DAY05_ADVANCED_RAG_HYBRID_AND_RERANKING.md)
  - [Day 06 — Graph RAG & Knowledge Graphs](file:///Users/hadi/PycharmProjects/sentinelops/docs/DAY06_GRAPH_RAG_AND_KNOWLEDGE_GRAPHS.md)
  - [Day 07 — RAG Evaluation, Benchmarking & Week 1 Milestone Review](file:///Users/hadi/PycharmProjects/sentinelops/docs/DAY07_RAG_EVALUATION_AND_BENCHMARKING.md)
- **Core Architecture:** [docs/architecture.md](file:///Users/hadi/PycharmProjects/sentinelops/docs/architecture.md)
- **Security & Threat Model:** [docs/threat-model.md](file:///Users/hadi/PycharmProjects/sentinelops/docs/threat-model.md)
- **Architecture Decisions:** [ADR 0001: LangGraph Selection](file:///Users/hadi/PycharmProjects/sentinelops/docs/adr/0001_agent_orchestration_framework.md)

---

## 🛠️ Repository Layout

```
sentinelops/
├── pyproject.toml              # Dependencies & test config
├── docker-compose.yml          # Local Qdrant, Postgres & Prometheus
├── FOUR_WEEK_PLAN.md           # Master 28-day engineering roadmap
├── README.md
├── app/
│   ├── config.py               # Pydantic Settings
│   ├── api/routes/             # FastAPI endpoints (incidents, health)
│   ├── agents/                 # Supervisor, Network, DB, Security agents
│   ├── graph/                  # LangGraph StateGraph, nodes, edges, state
│   ├── rag/                    # Embeddings, BM25, Qdrant, reranking, graph
│   ├── mcp/                    # FastMCP diagnostic servers and client
│   ├── tools/                  # Scoped infrastructure & AWS tools
│   ├── security/               # Sandboxing, policy engine, permissions
│   └── workers/                # Async incident processing workers
├── tests/
│   ├── unit/                   # Unit tests
│   ├── integration/            # Workflow and state tests
│   ├── evaluation/             # Retrieval & benchmark tests
│   └── adversarial/            # Prompt injection & security tests
├── infrastructure/             # Docker, Kubernetes, and Prometheus manifests
├── data/
│   ├── runbooks/               # Structured incident runbooks (Markdown)
│   └── incidents/              # Simulated incidents & golden dataset
└── docs/                       # Daily documentation guides and ADRs
```
