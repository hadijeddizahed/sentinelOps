# Day 06: Graph RAG & Knowledge Graphs

**Phase:** Week 1 — Advanced LLM Engineering & Knowledge Intelligence  
**Focus:** Directed Infrastructure Knowledge Graphs (`NetworkX`), Multi-Hop Dependency Traversal, Blast Radius Analysis, Root Cause Pathfinding, and Graph-Vector Hybrid Fusion

---

## 1. Executive Summary & Why This Matters

Standard RAG (even with Hybrid BM25 + Dense Vector + Cross-Encoder Reranking from Day 5) treats every runbook chunk as an **isolated island of text**. It excels at answering local questions like *"How do I recover a saturated Aurora PostgreSQL cluster?"*, but it fails at **relational, multi-hop, and topological reasoning**.

In cloud operations, failures cascade across hidden dependencies:
- An **Aurora PostgreSQL** primary database hits 100% connection saturation.
- `orders-api` and `payments-api` begin timing out because they depend on `orders-db-aurora`.
- `checkout-web` starts throwing HTTP 504 errors at the Application Load Balancer.
- `order-events-sqs` backs up and triggers a Dead Letter Queue (DLQ) alarm.

If an alert arrives for `checkout-web` (a downstream symptom), pure vector search only retrieves frontend/ALB runbooks—it cannot see two hops upstream that `orders-db-aurora` is the root dependency, nor can it tell an on-call SRE every downstream business journey inside the **blast radius** of a database failover.

Today, you will build a **Cloud Infrastructure Knowledge Graph** using **NetworkX** and combine it with our Day 5 Two-Stage RAG pipeline to create **Graph RAG** for SentinelOps.

---

## 2. Learning Objectives

By the end of today, you will understand and be able to:
1. **Model Cloud Topology as a Typed Directed Graph ($G = (V, E)$):**
   - Nodes ($V$): Cloud resources with attributes (`resource_id`, `resource_type`, `tier`, `region`, `owner_team`, `runbook_service`).
   - Directed Edges ($E$): Typed operational relationships (`DEPENDS_ON`, `ROUTES_TO`, `PUBLISHES_TO`, `READS_FROM`).
2. **Compute Transitive Blast Radius (Downstream Impact):**
   $$\text{BlastRadius}(v) = \{ u \in V \mid \exists \text{ directed impact path } v \rightsquigarrow u \}$$
   Use `nx.descendants` and shortest-path distance (hop depth) to separate **Direct Impact (Hop 1)** from **Cascading Impact (Hop 2+)**.
3. **Trace Upstream Root-Cause Candidates:**
   Given a symptom alert on a frontend service (e.g., `checkout-web`), traverse `nx.ancestors` to find shared upstream infrastructure bottlenecks (`orders-db-aurora`, `vpc-nat-gw-prod`).
4. **Fuse Graph Traversal with Hybrid RAG (Graph RAG):**
   Expand an incident query not just with the alerting node's runbooks, but with **graph-discovered neighborhood context** (related upstream/downstream services, their owners, and their corresponding runbooks).

---

## 3. Technical Deep-Dive

### A. Edge Direction Convention (Crucial to Get Right!)

When modeling dependencies in a directed graph, pick **one strict edge direction** and never mix conventions. In SentinelOps, we model **Failure Propagation Direction** (`provider -> consumer`, relationship `"SUPPORTS"`):

```
                [ vpc-nat-gw-prod ] (vpc)
                         │ SUPPORTS
                         ▼
[ orders-db-aurora ] ──► [ payments-api ] ──► [ checkout-web ] ──► [ prod-alb-ingress ]
      (rds)              ▲                      ▲
        │ SUPPORTS       │                      │
        ▼                │                      │
  [ orders-api ] ────────┼──────────────────────┘
        │ SUPPORTS       │
        ▼                │
[ order-events-sqs ]     (Isolated domain: [ catalog-db ] ──► [ catalog-api ])
```

With **Failure Propagation Direction** (`A -> B` means *"if A fails, B is impacted"*):
- **Downstream Blast Radius of `orders-db-aurora`:** `nx.descendants(G, "orders-db-aurora")`
  $\to$ `{orders-api, payments-api, checkout-web, prod-alb-ingress, order-events-sqs}`
  *(Notice `catalog-db` and `catalog-api` are cleanly excluded!)*
- **Upstream Root-Cause Candidates for `checkout-web`:** `nx.ancestors(G, "checkout-web")`
  $\to$ `{orders-api, payments-api, orders-db-aurora, vpc-nat-gw-prod}`
- **Hop Distance / Criticality:** `nx.shortest_path_length(G, source="orders-db-aurora")` gives exact cascade depth (`orders-api` = hop 1, `checkout-web` = hop 2, `prod-alb-ingress` = hop 3).

### B. Vector RAG vs. Graph RAG — When to Use Each

| Dimension | Standard / Hybrid Vector RAG | Graph RAG (Knowledge Graph + RAG) |
|---|---|---|
| **Strength** | Semantic lookup inside unstructured prose (runbooks, post-mortems, FAQs). | Multi-hop structural reasoning, dependency tracing, blast radius, shared bottlenecks. |
| **Blind Spot** | Cannot connect Entity A to Entity C across 3 hops when no single document mentions both. | Does not contain rich procedural prose (CLI commands, nuanced troubleshooting steps). |
| **SentinelOps Pattern** | Retrieve exact troubleshooting steps & remediation policies. | Compute topology, blast radius, tier-0 impact, and feed discovered services into Hybrid RAG. |

### C. Graph-Augmented Context Packaging (Preventing Context Bloat)
Remember Day 1's **KV Cache & Context Hygiene** lesson: never dump a raw 10,000-line GraphML or JSON adjacency list into an LLM prompt. Instead, run **deterministic graph algorithms in Python** (BFS/DFS, shortest paths, centrality) to extract a compact, high-signal **Topology Context Summary** (~150 tokens) and inject only that structured summary into the agent prompt.

---

## 4. Curated Learning Resources

### High-Impact YouTube Lectures
1. **Microsoft Research / GraphRAG Overview — "GraphRAG: Unlocking LLM Discovery on Narrative Private Data"**
   - **URL:** https://www.youtube.com/watch?v=r09tJfON6kE
   - **Channel:** Microsoft Research / AI Engineering
   - *Why watch:* Explains why standard vector RAG struggles with global & multi-hop questions and how graph structure bridges the gap.
2. **Neo4j — "What is GraphRAG? Knowledge Graphs + LLMs Explained"**
   - **URL:** https://www.youtube.com/watch?v=0kFpQvA7xEE
   - **Channel:** Neo4j
   - *Why watch:* Practical architectural patterns for combining vector indexes with graph traversal in production systems.
3. **NeuralNine / freeCodeCamp — "NetworkX & Graph Theory in Python"**
   - **URL:** https://www.youtube.com/watch?v=VetBkjcm9Go
   - **Channel:** NeuralNine
   - *Why watch:* Fast, practical hands-on refresher on `nx.DiGraph`, node/edge attributes, shortest paths, and graph traversal in Python.

### Official Documentation & Papers
- **NetworkX Official Documentation (Traversal & Shortest Paths):** https://networkx.org/documentation/stable/reference/algorithms/traversal.html
- **Microsoft GraphRAG Documentation & Architecture:** https://microsoft.github.io/graphrag/
- **Edge et al. (2024):** *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (https://arxiv.org/abs/2404.16130)

---

## 5. Hands-on Guided Exercise (Conceptual Prototype)

Here is how failure propagation, blast radius hop-depth, and upstream root-cause tracing work in pure NetworkX:

```python
import networkx as nx

def demo_infra_graph():
    G = nx.DiGraph()

    # Nodes with metadata
    G.add_node("orders-db-aurora", service="rds", tier="tier-0")
    G.add_node("orders-api", service="kubernetes", tier="tier-1")
    G.add_node("payments-api", service="kubernetes", tier="tier-0")
    G.add_node("checkout-web", service="kubernetes", tier="tier-0")
    G.add_node("catalog-db", service="rds", tier="tier-2")

    # Failure propagation edges: provider -> consumer
    G.add_edge("orders-db-aurora", "orders-api", relation="SUPPORTS")
    G.add_edge("orders-db-aurora", "payments-api", relation="SUPPORTS")
    G.add_edge("orders-api", "checkout-web", relation="SUPPORTS")
    G.add_edge("payments-api", "checkout-web", relation="SUPPORTS")

    # 1. Downstream Blast Radius with hop depth
    failed = "orders-db-aurora"
    hop_distances = nx.single_source_shortest_path_length(G, failed)
    hop_distances.pop(failed, None)  # exclude self

    print(f"Blast Radius of '{failed}':")
    for node, hops in sorted(hop_distances.items(), key=lambda x: x[1]):
        print(f"  Hop {hops}: {node} (tier={G.nodes[node]['tier']})")

    # 2. Upstream Root-Cause Candidates for a symptom node
    symptom = "checkout-web"
    ancestors = list(nx.ancestors(G, symptom))
    print(f"\nUpstream dependencies of '{symptom}': {ancestors}")

if __name__ == "__main__":
    demo_infra_graph()
```

---

## 6. SentinelOps Core Implementation Plan (What We Will Code)

When you are ready to code, we will implement this step-by-step:
- **Step 1:** Build `app/rag/knowledge_graph.py` containing:
  - Pydantic models: `InfraNode`, `InfraEdge`, `BlastRadiusReport`, `RootCauseTrace`.
  - `InfrastructureKnowledgeGraph` (wrapping `nx.DiGraph`) with:
    - Default enterprise cloud topology builder (`build_default_sentinelops_topology()`).
    - `compute_blast_radius(resource_id)` returning hop-layered impact, Tier-0 critical services affected, and a compact LLM-ready summary.
    - `trace_upstream_dependencies(resource_id)` returning ordered upstream root-cause candidates and failure paths.
    - `find_common_root_causes(alerting_resources)` — given multiple simultaneous symptom alerts (e.g., `orders-api` + `payments-api` both failing), finds their **shared upstream bottleneck** (`orders-db-aurora`) via graph intersection!
- **Step 2:** Build a `GraphRAGRetriever` in `app/rag/knowledge_graph.py` (or a dedicated integration helper) that fuses `InfrastructureKnowledgeGraph` with our Day 5 `TwoStageRAGPipeline` to return both **grounded runbook chunks** and **topological blast-radius context**.
- **Step 3:** Create `tests/unit/test_knowledge_graph.py` testing blast radius accuracy, isolated service exclusion, common-ancestor root cause correlation, and Graph + Two-Stage RAG fusion.

---

## 7. Exit Criteria Checklist

- [ ] Understand why directed edge convention (`provider -> consumer`) must be strictly standardized.
- [ ] Understand how `nx.descendants` (blast radius), `nx.ancestors` (root-cause tracing), and set intersection (multi-alert correlation) work.
- [ ] Understand how Graph RAG complements Hybrid Vector + BM25 RAG without bloating the LLM context window.
- [ ] Ready to implement `app/rag/knowledge_graph.py` step-by-step.

---

## 8. Senior AI Engineer Interview Prep

**Q1: When should you invest in Graph RAG instead of just improving your Hybrid Vector + Reranker RAG pipeline?**  
*Model Answer:*  
Stick to Hybrid Vector + Reranker RAG when queries are **local and self-contained** (the answer lives inside 1–3 chunks of text, such as a policy rule or single troubleshooting step). Introduce **Graph RAG** when queries require **multi-hop relational reasoning or global aggregation** across entities—for example:
1. *"What Tier-0 customer-facing services will go down if I reboot `orders-db-aurora`?"* (Multi-hop transitive closure).
2. *"Both `checkout-web` and `order-events-sqs` started alerting at 12:01—what single upstream component do they share?"* (Lowest common ancestor / graph intersection).
No amount of embedding model fine-tuning or chunk size tweaking can reliably infer transitive graph topology from isolated text chunks.

**Q2: In production, why would you run graph traversal algorithms deterministically in Python/Cypher rather than passing the graph edges to an LLM and asking it to trace the path?**  
*Model Answer:*  
LLMs are probabilistic sequence predictors, not deterministic graph engines. Even frontier models suffer from attention degradation and hallucinated edges when tracing paths deeper than 3–4 hops across dozens of nodes, and serializing large topologies wastes thousands of prompt tokens (and KV cache VRAM). Running deterministic algorithms (`nx.descendants`, `nx.shortest_path`, or Neo4j Cypher queries) executes in **<1 millisecond with 100% mathematical accuracy** and zero token cost. We let Python compute the exact topology and let the LLM reason over the concise, verified result.

