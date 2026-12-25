# Day 07: RAG Evaluation, Benchmarking & Week 1 Milestone Review

**Phase:** Week 1 — Advanced LLM Engineering & Knowledge Intelligence (Final Day of Week 1)  
**Focus:** Golden Evaluation Datasets, Information Retrieval Metrics (`Recall@K`, `MRR`, `nDCG@K`), Answer Faithfulness & Groundedness, Abstention Testing, and Week 1 Milestone Deliverable

---

## 1. Executive Summary & Why This Matters

In production AI engineering, *"it looked good on three manual prompts"* is not engineering—it is guesswork. Every time you change a chunking rule, swap an embedding model, tune the RRF constant $k$, update a reranker, or edit a runbook, you risk silent regressions. A prompt tweak that makes answers sound smoother can simultaneously drop retrieval recall on critical database outages from 95% to 70%, causing an autonomous SRE agent to hallucinate dangerous remediation commands.

Today, you will build a **quantitative evaluation harness** for the **SentinelOps Knowledge Intelligence Engine** (Days 1–6). You will construct a structured **Golden Evaluation Dataset** covering single-domain alerts, multi-alert Graph RAG incidents, and unsupported out-of-scope queries; compute industry-standard IR metrics (**Recall@K**, **MRR**, **nDCG@K**); measure **Answer Faithfulness / Citation Groundedness**; and complete the **Week 1 Milestone Deliverable**.

---

## 2. Learning Objectives

By the end of today, you will understand and be able to:
1. **Design a Golden Evaluation Dataset without Leakage:** Cover positive runbook queries, multi-hop graph-correlated incidents, and negative (unanswerable/out-of-scope) queries requiring graceful abstention.
2. **Implement Core Information Retrieval (IR) Metrics from Scratch:**
   - **Hit@K / Recall@K:** Did the expected relevant runbook(s) appear in the top $K$ results?
     $$\text{Recall@K} = \frac{|\text{Relevant} \cap \text{Retrieved}_{1..K}|}{|\text{Relevant}|}$$
   - **Mean Reciprocal Rank (MRR):** How close to rank #1 did the first relevant result appear?
     $$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$
   - **Normalized Discounted Cumulative Gain (nDCG@K):** Graded relevance (e.g., exact section match = `2`, same runbook other section = `1`, wrong runbook = `0`) with logarithmic position discounting:
     $$\text{DCG@K} = \sum_{j=1}^{K} \frac{2^{\text{rel}_j} - 1}{\log_2(j + 1)}, \qquad \text{nDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}$$
3. **Evaluate Generation Faithfulness & Citation Verification:** Decouple *retrieval failure* from *generation hallucination* by verifying every factual claim and runbook citation (`RB-DB-001`) against retrieved context (and understanding how frameworks like **Ragas** automate claim-level faithfulness via LLM-as-a-Judge).
4. **Run Ablation Benchmarks:** Quantitatively compare **Dense-Only (Day 4)** vs. **Hybrid BM25+Qdrant RRF (Day 5)** vs. **Two-Stage + Graph RAG (Day 6)** on the exact same golden dataset!

---

## 3. Technical Deep-Dive

### A. Decoupling the RAG Triad (Retrieval vs. Generation Diagnosis)

When an AI operations assistant gives a wrong answer, **never guess where the bug is**—diagnose which leg of the RAG Triad failed:

```
                  [ User Query / Incident Alert ]
                         ╱               ╲
          Context Precision/Recall     Answer Relevancy
              (Stage 1 & 2 IR)          (Did it answer?)
                       ╱                   ╲
       [ Retrieved Runbooks ] ─────────► [ Generated Answer ]
                       Faithfulness / Groundedness
                 (Are all claims supported by context?)
```

| Symptom Observed | IR Metrics (Recall@K / MRR) | Faithfulness Score | Root Cause & Engineering Fix |
|---|---|---|---|
| Wrong remediation suggested | **Low** (< 0.80) | High | **Retrieval Failure:** Right runbook wasn't fetched. Fix chunking, BM25 tokenization, embeddings, query rewriting, or graph correlation. |
| Invented CLI flag or wrong threshold | **High** (> 0.90) | **Low** (< 0.80) | **Generation Hallucination:** Right runbook WAS in context, but LLM ignored it. Tighten system prompt, lower temperature, enforce structured citations, or shorten context ("lost in the middle"). |
| Answers a query not in runbooks | N/A (negative test) | **Low** (Failed abstention) | **Abstention Failure:** Add minimum rerank score threshold + explicit refusal rule when evidence is missing. |

### B. Why nDCG@K Matters Beyond Binary Recall@K
Suppose an incident asks: *"What is the high-risk remediation policy for RDS connection saturation?"*
- **Chunk A (`RB-DB-001` — Remediation Policy):** Relevance = **2** (exact section needed).
- **Chunk B (`RB-DB-001` — Trigger Conditions):** Relevance = **1** (right runbook, helpful background, but doesn't list remediation commands).
- **Chunk C (`RB-K8S-002` — Trigger Conditions):** Relevance = **0** (irrelevant domain).

Binary Recall@3 treats `[Chunk B, Chunk A, Chunk C]` and `[Chunk A, Chunk B, Chunk C]` identically (both 100%). **nDCG@3** rewards putting the exact `rel=2` section at Rank #1 over Rank #2, making it the gold-standard metric for evaluating **Cross-Encoder Rerankers**.

### C. Deterministic Checks + LLM-as-a-Judge Calibration
Never rely *solely* on an uncalibrated LLM judge as a release gate:
1. **Deterministic IR & Grounding Checks (Fast, $0 cost, CI-friendly):** Recall@K, MRR, nDCG@K, exact citation presence (`RB-DB-001` cited AND present in retrieved chunks), abstention threshold checks, and token/latency budgets.
2. **Ragas / LLM-as-a-Judge (Semantic Nuance):** Extracts atomic claims from the generated answer and scores each claim for entailment against the retrieved context (`Faithfulness = supported_claims / total_claims`), calibrated against human-labeled golden examples.

---

## 4. Curated Learning Resources

### High-Impact YouTube Lectures
1. **Ragas Official / Exploding Gradients — "Evaluating RAG Applications with Ragas (Faithfulness, Context Recall & Precision)"**
   - **URL:** https://www.youtube.com/watch?v=5RvL_XWGbn8
   - **Channel:** AI Engineering / Ragas
   - *Why watch:* Walks through how atomic claim decomposition measures Faithfulness and how to detect hallucinations systematically.
2. **Hamel Husain — "Your AI Product Needs Evals (Practical Evaluation Engineering)"**
   - **URL:** https://www.youtube.com/watch?v=BsWxPI9UM4c
   - **Channel:** Hamel Husain
   - *Why watch:* The industry's best pragmatic guide to building domain-specific golden datasets, error analysis, and avoiding vanity metrics.
3. **James Briggs — "Evaluating Retrieval: Recall@K, MRR, and nDCG Explained"**
   - **URL:** https://www.youtube.com/watch?v=qm1S4kY-gN4
   - **Channel:** James Briggs
   - *Why watch:* Clear mathematical intuition and Python breakdown of ranking metrics for vector and hybrid search.

### Official Documentation
- **Ragas Documentation (Core RAG Metrics):** https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/
- **Qdrant Retrieval Quality Evaluation Guide:** https://qdrant.tech/articles/retrieval-quality-evaluation/
- **Scikit-Learn Ranking Metrics (`ndcg_score`):** https://scikit-learn.org/stable/modules/model_evaluation.html#ndcg-score

---

## 5. Hands-on Guided Exercise (Conceptual Prototype)

Here is how Recall@K, MRR, and nDCG@K are computed deterministically in pure Python:

```python
import math
from typing import Dict, List

def compute_dcg(relevances: List[int], k: int) -> float:
    return sum(
        (2**rel - 1) / math.log2(idx + 1)
        for idx, rel in enumerate(relevances[:k], start=1)
    )

def compute_ndcg(retrieved_ids: List[str], relevance_map: Dict[str, int], k: int) -> float:
    actual_rels = [relevance_map.get(doc_id, 0) for doc_id in retrieved_ids[:k]]
    ideal_rels = sorted(relevance_map.values(), reverse=True)
    idcg = compute_dcg(ideal_rels, k)
    if idcg == 0.0:
        return 0.0
    return compute_dcg(actual_rels, k) / idcg

if __name__ == "__main__":
    # Graded relevance: 2 = exact section, 1 = same runbook, 0 = irrelevant
    ground_truth = {"RB-DB-001:Remediation Policy": 2, "RB-DB-001:Trigger Conditions": 1}

    ranking_good = ["RB-DB-001:Remediation Policy", "RB-DB-001:Trigger Conditions", "RB-K8S-002:Trigger Conditions"]
    ranking_swapped = ["RB-DB-001:Trigger Conditions", "RB-DB-001:Remediation Policy", "RB-K8S-002:Trigger Conditions"]

    print(f"nDCG@3 (Exact section at #1): {compute_ndcg(ranking_good, ground_truth, k=3):.4f}")
    print(f"nDCG@3 (Exact section at #2): {compute_ndcg(ranking_swapped, ground_truth, k=3):.4f}")
```

---

## 6. SentinelOps Core Implementation Plan (What We Will Code)

When you are ready to code, we will implement this step-by-step:
- **Step 1:** Create our **Golden Evaluation Dataset** at `data/incidents/golden_eval_dataset.json` containing realistic SRE test cases across:
  - Direct RDS, Kubernetes, and VPC incidents (exact error codes + conceptual symptoms).
  - Multi-alert Graph RAG correlation scenarios (where only the Knowledge Graph reveals the root-cause runbook).
  - Out-of-scope / unsupported incidents (testing safe abstention).
- **Step 2:** Build **`app/rag/evaluation.py`** implementing:
  - Typed Pydantic schemas: `EvalCase`, `CaseEvaluationResult`, `BenchmarkSummary`.
  - Exact IR metrics: `recall_at_k`, `reciprocal_rank` (MRR), `ndcg_at_k`.
  - Groundedness & Faithfulness verifier (`evaluate_answer_faithfulness`): checks sentence-level claim support against retrieved runbook context + verifies cited runbook IDs actually exist in retrieved evidence (zero phantom citations).
  - `RAGEvaluationHarness`: Runs the entire golden dataset against any retriever (enabling side-by-side **Ablation Studies**: Dense-Only vs. Hybrid RRF vs. Two-Stage + Graph RAG) and renders a Markdown benchmark report.
- **Step 3:** Create and run automated benchmark tests in **`tests/evaluation/test_rag_evaluation.py`**, asserting our Week 1 SLAs (`Recall@3 >= 0.90`, `MRR >= 0.80`, `nDCG@3 >= 0.80`, `Faithfulness >= 0.90`, and 100% phantom-citation detection).

---

## 7. Exit Criteria & Week 1 Milestone Review Checklist

### Day 7 Exit Criteria
- [ ] Understand the difference between Recall@K, MRR, and graded nDCG@K.
- [ ] Understand how to decouple Retrieval Failure vs. Generation Hallucination using the RAG Triad.
- [ ] Built a Golden Evaluation Dataset with both positive and unsupported/abstention cases.
- [ ] Implemented `app/rag/evaluation.py` and passed all evaluation benchmarks in `tests/evaluation/`.

### 🏆 Week 1 Milestone Review — SentinelOps Knowledge Intelligence Engine
Before moving to **Week 2 (Agentic AI & LangGraph)**, verify you can explain and demonstrate all four Week 1 pillars:
1. **LLM Internals & Structured Contracts (Days 1–3):** How attention, tokenization, and KV cache affect agent context sizing; strict Pydantic schemas with self-healing retries; typed tool registry with `READ_ONLY` vs. `MUTATING` safety scopes.
2. **Hybrid Vector + Sparse + Reranking Pipeline (Days 4–5):** Structural header-aware Markdown chunking into Qdrant, BM25 exact identifier matching, Reciprocal Rank Fusion ($k=60$), and Stage-2 Cross-Encoder reranking.
3. **Graph RAG & Knowledge Topology (Day 6):** Data-driven `NetworkX` infrastructure graph (`data/topology.json`), hop-depth blast radius, multi-alert common root-cause correlation, and Graph + Two-Stage RAG fusion.
4. **Quantitative Evaluation (Day 7):** Measured Recall@K, MRR, nDCG@K, and Faithfulness on a reproducible golden benchmark suite.

---

## 8. Senior AI Engineer Interview Prep

**Q1: Why is cosine similarity threshold filtering (e.g., `if score < 0.75: abstain`) unreliable for abstention on its own?**  
*Model Answer:*  
Cosine similarity is **not a calibrated probability of factual correctness**. Different embedding models have wildly different anisotropy and score distributions (for some models, completely unrelated sentences cluster around `0.65–0.72`!). Furthermore, an out-of-scope query like *"What is the failover procedure for MongoDB Atlas?"* shares high lexical and semantic overlap with *"What is the failover procedure for Aurora PostgreSQL?"* and may score `0.81` even though the corpus contains zero MongoDB runbooks. Production abstention combines **Cross-Encoder logit scores** (much better calibrated for query-document entailment), **entity/service domain verification**, and **claim-level faithfulness checks**.

**Q2: How do you prevent "test set leakage" and overfitting when iterating on a RAG pipeline?**  
*Model Answer:*  
Split your golden evaluation cases into a **Development Set** (used freely to inspect failure modes, tune chunking, add query expansion rules, and adjust RRF weights) and a strictly **Held-Out Test Set** (touched only before milestone releases). Ensure near-duplicate phrasings of the same incident stay in the same split. If you optimize query-rewriting rules until your dev set hits 100%, your held-out set will immediately reveal whether your improvements genuinely generalize or merely memorized the dev queries.
