from pathlib import Path
from typing import List

from app.rag.embeddings import MarkdownRunbookChunker, QdrantRunbookStore
from app.rag.evaluation import (
    EvalCase,
    RAGEvaluationHarness,
    STOPWORDS,
    compute_ndcg_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
    evaluate_answer_faithfulness,
)
from app.rag.graph_rag import GraphRAGRetriever
from app.rag.knowledge_graph import InfrastructureKnowledgeGraph
from app.rag.reranking import CrossEncoderReranker, TwoStageRAGPipeline
from app.rag.retrieval import BM25RunbookIndex, HybridRunbookRetriever

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RUNBOOKS_DIR = DATA_DIR / "runbooks"
TOPOLOGY_PATH = DATA_DIR / "topology.json"
GOLDEN_DATASET_PATH = DATA_DIR / "incidents" / "golden_eval_dataset.json"


def mock_domain_embedder(text: str) -> List[float]:
    """Deterministic 4D domain embedder for reproducible offline benchmark tests."""
    t = text.lower()
    db_score = sum(k in t for k in ["rds", "aurora", "postgres", "connection", "pgbouncer", "database", "pg_locks", "pg_stat_activity"])
    k8s_score = sum(k in t for k in ["kubernetes", "pod", "oomkilled", "137", "crashloop", "container", "memory"])
    vpc_score = sum(k in t for k in ["vpc", "nat", "packet", "port", "snat", "subnet", "elastic"])
    rem_score = sum(k in t for k in ["remediation", "failover", "restart", "approval", "mitigate", "remediate"])

    vec = [float(db_score) + 0.01, float(k8s_score) + 0.01, float(vpc_score) + 0.01, float(rem_score) + 0.01]
    norm = sum(x * x for x in vec) ** 0.5
    return [x / norm for x in vec]


def mock_cross_encoder_scorer(query: str, doc_text: str) -> float:
    """Simulated Cross-Encoder scorer capturing token overlap + section intent."""
    q_tokens = {t for t in BM25RunbookIndex.tokenize(query) if len(t) > 2 and t not in STOPWORDS}
    d_tokens = {t for t in BM25RunbookIndex.tokenize(doc_text) if len(t) > 2 and t not in STOPWORDS}
    overlap = float(len(q_tokens & d_tokens))

    q_lower = query.lower()
    d_lower = doc_text.lower()
    domain_bonus = 0.0
    if any(w in q_lower for w in ["rds", "aurora", "postgres", "53300"]) and "service: rds" in d_lower:
        domain_bonus = 2.0
    elif any(w in q_lower for w in ["kubernetes", "pod", "oomkilled", "137"]) and "service: kubernetes" in d_lower:
        domain_bonus = 2.0
    elif any(w in q_lower for w in ["vpc", "nat", "snat", "errorportallocation"]) and "service: vpc" in d_lower:
        domain_bonus = 2.0

    section_bonus = 0.0
    if any(w in q_lower for w in ["remediation", "remediate", "failover", "approval"]) and "section: remediation policy" in d_lower:
        section_bonus = 4.0
    elif any(w in q_lower for w in ["diagnostic", "pg_stat_activity", "pg_locks"]) and "section: automated diagnostic steps" in d_lower:
        section_bonus = 4.0
    elif any(w in q_lower for w in ["53300", "137", "errorportallocation", "oomkilled"]) and "section: trigger conditions" in d_lower:
        section_bonus = 4.0
    elif any(w in q_lower for w in ["504", "timeout", "checkout", "blast"]) and "section: blast radius" in d_lower:
        section_bonus = 4.0

    return overlap + domain_bonus + section_bonus


def _build_week1_engines():
    """Instantiate Day 4 Dense Store, Day 5 Two-Stage Pipeline, and Day 6 Graph RAG Retriever."""
    chunks = MarkdownRunbookChunker.chunk_directory(RUNBOOKS_DIR)
    vector_store = QdrantRunbookStore(
        collection_name="eval_sentinel_runbooks",
        embed_fn=mock_domain_embedder,
        vector_size=4,
    )
    hybrid = HybridRunbookRetriever(vector_store=vector_store)
    hybrid.index_chunks(chunks)

    reranker = CrossEncoderReranker(score_fn=mock_cross_encoder_scorer)
    pipeline = TwoStageRAGPipeline(hybrid_retriever=hybrid, reranker=reranker)
    kg = InfrastructureKnowledgeGraph.from_json_file(TOPOLOGY_PATH)
    graph_rag = GraphRAGRetriever(knowledge_graph=kg, rag_pipeline=pipeline)
    return vector_store, pipeline, graph_rag


def test_ir_metrics_math_precision():
    """Verify exact calculations for Recall@K, Reciprocal Rank (MRR), and graded nDCG@K."""
    assert compute_recall_at_k(["RB-K8S-002", "RB-DB-001", "RB-VPC-003"], "RB-DB-001", k=3) == 1.0
    assert compute_recall_at_k(["RB-K8S-002", "RB-VPC-003"], "RB-DB-001", k=2) == 0.0

    assert compute_reciprocal_rank(["RB-DB-001", "RB-K8S-002"], "RB-DB-001", k=3) == 1.0
    assert compute_reciprocal_rank(["RB-K8S-002", "RB-DB-001"], "RB-DB-001", k=3) == 0.5
    assert compute_reciprocal_rank(["RB-K8S-002", "RB-VPC-003"], "RB-DB-001", k=2) == 0.0

    grades = {"RB-DB-001:Remediation Policy": 2, "RB-DB-001:Trigger Conditions": 1}
    ideal_ndcg = compute_ndcg_at_k(
        ["RB-DB-001:Remediation Policy", "RB-DB-001:Trigger Conditions", "RB-K8S-002:Trigger Conditions"],
        grades,
        k=3,
    )
    swapped_ndcg = compute_ndcg_at_k(
        ["RB-DB-001:Trigger Conditions", "RB-DB-001:Remediation Policy", "RB-K8S-002:Trigger Conditions"],
        grades,
        k=3,
    )
    assert ideal_ndcg == 1.0
    assert 0.0 < swapped_ndcg < 1.0


def test_faithfulness_and_phantom_citation_detection():
    """Verify grounded claims pass, while hallucinated claims and phantom citations are caught."""
    retrieved_chunks = [
        {
            "runbook_id": "RB-DB-001",
            "section_title": "Remediation Policy",
            "content": (
                "Runbook: RDS Aurora PostgreSQL Failover (RB-DB-001). "
                "Low Risk: Restart stalled PgBouncer containers to drop orphaned client sockets. "
                "High Risk (REQUIRES HUMAN OPERATOR APPROVAL): Trigger Aurora DB Cluster Failover "
                "to promotion-ready Read Replica in az-2."
            ),
        }
    ]

    grounded_answer = (
        "According to RB-DB-001, restart stalled PgBouncer containers to drop orphaned client sockets. "
        "Triggering an Aurora DB Cluster Failover to az-2 requires human operator approval."
    )
    good_report = evaluate_answer_faithfulness(grounded_answer, retrieved_chunks)
    assert good_report.faithfulness_score == 1.0
    assert good_report.cited_runbooks == ["RB-DB-001"]
    assert good_report.phantom_citations == []
    assert good_report.unsupported_claims == []

    hallucinated_answer = (
        "According to RB-DB-001, restart stalled PgBouncer containers to drop orphaned client sockets. "
        "Per RB-DB-999, delete all production S3 buckets immediately."
    )
    bad_report = evaluate_answer_faithfulness(hallucinated_answer, retrieved_chunks)
    assert bad_report.phantom_citations == ["RB-DB-999"]
    assert bad_report.faithfulness_score == 0.5
    assert len(bad_report.unsupported_claims) == 1


def test_golden_dataset_loading_and_split_isolation():
    """Verify golden dataset loads cleanly and separates dev vs held_out splits."""
    all_cases = RAGEvaluationHarness.load_dataset(GOLDEN_DATASET_PATH)
    dev_cases = RAGEvaluationHarness.load_dataset(GOLDEN_DATASET_PATH, split="dev")
    held_out_cases = RAGEvaluationHarness.load_dataset(GOLDEN_DATASET_PATH, split="held_out")

    assert len(all_cases) == 10
    assert len(dev_cases) == 5
    assert len(held_out_cases) == 5
    assert {c.case_id for c in dev_cases}.isdisjoint({c.case_id for c in held_out_cases})


def test_end_to_end_graph_rag_benchmark_meets_week1_sla():
    """Run Week 1 Knowledge Intelligence Engine against full golden set and verify SLA thresholds."""
    _, _, graph_rag = _build_week1_engines()
    cases = RAGEvaluationHarness.load_dataset(GOLDEN_DATASET_PATH)

    def graph_rag_retrieve(case: EvalCase, k: int):
        ctx = graph_rag.investigate(
            query=case.query,
            alerting_resources=case.alerting_resources,
            top_k=k,
        )
        return ctx.retrieved_runbooks

    summary = RAGEvaluationHarness.evaluate_retriever(
        system_name="SentinelOps Graph RAG + Two-Stage Hybrid",
        cases=cases,
        retrieve_fn=graph_rag_retrieve,
        k=3,
        score_field="rerank_score",
        min_score_threshold=2.0,
    )

    assert summary.positive_cases == 8
    assert summary.abstention_cases == 2
    assert summary.mean_recall_at_k >= 0.90
    assert summary.mrr >= 0.85
    assert summary.mean_ndcg_at_k >= 0.80
    assert summary.abstention_accuracy == 1.0

    report_md = summary.to_markdown_report()
    assert "SentinelOps Graph RAG + Two-Stage Hybrid" in report_md
    assert "Recall@3" in report_md
    assert "nDCG@3" in report_md


def test_ablation_graph_rag_outperforms_dense_only_baseline():
    """Ablation study: verify Graph RAG + Two-Stage Hybrid outperforms Dense-Only baseline."""
    vector_store, _, graph_rag = _build_week1_engines()
    positive_cases = [
        c for c in RAGEvaluationHarness.load_dataset(GOLDEN_DATASET_PATH) if not c.expected_abstain
    ]

    dense_summary = RAGEvaluationHarness.evaluate_retriever(
        system_name="Day 4 Dense-Only Baseline",
        cases=positive_cases,
        retrieve_fn=lambda case, k: vector_store.search(query=case.query, top_k=k),
        k=3,
    )

    graph_rag_summary = RAGEvaluationHarness.evaluate_retriever(
        system_name="Day 6 Graph RAG + Reranker",
        cases=positive_cases,
        retrieve_fn=lambda case, k: graph_rag.investigate(
            query=case.query,
            alerting_resources=case.alerting_resources,
            top_k=k,
        ).retrieved_runbooks,
        k=3,
    )

    # Full Week 1 engine must beat or match Dense-Only across all ranking metrics,
    # and strictly beat Dense-Only on graded section-level precision (nDCG@3)
    assert graph_rag_summary.mean_recall_at_k >= dense_summary.mean_recall_at_k
    assert graph_rag_summary.mrr >= dense_summary.mrr
    assert graph_rag_summary.mean_ndcg_at_k > dense_summary.mean_ndcg_at_k
