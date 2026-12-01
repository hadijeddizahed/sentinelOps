from pathlib import Path
from typing import List

from app.rag.embeddings import MarkdownRunbookChunker, QdrantRunbookStore
from app.rag.graph_rag import GraphRAGRetriever
from app.rag.knowledge_graph import InfrastructureKnowledgeGraph
from app.rag.reranking import CrossEncoderReranker, TwoStageRAGPipeline
from app.rag.retrieval import BM25RunbookIndex, HybridRunbookRetriever

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
TOPOLOGY_PATH = DATA_DIR / "topology.json"
RUNBOOKS_DIR = DATA_DIR / "runbooks"


def mock_domain_embedder(text: str) -> List[float]:
    """Deterministic 4D domain embedder for fast offline unit tests."""
    t = text.lower()
    db_score = sum(k in t for k in ["rds", "aurora", "postgres", "connection", "pgbouncer", "database"])
    k8s_score = sum(k in t for k in ["kubernetes", "pod", "oomkilled", "137", "crashloop", "container"])
    vpc_score = sum(k in t for k in ["vpc", "nat", "packet", "port", "snat", "subnet"])
    rem_score = sum(k in t for k in ["remediation", "failover", "restart", "approval"])

    vec = [float(db_score) + 0.01, float(k8s_score) + 0.01, float(vpc_score) + 0.01, float(rem_score) + 0.01]
    norm = sum(x * x for x in vec) ** 0.5
    return [x / norm for x in vec]


def mock_cross_encoder_scorer(query: str, doc_text: str) -> float:
    """Deterministic token-overlap scorer simulating Cross-Encoder interaction."""
    q_tokens = set(BM25RunbookIndex.tokenize(query))
    d_tokens = set(BM25RunbookIndex.tokenize(doc_text))
    return float(len(q_tokens & d_tokens))


def test_load_topology_from_json_file():
    """Verify InfrastructureKnowledgeGraph loads and validates nodes/edges from data/topology.json."""
    kg = InfrastructureKnowledgeGraph.from_json_file(TOPOLOGY_PATH)
    assert kg.graph.number_of_nodes() == 9
    assert kg.graph.number_of_edges() == 8

    db_node = kg.get_node("orders-db-aurora")
    assert db_node is not None
    assert db_node.service_domain == "rds"
    assert db_node.tier == "tier-0"


def test_blast_radius_hop_depth_and_isolation():
    """Verify blast radius computes exact hop layers, Tier-0 impact, and excludes isolated domains."""
    kg = InfrastructureKnowledgeGraph.from_json_file(TOPOLOGY_PATH)
    report = kg.compute_blast_radius("orders-db-aurora")

    assert report.source_resource == "orders-db-aurora"
    assert report.impacted_by_hop[1] == ["orders-api", "payment-ingress"]
    assert report.impacted_by_hop[2] == ["checkout-web", "order-events-sqs"]
    assert report.impacted_by_hop[3] == ["prod-alb-ingress"]

    assert set(report.tier0_impacted) == {"payment-ingress", "checkout-web", "prod-alb-ingress"}

    # Isolated catalog domain must NOT appear in blast radius
    assert "catalog-db" not in report.all_impacted_resources
    assert "catalog-api" not in report.all_impacted_resources
    assert "5 downstream resource(s) impacted" in report.summary


def test_upstream_root_cause_tracing():
    """Verify upstream traversal traces checkout-web back to foundational DB and NAT dependencies."""
    kg = InfrastructureKnowledgeGraph.from_json_file(TOPOLOGY_PATH)
    trace = kg.trace_upstream_dependencies("checkout-web")

    assert trace.symptom_resource == "checkout-web"
    assert "orders-db-aurora" in trace.upstream_candidates
    assert "vpc-nat-gw-prod" in trace.upstream_candidates
    assert "catalog-db" not in trace.upstream_candidates

    # Shortest propagation path from NAT Gateway to checkout-web is 2 hops (3 nodes)
    assert trace.propagation_paths["vpc-nat-gw-prod"] == [
        "vpc-nat-gw-prod",
        "payment-ingress",
        "checkout-web",
    ]


def test_multi_alert_common_root_cause_correlation():
    """Verify simultaneous alerts on orders-api and payment-ingress correlate to orders-db-aurora."""
    kg = InfrastructureKnowledgeGraph.from_json_file(TOPOLOGY_PATH)

    common_roots = kg.find_common_root_causes(["orders-api", "payment-ingress"])
    assert common_roots == ["orders-db-aurora"]

    # Isolated alerting domains share no common upstream bottleneck
    assert kg.find_common_root_causes(["orders-api", "catalog-api"]) == []


def test_unknown_resource_handled_gracefully():
    """Verify missing topology nodes return a safe report without raising exceptions."""
    kg = InfrastructureKnowledgeGraph.from_json_file(TOPOLOGY_PATH)
    report = kg.compute_blast_radius("nonexistent-service")
    assert report.all_impacted_resources == []
    assert "not found" in report.summary


def test_graph_rag_end_to_end_fusion():
    """Verify GraphRAGRetriever correlates multi-alert symptoms and retrieves root-cause runbooks."""
    kg = InfrastructureKnowledgeGraph.from_json_file(TOPOLOGY_PATH)

    chunks = MarkdownRunbookChunker.chunk_directory(RUNBOOKS_DIR)
    vector_store = QdrantRunbookStore(
        collection_name="test_graph_rag_runbooks",
        embed_fn=mock_domain_embedder,
        vector_size=4,
    )
    hybrid = HybridRunbookRetriever(vector_store=vector_store)
    hybrid.index_chunks(chunks)

    reranker = CrossEncoderReranker(score_fn=mock_cross_encoder_scorer)
    pipeline = TwoStageRAGPipeline(hybrid_retriever=hybrid, reranker=reranker)
    graph_rag = GraphRAGRetriever(knowledge_graph=kg, rag_pipeline=pipeline)

    # Notice: query never mentions "Aurora" or "RDS" explicitly — only generic service timeouts!
    # The Knowledge Graph correlates orders-api + payment-ingress -> orders-db-aurora (rds),
    # guiding Hybrid + Cross-Encoder RAG to retrieve RB-DB-001!
    context = graph_rag.investigate(
        query="High latency and 504 timeouts across checkout microservices",
        alerting_resources=["orders-api", "payment-ingress"],
        top_k=2,
    )

    assert context.suspected_root_causes == ["orders-db-aurora"]
    assert context.primary_blast_radius is not None
    assert "checkout-web" in context.primary_blast_radius.all_impacted_resources
    assert len(context.retrieved_runbooks) == 2
    assert context.retrieved_runbooks[0]["runbook_id"] == "RB-DB-001"
    assert "=== INFRASTRUCTURE TOPOLOGY CONTEXT ===" in context.prompt_context
    assert "=== RETRIEVED RUNBOOK EVIDENCE ===" in context.prompt_context
    assert "RB-DB-001" in context.prompt_context

