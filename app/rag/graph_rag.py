from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.rag.knowledge_graph import (
    BlastRadiusReport,
    InfrastructureKnowledgeGraph,
    RootCauseTrace,
)
from app.rag.reranking import TwoStageRAGPipeline


class GraphRAGContext(BaseModel):
    """Unified Graph + Hybrid RAG evidence package returned for an incident."""
    query: str
    alerting_resources: List[str]
    suspected_root_causes: List[str] = Field(default_factory=list)
    primary_blast_radius: Optional[BlastRadiusReport] = None
    upstream_traces: List[RootCauseTrace] = Field(default_factory=list)
    retrieved_runbooks: List[Dict[str, Any]] = Field(default_factory=list)
    prompt_context: str = Field(
        description="Compact, grounded context combining graph topology and retrieved runbooks"
    )


class GraphRAGRetriever:
    """Fuses NetworkX infrastructure topology with Two-Stage Hybrid + Cross-Encoder RAG."""

    def __init__(
        self,
        knowledge_graph: InfrastructureKnowledgeGraph,
        rag_pipeline: TwoStageRAGPipeline,
    ) -> None:
        self.knowledge_graph = knowledge_graph
        self.rag_pipeline = rag_pipeline

    def investigate(
        self,
        query: str,
        alerting_resources: List[str],
        top_k: int = 3,
        service_filter: Optional[str] = None,
    ) -> GraphRAGContext:
        """Correlate alerting resources in the graph, then retrieve topology-grounded runbooks."""
        # 1. Correlate common upstream root causes only when multiple resources alert simultaneously
        suspected_roots = (
            self.knowledge_graph.find_common_root_causes(alerting_resources)
            if len(alerting_resources) > 1
            else list(alerting_resources)
        )

        # Pick the primary resource for blast radius (correlated shared root for multi-alert, else the alerting node)
        primary_target = (
            suspected_roots[0]
            if suspected_roots
            else (alerting_resources[0] if alerting_resources else None)
        )

        # 2. Compute blast radius and upstream traces deterministically
        blast_radius = (
            self.knowledge_graph.compute_blast_radius(primary_target)
            if primary_target
            else None
        )
        upstream_traces = [
            self.knowledge_graph.trace_upstream_dependencies(res)
            for res in alerting_resources
        ]

        # 3. Enrich RAG query with graph-discovered root-cause metadata
        enriched_query = query
        if primary_target:
            node = self.knowledge_graph.get_node(primary_target)
            if node:
                enriched_query = (
                    f"{query} {node.resource_id} {node.resource_type} {node.service_domain}"
                )

        # 4. Run Stage 1 (Hybrid BM25+Qdrant RRF) + Stage 2 (Cross-Encoder Reranker)
        runbooks = self.rag_pipeline.retrieve_and_rerank(
            query=enriched_query,
            top_k=top_k,
            service_filter=service_filter,
        )

        # 5. Assemble concise, high-signal prompt context
        prompt_context = self._format_prompt_context(
            suspected_roots=suspected_roots,
            blast_radius=blast_radius,
            runbooks=runbooks,
        )

        return GraphRAGContext(
            query=query,
            alerting_resources=alerting_resources,
            suspected_root_causes=suspected_roots,
            primary_blast_radius=blast_radius,
            upstream_traces=upstream_traces,
            retrieved_runbooks=runbooks,
            prompt_context=prompt_context,
        )

    @staticmethod
    def _format_prompt_context(
        suspected_roots: List[str],
        blast_radius: Optional[BlastRadiusReport],
        runbooks: List[Dict[str, Any]],
    ) -> str:
        """Render a compact, citation-ready context block for downstream LLM agents."""
        sections: List[str] = ["=== INFRASTRUCTURE TOPOLOGY CONTEXT ==="]

        if suspected_roots:
            sections.append(f"Correlated Root-Cause Candidates: {', '.join(suspected_roots)}")
        if blast_radius:
            sections.append(blast_radius.summary)

        sections.append("\n=== RETRIEVED RUNBOOK EVIDENCE ===")
        if not runbooks:
            sections.append("No matching runbooks retrieved.")
        else:
            for idx, doc in enumerate(runbooks, start=1):
                rb_id = doc.get("runbook_id", "UNKNOWN")
                section = doc.get("section_title", "General")
                score = doc.get("rerank_score", 0.0)
                content = doc.get("content", "")
                sections.append(
                    f"[{idx}] {rb_id} — {section} (rerank_score={score:.2f})\n{content}"
                )

        return "\n".join(sections)