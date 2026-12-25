import json
import math
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Set
from pydantic import BaseModel, Field

STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "if", "in", "into", "is", "it", "of", "on", "or", "that", "the",
    "their", "this", "to", "was", "we", "will", "with", "should", "must",
}


class EvalCase(BaseModel):
    """Single golden benchmark case for RAG evaluation."""
    case_id: str
    split: Literal["dev", "held_out"] = "dev"
    category: str
    query: str
    alerting_resources: List[str] = Field(default_factory=list)
    expected_runbook_id: Optional[str] = None
    expected_section: Optional[str] = None
    relevance_grades: Dict[str, int] = Field(default_factory=dict)
    expected_abstain: bool = False


class FaithfulnessReport(BaseModel):
    """Claim-level groundedness and citation verification report."""
    total_claims: int
    supported_claims: int
    faithfulness_score: float = Field(ge=0.0, le=1.0)
    cited_runbooks: List[str] = Field(default_factory=list)
    phantom_citations: List[str] = Field(default_factory=list)
    unsupported_claims: List[str] = Field(default_factory=list)


class CaseEvaluationResult(BaseModel):
    """Per-case evaluation metrics for one benchmark query."""
    case_id: str
    category: str
    expected_abstain: bool
    abstained: bool
    abstention_correct: Optional[bool] = None
    recall_at_k: Optional[float] = None
    reciprocal_rank: Optional[float] = None
    ndcg_at_k: Optional[float] = None
    retrieved_keys: List[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class BenchmarkSummary(BaseModel):
    """Aggregated retrieval and abstention benchmark report."""
    system_name: str
    k: int
    total_cases: int
    positive_cases: int
    abstention_cases: int
    mean_recall_at_k: float
    mrr: float
    mean_ndcg_at_k: float
    abstention_accuracy: float
    avg_latency_ms: float
    per_case_results: List[CaseEvaluationResult] = Field(default_factory=list)

    def to_markdown_report(self) -> str:
        """Render a readable Markdown benchmark summary table."""
        lines = [
            f"### Benchmark Report: {self.system_name} (top_k={self.k})",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Total Cases | {self.total_cases} ({self.positive_cases} positive, {self.abstention_cases} abstention) |",
            f"| Recall@{self.k} | {self.mean_recall_at_k:.2%} |",
            f"| MRR | {self.mrr:.4f} |",
            f"| nDCG@{self.k} | {self.mean_ndcg_at_k:.4f} |",
            f"| Abstention Accuracy | {self.abstention_accuracy:.2%} |",
            f"| Avg Latency | {self.avg_latency_ms:.2f} ms |",
        ]
        return "\n".join(lines)


def compute_recall_at_k(
    retrieved_runbook_ids: List[str],
    expected_runbook_id: str,
    k: int = 3,
) -> float:
    """Return 1.0 if expected_runbook_id appears in the top-k retrieved results, else 0.0."""
    return 1.0 if expected_runbook_id in retrieved_runbook_ids[:k] else 0.0


def compute_reciprocal_rank(
    retrieved_runbook_ids: List[str],
    expected_runbook_id: str,
    k: int = 3,
) -> float:
    """Return 1/rank for the first appearance of expected_runbook_id in top-k, else 0.0."""
    for rank, rb_id in enumerate(retrieved_runbook_ids[:k], start=1):
        if rb_id == expected_runbook_id:
            return 1.0 / rank
    return 0.0


def _dcg(relevances: List[int], k: int) -> float:
    return sum(
        (2**rel - 1) / math.log2(rank + 1)
        for rank, rel in enumerate(relevances[:k], start=1)
    )


def compute_ndcg_at_k(
    retrieved_keys: List[str],
    relevance_grades: Dict[str, int],
    k: int = 3,
) -> float:
    """Compute graded Normalized Discounted Cumulative Gain (nDCG@K).

    Keys follow '<runbook_id>:<section_title>' format.
    """
    if not relevance_grades:
        return 0.0

    seen: Set[str] = set()
    actual_rels: List[int] = []
    for key in retrieved_keys[:k]:
        if key in seen:
            actual_rels.append(0)
        else:
            seen.add(key)
            actual_rels.append(relevance_grades.get(key, 0))

    ideal_rels = sorted(relevance_grades.values(), reverse=True)
    idcg = _dcg(ideal_rels, k)
    if idcg == 0.0:
        return 0.0
    return _dcg(actual_rels, k) / idcg


def _extract_content_tokens(text: str) -> Set[str]:
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    return {t for t in tokens if len(t) > 2 and t not in STOPWORDS}


def evaluate_answer_faithfulness(
    answer: str,
    retrieved_chunks: List[Dict[str, Any]],
    min_token_overlap: float = 0.35,
) -> FaithfulnessReport:
    """Verify claim-level grounding and detect phantom citations against retrieved context."""
    context_text = "\n".join(str(c.get("content", "")) for c in retrieved_chunks)
    context_tokens = _extract_content_tokens(context_text)
    retrieved_runbook_ids = {
        str(c.get("runbook_id")) for c in retrieved_chunks if c.get("runbook_id")
    }

    # 1. Detect all runbook citations (e.g., RB-DB-001) and check for phantom citations
    cited_runbooks = sorted(set(re.findall(r"RB-[A-Z0-9]+-\d+", answer)))
    phantom_citations = [rb for rb in cited_runbooks if rb not in retrieved_runbook_ids]

    # 2. Split answer into atomic claims (sentences)
    raw_claims = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", answer.strip()) if s.strip()]
    if not raw_claims:
        return FaithfulnessReport(
            total_claims=0,
            supported_claims=0,
            faithfulness_score=1.0,
            cited_runbooks=cited_runbooks,
            phantom_citations=phantom_citations,
        )

    supported = 0
    unsupported_claims: List[str] = []

    for claim in raw_claims:
        claim_tokens = _extract_content_tokens(claim)
        if not claim_tokens:
            supported += 1
            continue

        # Any claim citing a phantom runbook is automatically unsupported
        claim_citations = set(re.findall(r"RB-[A-Z0-9]+-\d+", claim))
        if claim_citations - retrieved_runbook_ids:
            unsupported_claims.append(claim)
            continue

        overlap_ratio = len(claim_tokens & context_tokens) / len(claim_tokens)
        if overlap_ratio >= min_token_overlap:
            supported += 1
        else:
            unsupported_claims.append(claim)

    score = supported / len(raw_claims)
    return FaithfulnessReport(
        total_claims=len(raw_claims),
        supported_claims=supported,
        faithfulness_score=score,
        cited_runbooks=cited_runbooks,
        phantom_citations=phantom_citations,
        unsupported_claims=unsupported_claims,
    )


class RAGEvaluationHarness:
    """Reproducible evaluation runner for comparing SentinelOps RAG pipelines."""

    @staticmethod
    def load_dataset(
        path: Path,
        split: Optional[Literal["dev", "held_out"]] = None,
    ) -> List[EvalCase]:
        """Load and validate golden evaluation cases from JSON."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        cases = [EvalCase.model_validate(item) for item in raw]
        if split is not None:
            cases = [c for c in cases if c.split == split]
        return cases

    @classmethod
    def evaluate_retriever(
        cls,
        system_name: str,
        cases: List[EvalCase],
        retrieve_fn: Callable[[EvalCase, int], List[Dict[str, Any]]],
        k: int = 3,
        score_field: Optional[str] = None,
        min_score_threshold: float = 0.0,
    ) -> BenchmarkSummary:
        """Run all golden cases through retrieve_fn and aggregate IR & abstention metrics."""
        per_case: List[CaseEvaluationResult] = []
        recalls: List[float] = []
        rrs: List[float] = []
        ndcgs: List[float] = []
        abstention_checks: List[bool] = []
        latencies: List[float] = []

        for case in cases:
            start = time.perf_counter()
            results = retrieve_fn(case, k)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latencies.append(elapsed_ms)

            # Determine abstention based on empty results or top score below threshold
            if not results:
                abstained = True
            elif score_field is not None:
                top_score = float(results[0].get(score_field, 0.0))
                abstained = top_score < min_score_threshold
            else:
                abstained = False

            retrieved_rb_ids = [str(r.get("runbook_id", "")) for r in results]
            retrieved_keys = [
                f"{r.get('runbook_id', '')}:{r.get('section_title', '')}" for r in results
            ]

            if case.expected_abstain:
                is_correct = abstained is True
                abstention_checks.append(is_correct)
                per_case.append(
                    CaseEvaluationResult(
                        case_id=case.case_id,
                        category=case.category,
                        expected_abstain=True,
                        abstained=abstained,
                        abstention_correct=is_correct,
                        retrieved_keys=retrieved_keys,
                        latency_ms=elapsed_ms,
                    )
                )
            else:
                expected_rb = case.expected_runbook_id or ""
                # If the system wrongly abstained on an answerable query, IR metrics drop to 0.0
                if abstained:
                    rec, rr, ndcg = 0.0, 0.0, 0.0
                else:
                    rec = compute_recall_at_k(retrieved_rb_ids, expected_rb, k=k)
                    rr = compute_reciprocal_rank(retrieved_rb_ids, expected_rb, k=k)
                    ndcg = compute_ndcg_at_k(retrieved_keys, case.relevance_grades, k=k)

                recalls.append(rec)
                rrs.append(rr)
                ndcgs.append(ndcg)

                per_case.append(
                    CaseEvaluationResult(
                        case_id=case.case_id,
                        category=case.category,
                        expected_abstain=False,
                        abstained=abstained,
                        recall_at_k=rec,
                        reciprocal_rank=rr,
                        ndcg_at_k=ndcg,
                        retrieved_keys=retrieved_keys,
                        latency_ms=elapsed_ms,
                    )
                )

        mean_recall = sum(recalls) / len(recalls) if recalls else 0.0
        mrr = sum(rrs) / len(rrs) if rrs else 0.0
        mean_ndcg = sum(ndcgs) / len(ndcgs) if ndcgs else 0.0
        abstention_acc = (
            sum(abstention_checks) / len(abstention_checks)
            if abstention_checks
            else 1.0
        )
        avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

        return BenchmarkSummary(
            system_name=system_name,
            k=k,
            total_cases=len(cases),
            positive_cases=len(recalls),
            abstention_cases=len(abstention_checks),
            mean_recall_at_k=mean_recall,
            mrr=mrr,
            mean_ndcg_at_k=mean_ndcg,
            abstention_accuracy=abstention_acc,
            avg_latency_ms=avg_latency,
            per_case_results=per_case,
        )