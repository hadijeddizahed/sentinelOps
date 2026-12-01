import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set
import networkx as nx
from pydantic import BaseModel, Field

TierLevel = Literal["tier-0", "tier-1", "tier-2"]


class InfraNode(BaseModel):
    """Metadata describing a cloud infrastructure component in the topology graph."""
    resource_id: str = Field(description="Unique identifier, e.g., orders-db-aurora")
    resource_type: str = Field(description="e.g., AuroraPostgreSQL, K8sDeployment, NATGateway, SQS")
    service_domain: str = Field(description="Maps to runbook service metadata: rds, kubernetes, vpc")
    tier: TierLevel = Field(default="tier-1", description="Business criticality tier (tier-0 is highest)")
    owner_team: str = Field(default="platform-sre")


class InfraEdge(BaseModel):
    """Directed failure-propagation relationship (provider -> consumer)."""
    provider: str
    consumer: str
    relation: str = Field(default="SUPPORTS")


class TopologySpec(BaseModel):
    """Validated schema for external topology payloads (JSON/IaC/APM exports)."""
    nodes: List[InfraNode]
    edges: List[InfraEdge]


class BlastRadiusReport(BaseModel):
    """Structured downstream impact analysis when a component degrades or fails."""
    source_resource: str
    impacted_by_hop: Dict[int, List[str]] = Field(default_factory=dict)
    all_impacted_resources: List[str] = Field(default_factory=list)
    tier0_impacted: List[str] = Field(default_factory=list)
    impacted_service_domains: List[str] = Field(default_factory=list)
    summary: str = Field(description="Compact, token-efficient summary for LLM prompt injection")


class RootCauseTrace(BaseModel):
    """Upstream dependency trace for a symptom component."""
    symptom_resource: str
    upstream_candidates: List[str] = Field(default_factory=list)
    propagation_paths: Dict[str, List[str]] = Field(
        default_factory=dict,
        description="Shortest failure path from each upstream candidate to the symptom resource",
    )


class InfrastructureKnowledgeGraph:
    """Directed cloud dependency graph using failure-propagation edges (provider -> consumer)."""

    def __init__(self) -> None:
        self.graph: nx.DiGraph = nx.DiGraph()
        self._nodes: Dict[str, InfraNode] = {}

    def add_resource(self, node: InfraNode) -> None:
        """Register a cloud resource node in the knowledge graph."""
        self._nodes[node.resource_id] = node
        self.graph.add_node(node.resource_id, **node.model_dump())

    def add_dependency(
        self,
        provider_id: str,
        consumer_id: str,
        relation: str = "SUPPORTS",
    ) -> None:
        """Add a directed failure-propagation edge: if provider_id fails, consumer_id is impacted."""
        if provider_id not in self._nodes:
            raise ValueError(f"Unknown provider resource: '{provider_id}'")
        if consumer_id not in self._nodes:
            raise ValueError(f"Unknown consumer resource: '{consumer_id}'")
        self.graph.add_edge(provider_id, consumer_id, relation=relation)

    def get_node(self, resource_id: str) -> Optional[InfraNode]:
        """Retrieve typed node metadata if present."""
        return self._nodes.get(resource_id)

    def compute_blast_radius(self, resource_id: str) -> BlastRadiusReport:
        """Compute transitive downstream impact grouped by shortest-path hop depth."""
        if resource_id not in self.graph:
            return BlastRadiusReport(
                source_resource=resource_id,
                summary=f"Resource '{resource_id}' not found in infrastructure topology graph.",
            )

        lengths: Dict[str, int] = nx.single_source_shortest_path_length(self.graph, resource_id)
        lengths.pop(resource_id, None)  # Exclude the source component itself

        impacted_by_hop: Dict[int, List[str]] = {}
        for target_id, hop in sorted(lengths.items(), key=lambda x: (x[1], x[0])):
            impacted_by_hop.setdefault(hop, []).append(target_id)

        all_impacted = [rid for hop in sorted(impacted_by_hop) for rid in impacted_by_hop[hop]]

        tier0_impacted = [
            rid for rid in all_impacted if self._nodes[rid].tier == "tier-0"
        ]

        # Collect unique runbook service domains (source + impacted)
        domains: Set[str] = {self._nodes[resource_id].service_domain}
        for rid in all_impacted:
            domains.add(self._nodes[rid].service_domain)

        # Build concise LLM-friendly topology summary
        hop_lines = [
            f"Hop {hop}: {', '.join(nodes)}" for hop, nodes in sorted(impacted_by_hop.items())
        ]
        summary = (
            f"Blast Radius for '{resource_id}' ({self._nodes[resource_id].resource_type}, "
            f"{self._nodes[resource_id].tier}): {len(all_impacted)} downstream resource(s) impacted. "
            f"Tier-0 Critical Impact: {tier0_impacted or ['None']}. "
            + (" | ".join(hop_lines) if hop_lines else "No downstream dependents.")
        )

        return BlastRadiusReport(
            source_resource=resource_id,
            impacted_by_hop=impacted_by_hop,
            all_impacted_resources=all_impacted,
            tier0_impacted=tier0_impacted,
            impacted_service_domains=sorted(domains),
            summary=summary,
        )

    def trace_upstream_dependencies(self, resource_id: str) -> RootCauseTrace:
        """Trace all upstream dependencies that could cause failure in resource_id."""
        if resource_id not in self.graph:
            return RootCauseTrace(symptom_resource=resource_id)

        ancestors = sorted(nx.ancestors(self.graph, resource_id))
        paths: Dict[str, List[str]] = {}
        for anc in ancestors:
            paths[anc] = nx.shortest_path(self.graph, source=anc, target=resource_id)

        # Order candidates by distance (deepest foundational dependencies first)
        ordered_candidates = sorted(
            ancestors,
            key=lambda a: (len(paths[a]), a),
            reverse=True,
        )
        return RootCauseTrace(
            symptom_resource=resource_id,
            upstream_candidates=ordered_candidates,
            propagation_paths=paths,
        )

    def find_common_root_causes(self, alerting_resources: List[str]) -> List[str]:
        """Given multiple alerting resources, find shared upstream bottlenecks via set intersection."""
        valid_alerts = [r for r in alerting_resources if r in self.graph]
        if not valid_alerts:
            return []

        # Include each alerting node itself + its ancestors in case the root itself also alerted
        dependency_sets: List[Set[str]] = []
        for res in valid_alerts:
            anc = nx.ancestors(self.graph, res)
            dependency_sets.append(anc | {res})

        common = set.intersection(*dependency_sets)

        # Rank foundational bottlenecks first (nodes with the largest downstream blast radius)
        return sorted(
            common,
            key=lambda n: (-len(nx.descendants(self.graph, n)), n),
        )

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "InfrastructureKnowledgeGraph":
        """Build a validated knowledge graph from a dictionary payload (e.g., API/APM export)."""
        spec = TopologySpec.model_validate(payload)
        kg = cls()
        for node in spec.nodes:
            kg.add_resource(node)
        for edge in spec.edges:
            kg.add_dependency(edge.provider, edge.consumer, relation=edge.relation)
        return kg

    @classmethod
    def from_json_file(cls, path: Path) -> "InfrastructureKnowledgeGraph":
        """Load a validated knowledge graph from a JSON topology file."""
        raw_data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw_data)