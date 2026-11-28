from __future__ import annotations

from collections import deque
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.action_catalog import default_action_catalog
from core.models import CandidateAction, CandidateTest, ClinicalDecisionContext, DiagnosisHypothesis, LatentStateDefinition
from evidence.cost_catalog import TEST_CATALOG
from evidence.disease_profiles import DISEASE_PROFILES
from evidence.latent_state_catalog import LATENT_STATE_CATALOG


NodeType = Literal["disease", "mechanism", "finding", "test", "action", "modifier", "syndrome_family"]
EdgeType = Literal[
    "causes",
    "increases_likelihood",
    "decreases_likelihood",
    "manifests_as",
    "modifies_interpretation",
    "overlaps_with",
    "explains_away",
    "clarifies",
    "ruled_out_by",
    "treated_by",
    "worsened_by",
    "downstream_of",
    "belongs_to_syndrome_family",
]


class OntologyNode(BaseModel):
    slug: str
    name: str
    node_type: NodeType
    category: str = "general"
    description: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class OntologyEdge(BaseModel):
    source_slug: str
    target_slug: str
    edge_type: EdgeType
    note: str = ""
    weight: float = Field(default=1.0, ge=0.0)


class PRIORIXOntology(BaseModel):
    nodes: dict[str, OntologyNode] = Field(default_factory=dict)
    edges: list[OntologyEdge] = Field(default_factory=list)

    def add_node(self, node: OntologyNode) -> None:
        self.nodes[node.slug] = node

    def add_edge(self, edge: OntologyEdge) -> None:
        if edge.source_slug not in self.nodes or edge.target_slug not in self.nodes:
            return
        if edge in self.edges:
            return
        self.edges.append(edge)

    def get_node(self, slug: str) -> OntologyNode | None:
        return self.nodes.get(slug)

    def outgoing(
        self,
        slug: str,
        *,
        edge_type: EdgeType | None = None,
    ) -> list[OntologyEdge]:
        return [
            edge
            for edge in self.edges
            if edge.source_slug == slug and (edge_type is None or edge.edge_type == edge_type)
        ]

    def incoming(
        self,
        slug: str,
        *,
        edge_type: EdgeType | None = None,
    ) -> list[OntologyEdge]:
        return [
            edge
            for edge in self.edges
            if edge.target_slug == slug and (edge_type is None or edge.edge_type == edge_type)
        ]

    def syndrome_families_for(self, slug: str) -> list[str]:
        return [edge.target_slug for edge in self.outgoing(slug, edge_type="belongs_to_syndrome_family")]

    def related_findings(self, slug: str) -> set[str]:
        return {
            edge.target_slug
            for edge in self.outgoing(slug)
            if self.nodes.get(edge.target_slug, None) and self.nodes[edge.target_slug].node_type == "finding"
        }

    def shared_findings(self, left_slug: str, right_slug: str) -> list[str]:
        return sorted(self.related_findings(left_slug) & self.related_findings(right_slug))

    def disease_overlaps(self, slug: str) -> list[str]:
        overlap_slugs = {edge.target_slug for edge in self.outgoing(slug, edge_type="overlaps_with")}
        overlap_slugs.update(edge.source_slug for edge in self.incoming(slug, edge_type="overlaps_with"))
        return sorted(overlap_slugs)

    def clarifying_tests(self, hypothesis_slugs: list[str]) -> list[str]:
        hypothesis_set = set(hypothesis_slugs)
        clarifiers: list[tuple[str, int]] = []
        for node_slug, node in self.nodes.items():
            if node.node_type != "test":
                continue
            clarified = {
                edge.target_slug
                for edge in self.outgoing(node_slug, edge_type="clarifies")
                if edge.target_slug in hypothesis_set
            }
            if clarified:
                clarifiers.append((node_slug, len(clarified)))
        clarifiers.sort(key=lambda item: item[1], reverse=True)
        return [slug for slug, _ in clarifiers]

    def treatment_edges_for_action(self, action_slug: str) -> list[OntologyEdge]:
        return [
            edge
            for edge in self.outgoing(action_slug)
            if edge.edge_type in {"treated_by", "worsened_by", "clarifies"}
        ]

    def find_paths(
        self,
        start_slug: str,
        end_slug: str,
        *,
        max_depth: int = 3,
    ) -> list[list[OntologyEdge]]:
        if start_slug not in self.nodes or end_slug not in self.nodes:
            return []
        if start_slug == end_slug:
            return [[]]

        queue: deque[tuple[str, list[OntologyEdge]]] = deque([(start_slug, [])])
        found_paths: list[list[OntologyEdge]] = []
        visited_depth: dict[str, int] = {start_slug: 0}
        while queue:
            current_slug, path = queue.popleft()
            if len(path) >= max_depth:
                continue
            for edge in self.outgoing(current_slug):
                new_path = [*path, edge]
                if edge.target_slug == end_slug:
                    found_paths.append(new_path)
                    continue
                next_depth = len(new_path)
                if visited_depth.get(edge.target_slug, max_depth + 1) < next_depth:
                    continue
                visited_depth[edge.target_slug] = next_depth
                queue.append((edge.target_slug, new_path))
        return found_paths

    def formatted_path(self, path: list[OntologyEdge]) -> str:
        if not path:
            return ""
        parts = [self.nodes.get(path[0].source_slug, OntologyNode(slug=path[0].source_slug, name=path[0].source_slug, node_type="finding")).name]
        for edge in path:
            target = self.nodes.get(edge.target_slug)
            parts.append(edge.edge_type.replace("_", " "))
            parts.append(target.name if target else edge.target_slug)
        return " -> ".join(parts)


_CATEGORY_TO_SYNDROME: tuple[tuple[str, str], ...] = (
    ("shock", "multisystem"),
    ("mixed", "multisystem"),
    ("hemodynamic", "multisystem"),
    ("critical", "multisystem"),
    ("multisystem", "multisystem"),
    ("cardio", "cardiac"),
    ("vascular", "cardiac"),
    ("respir", "respiratory"),
    ("infect", "infectious"),
    ("sepsis", "infectious"),
    ("septic", "infectious"),
    ("neuro", "neurologic"),
    ("encephal", "neurologic"),
    ("mening", "neurologic"),
    ("gastro", "gi_bleed"),
    ("hemorr", "gi_bleed"),
    ("bleed", "gi_bleed"),
    ("renal", "renal"),
    ("kidney", "renal"),
    ("metab", "metabolic"),
    ("electrolyte", "metabolic"),
    ("tox", "tox"),
    ("drug", "tox"),
    ("medication", "tox"),
)

_DISEASE_MECHANISM_LINKS: dict[str, tuple[str, ...]] = {
    "pe": ("obstructive_physiology", "thrombotic_ischemic_tendency"),
    "pneumonia": ("distributive_physiology",),
    "heart_failure": ("venous_congestion", "impaired_contractility", "fluid_intolerance"),
    "acs": ("thrombotic_ischemic_tendency", "impaired_contractility"),
    "upper_gi_bleed": (
        "hemorrhagic_tendency_active_blood_loss",
        "low_effective_arterial_volume",
        "medication_toxicity_effect",
    ),
    "hsv_encephalitis": ("distributive_physiology",),
    "non_hsv_temporal_encephalitis": ("distributive_physiology",),
    "bacterial_meningitis": ("distributive_physiology",),
    "pyelonephritis_urosepsis": ("distributive_physiology", "low_effective_arterial_volume"),
    "urinary_obstruction": ("post_renal_obstruction",),
    "metabolic_encephalopathy": ("metabolic_derangement",),
    "iatrogenic_medication_toxicity": ("medication_toxicity_effect", "metabolic_derangement"),
}

from evidence.catalog_expansion import MECHANISM_LINKS as _EXPANSION_MECHANISMS  # noqa: E402

_DISEASE_MECHANISM_LINKS.update(_EXPANSION_MECHANISMS)

_MODIFIER_NODES: tuple[OntologyNode, ...] = (
    OntologyNode(
        slug="renal_impairment_modifier",
        name="Renal impairment",
        node_type="modifier",
        category="context_modifier",
        description="Changes biomarker interpretation and procedure risk in cardiorenal cases.",
    ),
    OntologyNode(
        slug="anticoagulation_modifier",
        name="Anticoagulation exposure",
        node_type="modifier",
        category="context_modifier",
        description="Amplifies hemorrhagic risk and interpretation of bleeding findings.",
    ),
)

_MODIFIER_EDGES: tuple[OntologyEdge, ...] = (
    OntologyEdge(
        source_slug="renal_impairment_modifier",
        target_slug="bnp_elevated",
        edge_type="modifies_interpretation",
        note="CKD raises baseline natriuretic peptides, so BNP alone is less decisive.",
    ),
    OntologyEdge(
        source_slug="renal_impairment_modifier",
        target_slug="cta_pe",
        edge_type="worsened_by",
        note="Contrast burden matters more when kidney reserve is reduced.",
    ),
    OntologyEdge(
        source_slug="anticoagulation_modifier",
        target_slug="hemorrhagic_tendency_active_blood_loss",
        edge_type="increases_likelihood",
        note="Anticoagulation increases the plausibility and severity of hemorrhagic physiology.",
    ),
)


def _syndrome_family_from_category(category: str) -> list[str]:
    category_lower = str(category or "").lower()
    families: list[str] = []
    for token, family in _CATEGORY_TO_SYNDROME:
        if token in category_lower and family not in families:
            families.append(family)
    if not families:
        families.append("multisystem")
    return families


def _ensure_finding_node(ontology: PRIORIXOntology, finding_key: str, label: str) -> None:
    if finding_key in ontology.nodes:
        return
    ontology.add_node(
        OntologyNode(
            slug=finding_key,
            name=label,
            node_type="finding",
            category="clinical_finding",
        )
    )


def _add_syndrome_edges(ontology: PRIORIXOntology, slug: str, category: str) -> None:
    for family in _syndrome_family_from_category(category):
        if family not in ontology.nodes:
            ontology.add_node(
                OntologyNode(
                    slug=family,
                    name=family.replace("_", " ").title(),
                    node_type="syndrome_family",
                    category="syndrome_family",
                )
            )
        ontology.add_edge(
            OntologyEdge(
                source_slug=slug,
                target_slug=family,
                edge_type="belongs_to_syndrome_family",
            )
        )


def _add_disease_nodes(ontology: PRIORIXOntology) -> None:
    for profile in DISEASE_PROFILES.values():
        ontology.add_node(
            OntologyNode(
                slug=profile.slug,
                name=profile.name,
                node_type="disease",
                category=profile.category,
                description=profile.description,
                metadata={"dangerous": profile.dangerous, "urgency_weight": profile.urgency_weight},
            )
        )
        _add_syndrome_edges(ontology, profile.slug, profile.category)
        hypothesis: DiagnosisHypothesis = profile.to_hypothesis()
        for evidence in hypothesis.supporting_findings:
            _ensure_finding_node(ontology, evidence.finding_key, evidence.label)
            ontology.add_edge(
                OntologyEdge(
                    source_slug=profile.slug,
                    target_slug=evidence.finding_key,
                    edge_type="manifests_as",
                    note=evidence.rationale,
                    weight=evidence.lr.positive_lr,
                )
            )
        for evidence in hypothesis.contradicting_findings:
            _ensure_finding_node(ontology, evidence.finding_key, evidence.label)
            ontology.add_edge(
                OntologyEdge(
                    source_slug=profile.slug,
                    target_slug=evidence.finding_key,
                    edge_type="ruled_out_by",
                    note=evidence.rationale,
                    weight=evidence.lr.negative_lr,
                )
            )
        for mechanism_slug in _DISEASE_MECHANISM_LINKS.get(profile.slug, ()):
            if mechanism_slug in ontology.nodes:
                ontology.add_edge(
                    OntologyEdge(
                        source_slug=profile.slug,
                        target_slug=mechanism_slug,
                        edge_type="causes",
                    )
                )


def _add_mechanism_nodes(ontology: PRIORIXOntology) -> None:
    for definition in LATENT_STATE_CATALOG.values():
        ontology.add_node(
            OntologyNode(
                slug=definition.slug,
                name=definition.name,
                node_type="mechanism",
                category=definition.category,
                description=definition.description,
            )
        )
        _add_syndrome_edges(ontology, definition.slug, definition.category)
        for evidence in definition.supporting_findings:
            _ensure_finding_node(ontology, evidence.finding_key, evidence.label)
            ontology.add_edge(
                OntologyEdge(
                    source_slug=definition.slug,
                    target_slug=evidence.finding_key,
                    edge_type="manifests_as",
                    note=evidence.rationale,
                    weight=evidence.lr.positive_lr,
                )
            )
        for evidence in definition.contradicting_findings:
            _ensure_finding_node(ontology, evidence.finding_key, evidence.label)
            ontology.add_edge(
                OntologyEdge(
                    source_slug=definition.slug,
                    target_slug=evidence.finding_key,
                    edge_type="decreases_likelihood",
                    note=evidence.rationale,
                    weight=evidence.lr.negative_lr,
                )
            )


def _add_test_nodes(ontology: PRIORIXOntology) -> None:
    for candidate in TEST_CATALOG.values():
        candidate_test: CandidateTest = candidate
        ontology.add_node(
            OntologyNode(
                slug=candidate_test.slug,
                name=candidate_test.name,
                node_type="test",
                category="diagnostic_test",
                description=candidate_test.mechanistic_note or candidate_test.evidence_note or "",
                metadata={"direct_cost": candidate_test.direct_cost, "bedside": candidate_test.bedside},
            )
        )
        for diagnosis_slug in candidate_test.target_diagnoses:
            ontology.add_edge(
                OntologyEdge(
                    source_slug=candidate_test.slug,
                    target_slug=diagnosis_slug,
                    edge_type="clarifies",
                )
            )
        for state_slug in candidate_test.target_states:
            ontology.add_edge(
                OntologyEdge(
                    source_slug=candidate_test.slug,
                    target_slug=state_slug,
                    edge_type="clarifies",
                )
            )


def _add_action_nodes(ontology: PRIORIXOntology, actions: list[CandidateAction]) -> None:
    for action in actions:
        ontology.add_node(
            OntologyNode(
                slug=action.slug,
                name=action.name,
                node_type="action",
                category=action.category,
                description=action.note,
                metadata={"kind": action.kind, "burden": action.burden, "bedside": action.bedside},
            )
        )
        for diagnosis_slug in action.target_diagnoses:
            ontology.add_edge(
                OntologyEdge(
                    source_slug=action.slug,
                    target_slug=diagnosis_slug,
                    edge_type="clarifies" if action.kind == "diagnostic_action" else "treated_by",
                )
            )
        for state_slug, weight in action.helps_states.items():
            ontology.add_edge(
                OntologyEdge(
                    source_slug=action.slug,
                    target_slug=state_slug,
                    edge_type="treated_by",
                    weight=weight,
                )
            )
        for state_slug, weight in action.harms_states.items():
            ontology.add_edge(
                OntologyEdge(
                    source_slug=action.slug,
                    target_slug=state_slug,
                    edge_type="worsened_by",
                    weight=weight,
                )
            )
        for state_slug, weight in action.info_states.items():
            ontology.add_edge(
                OntologyEdge(
                    source_slug=action.slug,
                    target_slug=state_slug,
                    edge_type="clarifies",
                    weight=weight,
                )
            )


def _add_runtime_context_findings(
    ontology: PRIORIXOntology,
    context: ClinicalDecisionContext | None,
) -> None:
    if context is None:
        return
    for finding in context.findings:
        if not finding.present:
            continue
        _ensure_finding_node(ontology, finding.key, finding.label)


def _add_runtime_hypotheses(
    ontology: PRIORIXOntology,
    hypotheses: list[DiagnosisHypothesis] | None,
) -> set[str]:
    if not hypotheses:
        return set()

    runtime_disease_slugs: set[str] = set()
    for hypothesis in hypotheses:
        runtime_disease_slugs.add(hypothesis.slug)
        existing = ontology.get_node(hypothesis.slug)
        if existing is None:
            ontology.add_node(
                OntologyNode(
                    slug=hypothesis.slug,
                    name=hypothesis.name,
                    node_type="disease",
                    category=hypothesis.category,
                    description=f"Runtime hypothesis: {hypothesis.name}",
                    metadata={
                        "dangerous": hypothesis.dangerous,
                        "urgency_weight": hypothesis.urgency_weight,
                        "runtime_added": True,
                    },
                )
            )
        _add_syndrome_edges(ontology, hypothesis.slug, hypothesis.category)
        for evidence in hypothesis.supporting_findings:
            _ensure_finding_node(ontology, evidence.finding_key, evidence.label)
            ontology.add_edge(
                OntologyEdge(
                    source_slug=hypothesis.slug,
                    target_slug=evidence.finding_key,
                    edge_type="manifests_as",
                    note=evidence.rationale,
                    weight=evidence.lr.positive_lr,
                )
            )
        for evidence in hypothesis.contradicting_findings:
            _ensure_finding_node(ontology, evidence.finding_key, evidence.label)
            ontology.add_edge(
                OntologyEdge(
                    source_slug=hypothesis.slug,
                    target_slug=evidence.finding_key,
                    edge_type="ruled_out_by",
                    note=evidence.rationale,
                    weight=evidence.lr.negative_lr,
                )
            )
    return runtime_disease_slugs


def _add_runtime_tests(
    ontology: PRIORIXOntology,
    candidate_tests: list[CandidateTest] | None,
) -> None:
    if not candidate_tests:
        return

    for candidate_test in candidate_tests:
        existing = ontology.get_node(candidate_test.slug)
        if existing is None:
            ontology.add_node(
                OntologyNode(
                    slug=candidate_test.slug,
                    name=candidate_test.name,
                    node_type="test",
                    category="diagnostic_test",
                    description=candidate_test.mechanistic_note or candidate_test.evidence_note or "",
                    metadata={
                        "direct_cost": candidate_test.direct_cost,
                        "bedside": candidate_test.bedside,
                        "runtime_added": True,
                    },
                )
            )
        for diagnosis_slug in candidate_test.target_diagnoses:
            if diagnosis_slug not in ontology.nodes:
                continue
            ontology.add_edge(
                OntologyEdge(
                    source_slug=candidate_test.slug,
                    target_slug=diagnosis_slug,
                    edge_type="clarifies",
                )
            )
        for state_slug in candidate_test.target_states:
            if state_slug not in ontology.nodes:
                continue
            ontology.add_edge(
                OntologyEdge(
                    source_slug=candidate_test.slug,
                    target_slug=state_slug,
                    edge_type="clarifies",
                )
            )


def _add_runtime_overlap_edges(
    ontology: PRIORIXOntology,
    runtime_disease_slugs: set[str],
) -> None:
    if not runtime_disease_slugs:
        return

    disease_slugs = [slug for slug, node in ontology.nodes.items() if node.node_type == "disease"]
    for left_slug in runtime_disease_slugs:
        for right_slug in disease_slugs:
            if left_slug == right_slug:
                continue
            shared = ontology.shared_findings(left_slug, right_slug)
            if len(shared) < 2:
                continue
            ontology.add_edge(
                OntologyEdge(
                    source_slug=left_slug,
                    target_slug=right_slug,
                    edge_type="overlaps_with",
                    note=f"Shared findings: {', '.join(shared[:3])}",
                    weight=min(len(shared) / 5.0, 1.0),
                )
            )


def _add_overlap_edges(ontology: PRIORIXOntology) -> None:
    disease_slugs = [slug for slug, node in ontology.nodes.items() if node.node_type == "disease"]
    for index, left_slug in enumerate(disease_slugs):
        for right_slug in disease_slugs[index + 1 :]:
            shared = ontology.shared_findings(left_slug, right_slug)
            if len(shared) < 2:
                continue
            ontology.add_edge(
                OntologyEdge(
                    source_slug=left_slug,
                    target_slug=right_slug,
                    edge_type="overlaps_with",
                    note=f"Shared findings: {', '.join(shared[:3])}",
                    weight=min(len(shared) / 5.0, 1.0),
                )
            )


def build_priorix_ontology(*, actions: list[CandidateAction] | None = None) -> PRIORIXOntology:
    """Build the lightweight internal ontology that supports constraints and explanations."""

    ontology = PRIORIXOntology()
    _add_mechanism_nodes(ontology)
    _add_disease_nodes(ontology)
    _add_test_nodes(ontology)
    for modifier in _MODIFIER_NODES:
        ontology.add_node(modifier)
    for edge in _MODIFIER_EDGES:
        ontology.add_edge(edge)
    _add_action_nodes(ontology, actions or default_action_catalog())
    _add_overlap_edges(ontology)
    return ontology


def augment_priorix_ontology(
    base_ontology: PRIORIXOntology,
    *,
    context: ClinicalDecisionContext | None = None,
    hypotheses: list[DiagnosisHypothesis] | None = None,
    candidate_tests: list[CandidateTest] | None = None,
    actions: list[CandidateAction] | None = None,
) -> PRIORIXOntology:
    """Create a per-run ontology that absorbs runtime hypotheses, findings, tests, and actions."""

    ontology = base_ontology.model_copy(deep=True)
    _add_runtime_context_findings(ontology, context)
    runtime_disease_slugs = _add_runtime_hypotheses(ontology, hypotheses)
    _add_runtime_tests(ontology, candidate_tests)
    if actions:
        _add_action_nodes(ontology, actions)
    _add_runtime_overlap_edges(ontology, runtime_disease_slugs)
    return ontology
