from __future__ import annotations

from core.models import CandidateTest, ClinicalDecisionContext, ClinicalFinding, DiagnosisHypothesis, HypothesisEvidence, LikelihoodRatioRange
from core.ontology import augment_priorix_ontology, build_priorix_ontology


def test_ontology_contains_modifier_edge_for_ckd_and_bnp() -> None:
    ontology = build_priorix_ontology()

    modifier_edges = ontology.outgoing("renal_impairment_modifier", edge_type="modifies_interpretation")
    targets = {edge.target_slug for edge in modifier_edges}

    assert "bnp_elevated" in targets


def test_ontology_exposes_clarifying_test_for_cardiopulmonary_overlap() -> None:
    ontology = build_priorix_ontology()

    clarifiers = ontology.clarifying_tests(["heart_failure", "pe"])

    assert "bedside_echo" in clarifiers
    assert "cta_pe" in clarifiers


def test_runtime_ontology_absorbs_open_world_hypothesis_and_test() -> None:
    base = build_priorix_ontology()
    runtime = augment_priorix_ontology(
        base,
        context=ClinicalDecisionContext(
            case_id="runtime-onto-1",
            findings=[
                ClinicalFinding(key="fever", label="Fever", present=True),
                ClinicalFinding(key="neck_stiffness", label="Neck stiffness", present=True),
            ],
        ),
        hypotheses=[
            DiagnosisHypothesis(
                slug="bacterial_meningitis",
                name="Bacterial Meningitis",
                category="neurologic_infectious",
                prior=0.12,
                dangerous=True,
                urgency_weight=1.0,
                supporting_findings=[
                    HypothesisEvidence(
                        finding_key="fever",
                        label="Fever",
                        lr=LikelihoodRatioRange(positive_lr=2.2, negative_lr=0.6),
                        rationale="Supports meningitis.",
                    ),
                    HypothesisEvidence(
                        finding_key="neck_stiffness",
                        label="Neck stiffness",
                        lr=LikelihoodRatioRange(positive_lr=3.1, negative_lr=0.5),
                        rationale="Supports meningitis.",
                    ),
                ],
            )
        ],
        candidate_tests=[
            CandidateTest(
                slug="lumbar_puncture",
                name="Lumbar puncture",
                target_diagnoses=["bacterial_meningitis"],
                diagnosis_lrs={
                    "bacterial_meningitis": LikelihoodRatioRange(positive_lr=4.2, negative_lr=0.2),
                },
                direct_cost=280,
                downstream_cost=120,
                actionability=1.0,
            )
        ],
    )

    assert "bacterial_meningitis" in runtime.nodes
    assert set(runtime.syndrome_families_for("bacterial_meningitis")) == {"neurologic", "infectious"}
    assert "neck_stiffness" in runtime.related_findings("bacterial_meningitis")
    assert "lumbar_puncture" in runtime.clarifying_tests(["bacterial_meningitis"])
