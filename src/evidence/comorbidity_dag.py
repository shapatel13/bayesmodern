"""Structure of the comorbidity DAG (Step 2, 2026-11-28).

Diagnosis is not either/or. A COPD flare raises the work of breathing, which raises myocardial oxygen demand,
which causes demand ischemia, which worsens diastolic function and adds pulmonary congestion on top of the flare.
This file is that causal structure: binary disease nodes, binary latent *mechanism* nodes (physiology), and the
directed edges between them. Inference is in ``core/comorbidity.py``.

Who decides what:
- Edge DIRECTION is a clinical (domain-prior) judgment, written here with its rationale. Data alone cannot orient
  these edges (co-coding is symmetric), the same rule the causal workbench uses: the DAG is never automatic.
- Edge STRENGTH for disease -> disease edges is estimated from MIMIC-IV co-coding (``scripts/build_comorbidity_edges.py``,
  age-band stratified, benchmark patients excluded) and stored in ``data/comorbidity_edges.json``. The value below is
  the fallback used when the data file is absent or the edge had too few patients.
- Disease -> mechanism and mechanism -> finding strengths are estimated (clinical judgment), provenance
  ``estimate:comorbidity_dag_v1``; listed in docs/COMORBIDITY_MODEL.md for owner review.

Every conditional is a noisy-OR: P(child = 1 | parents) = 1 - (1 - leak) * prod_{active parents} (1 - w).
The graph must be acyclic; ``topological_order`` raises otherwise. Where clinical causation runs both ways
(AF <-> HF), one direction is kept and the choice is recorded.
"""

from __future__ import annotations

from dataclasses import dataclass

MODEL_VERSION = "comorbidity-dag-v1"

# ----------------------------------------------------------------------------------------- mechanisms
MECHANISMS: dict[str, str] = {
    "m_inflammation": "Systemic inflammation / infection response",
    "m_airflow": "Airflow obstruction (bronchospasm, small-airway disease)",
    "m_hypoperfusion": "Hypoperfusion / shock physiology",
    "m_wob": "Increased work of breathing (raised respiratory O2 consumption)",
    "m_congestion": "Raised LV filling pressure / pulmonary congestion",
    "m_injury": "Myocardial injury (troponin release)",
}


@dataclass(frozen=True)
class Edge:
    parent: str
    child: str
    weight: float        # noisy-OR activation; fallback for data-estimated edges
    kind: str            # "empirical" (MIMIC co-coding) or "estimated"
    rationale: str


E = Edge
# Disease -> disease: strengths re-estimated from MIMIC-IV (kind="empirical"); weights here are fallbacks.
DISEASE_EDGES: tuple[Edge, ...] = (
    E("pneumonia", "copd_exacerbation", 0.08, "empirical", "Respiratory infection is the commonest COPD-flare trigger."),
    E("pneumonia", "asthma_exacerbation", 0.03, "empirical", "Viral/bacterial infection triggers asthma flares."),
    E("pneumonia", "heart_failure", 0.06, "empirical", "Infection precipitates HF decompensation."),
    E("pneumonia", "atrial_fibrillation", 0.05, "empirical", "Sepsis and pneumonia trigger new or rapid AF."),
    E("pneumonia", "aki", 0.08, "empirical", "Sepsis-associated AKI."),
    E("pneumonia", "dka", 0.01, "empirical", "Infection is the leading DKA precipitant."),
    E("pyelonephritis_urosepsis", "aki", 0.10, "empirical", "Sepsis-associated AKI."),
    E("pyelonephritis_urosepsis", "dka", 0.01, "empirical", "Infection precipitates DKA."),
    E("pyelonephritis_urosepsis", "atrial_fibrillation", 0.03, "empirical", "Sepsis triggers AF."),
    E("copd_exacerbation", "atrial_fibrillation", 0.04, "empirical",
      "Hypoxemia, beta-agonists and atrial stretch in COPD flares trigger AF."),
    E("copd_exacerbation", "heart_failure", 0.08, "empirical",
      "COPD flare -> work of breathing -> demand ischemia -> diastolic dysfunction -> decompensation."),
    E("copd_exacerbation", "pneumothorax", 0.01, "empirical", "Secondary spontaneous pneumothorax in emphysema."),
    E("pe", "atrial_fibrillation", 0.04, "empirical", "Right-atrial strain triggers AF."),
    E("pe", "demand_ischemia", 0.05, "empirical", "RV ischemia from pressure overload (troponin rise in PE)."),
    E("atrial_fibrillation", "heart_failure", 0.10, "empirical",
      "Rapid AF precipitates decompensation. HF -> AF also occurs; kept one direction (acute presentation) for acyclicity."),
    E("atrial_fibrillation", "stroke", 0.03, "empirical", "Cardioembolism."),
    E("atrial_fibrillation", "demand_ischemia", 0.04, "empirical", "Short diastole limits coronary filling."),
    E("upper_gi_bleed", "demand_ischemia", 0.05, "empirical", "Anemia and hypotension cause supply-demand mismatch."),
    E("upper_gi_bleed", "aki", 0.06, "empirical", "Prerenal AKI from blood loss."),
    E("acs", "heart_failure", 0.10, "empirical", "Ischemic LV dysfunction."),
    E("acs", "atrial_fibrillation", 0.03, "empirical", "Atrial ischemia and stretch."),
    E("heart_failure", "aki", 0.10, "empirical", "Cardiorenal syndrome (venous congestion, low output)."),
    E("dka", "aki", 0.10, "empirical", "Osmotic diuresis and volume depletion."),
    E("urinary_obstruction", "aki", 0.25, "empirical", "Post-renal AKI."),
    E("iatrogenic_medication_toxicity", "aki", 0.10, "empirical", "Nephrotoxic injury."),
    E("cholecystitis", "pancreatitis", 0.03, "empirical", "Gallstone pancreatitis."),
    E("pancreatitis", "aki", 0.05, "empirical", "Third spacing and inflammation."),
    E("stroke", "seizure", 0.02, "empirical", "Post-stroke seizures."),
    E("aortic_dissection", "stroke", 0.03, "empirical", "Carotid involvement."),
    E("aortic_dissection", "aki", 0.05, "empirical", "Renal artery malperfusion."),
    E("peptic_ulcer_gastritis", "upper_gi_bleed", 0.05, "empirical", "Ulcers bleed."),
    E("bacterial_meningitis", "seizure", 0.05, "empirical", "Cortical irritation."),
)

# Disease -> mechanism (estimated physiology): how often the disease, alone, switches the mechanism on.
MECHANISM_EDGES: tuple[Edge, ...] = (
    E("pneumonia", "m_inflammation", 0.75, "estimated", "Infection."),
    E("pyelonephritis_urosepsis", "m_inflammation", 0.8, "estimated", "Infection."),
    E("bacterial_meningitis", "m_inflammation", 0.9, "estimated", "Infection."),
    E("cholecystitis", "m_inflammation", 0.6, "estimated", "Inflammation."),
    E("pancreatitis", "m_inflammation", 0.6, "estimated", "Inflammation."),
    E("pericarditis", "m_inflammation", 0.4, "estimated", "Inflammation."),
    E("copd_exacerbation", "m_airflow", 0.9, "estimated", "Bronchoconstriction and air trapping."),
    E("asthma_exacerbation", "m_airflow", 0.92, "estimated", "Bronchospasm."),
    E("heart_failure", "m_airflow", 0.12, "estimated", "'Cardiac asthma': interstitial edema causes wheeze."),
    E("upper_gi_bleed", "m_hypoperfusion", 0.3, "estimated", "Hemorrhagic shock."),
    E("aortic_dissection", "m_hypoperfusion", 0.3, "estimated", "Rupture, tamponade."),
    E("pe", "m_hypoperfusion", 0.15, "estimated", "Obstructive shock."),
    E("dka", "m_hypoperfusion", 0.2, "estimated", "Hypovolemia."),
    E("m_inflammation", "m_hypoperfusion", 0.15, "estimated", "Septic shock."),
    E("heart_failure", "m_hypoperfusion", 0.08, "estimated", "Cardiogenic shock."),
    E("copd_exacerbation", "m_wob", 0.8, "estimated", "Dynamic hyperinflation."),
    E("asthma_exacerbation", "m_wob", 0.8, "estimated", "Bronchospasm."),
    E("pneumonia", "m_wob", 0.45, "estimated", "Reduced compliance, fever."),
    E("heart_failure", "m_wob", 0.5, "estimated", "Stiff, wet lungs."),
    E("pe", "m_wob", 0.4, "estimated", "Dead space ventilation."),
    E("pneumothorax", "m_wob", 0.6, "estimated", "Lung collapse."),
    E("dka", "m_wob", 0.5, "estimated", "Kussmaul compensation for acidosis."),
    E("m_airflow", "m_wob", 0.7, "estimated", "Obstruction raises the work of breathing."),
    # The mechanism chain the clinician described: work of breathing and hypoperfusion -> demand ischemia.
    E("m_wob", "demand_ischemia", 0.06, "estimated",
      "Respiratory muscles can take a large share of cardiac output; raised O2 demand + hypoxemia -> type 2 injury."),
    E("m_hypoperfusion", "demand_ischemia", 0.15, "estimated", "Low coronary perfusion pressure."),
    E("m_hypoperfusion", "aki", 0.2, "estimated", "Renal hypoperfusion."),
    E("m_inflammation", "aki", 0.05, "estimated", "Septic AKI beyond hypotension."),
    E("m_inflammation", "atrial_fibrillation", 0.03, "estimated", "Inflammatory AF."),
    E("m_inflammation", "dka", 0.01, "estimated", "Counter-regulatory hormones."),
    E("heart_failure", "m_congestion", 0.85, "estimated", "Raised filling pressure."),
    E("demand_ischemia", "m_congestion", 0.35, "estimated", "Ischemia stiffens the LV (diastolic dysfunction)."),
    E("acs", "m_congestion", 0.3, "estimated", "Ischemic LV dysfunction."),
    E("atrial_fibrillation", "m_congestion", 0.25, "estimated", "Loss of atrial kick, short diastole."),
    E("aki", "m_congestion", 0.12, "estimated", "Volume retention."),
    E("acs", "m_injury", 0.95, "estimated", "Type 1 MI."),
    E("demand_ischemia", "m_injury", 0.95, "estimated", "Type 2 injury (by definition troponin rises)."),
    E("pe", "m_injury", 0.35, "estimated", "RV injury."),
    E("heart_failure", "m_injury", 0.35, "estimated", "Wall stress."),
    E("pericarditis", "m_injury", 0.3, "estimated", "Myopericarditis."),
    E("aortic_dissection", "m_injury", 0.15, "estimated", "Coronary ostial involvement."),
    E("aki", "m_injury", 0.1, "estimated", "Reduced troponin clearance."),
    E("m_inflammation", "m_injury", 0.08, "estimated", "Septic cardiomyopathy."),
)

MECHANISM_LEAK: dict[str, float] = {
    "m_inflammation": 0.05, "m_airflow": 0.03, "m_hypoperfusion": 0.02, "m_wob": 0.05, "m_congestion": 0.03,
    "m_injury": 0.03,
}

# Findings read out by a mechanism (not by each disease separately). This removes the naive-Bayes double count:
# crackles count once, as evidence of congestion, whatever is causing the congestion.
# finding: ({mechanism or disease: activation}, leak)
MECHANISM_FINDINGS: dict[str, tuple[dict[str, float], float]] = {
    "crackles": ({"m_congestion": 0.6, "pneumonia": 0.45}, 0.06),
    "lus_b_lines": ({"m_congestion": 0.85, "pneumonia": 0.3}, 0.08),
    "cxr_pulmonary_edema": ({"m_congestion": 0.7}, 0.03),
    "cxr_pulmonary_venous_congestion": ({"m_congestion": 0.6}, 0.05),
    "elevated_jvp": ({"m_congestion": 0.5, "pe": 0.2}, 0.05),
    "orthopnea": ({"m_congestion": 0.6, "m_airflow": 0.1}, 0.05),
    "leg_edema": ({"m_congestion": 0.5}, 0.1),
    "bnp_elevated": ({"m_congestion": 0.9, "pe": 0.3}, 0.15),
    "natriuretic_high": ({"m_congestion": 0.86, "pe": 0.3}, 0.15),
    "troponin_positive": ({"m_injury": 0.95}, 0.03),
    "wheeze": ({"m_airflow": 0.75}, 0.04),
    "prolonged_expiration": ({"m_airflow": 0.6}, 0.04),
    "hypercapnia": ({"m_airflow": 0.35, "m_wob": 0.1}, 0.02),
    "increased_work_of_breathing": ({"m_wob": 0.75}, 0.03),
    "dyspnea": ({"m_wob": 0.9, "m_congestion": 0.6, "pe": 0.6}, 0.1),
    "hypoxemia": ({"m_wob": 0.4, "m_congestion": 0.4, "pneumonia": 0.5, "pe": 0.55}, 0.05),
    "tachycardia": ({"m_wob": 0.3, "m_inflammation": 0.45, "m_hypoperfusion": 0.7, "atrial_fibrillation": 0.7,
                     "pe": 0.4}, 0.08),
    "fever": ({"m_inflammation": 0.6}, 0.03),
    "leukocytosis": ({"m_inflammation": 0.6}, 0.08),
    "hemodynamic_instability": ({"m_hypoperfusion": 0.85}, 0.02),
    "elevated_lactate": ({"m_hypoperfusion": 0.6, "m_inflammation": 0.2}, 0.04),
    "creatinine_elevated": ({"aki": 0.9}, 0.08),
}

# NT-proBNP strata are mutually exclusive categories; the binary model reads them as one "natriuretic high" finding.
FINDING_ALIASES: dict[str, tuple[str, bool]] = {
    "ntprobnp_above_age_threshold": ("natriuretic_high", True),
    "ntprobnp_below_300": ("natriuretic_high", False),
    "bnp_100_or_more": ("natriuretic_high", True),
    "bnp_below_100": ("natriuretic_high", False),
}

# Diseases that are usually *secondary* (complications) and are pulled into the joint model whenever a parent of
# theirs is active, even if the single-label differential pruned them.
SECONDARY_DISEASES: tuple[str, ...] = ("demand_ischemia", "aki", "atrial_fibrillation", "heart_failure",
                                       "copd_exacerbation")


def all_edges() -> tuple[Edge, ...]:
    return DISEASE_EDGES + MECHANISM_EDGES


def topological_order(nodes: set[str], edges=None) -> list[str]:
    """Kahn's algorithm over the induced subgraph; raises on a cycle."""
    edges = [e for e in (edges or all_edges()) if e.parent in nodes and e.child in nodes]
    indegree = {n: 0 for n in nodes}
    for e in edges:
        indegree[e.child] += 1
    ready = sorted(n for n, d in indegree.items() if d == 0)
    order = []
    while ready:
        node = ready.pop(0)
        order.append(node)
        for e in edges:
            if e.parent == node:
                indegree[e.child] -= 1
                if indegree[e.child] == 0:
                    ready.append(e.child)
                    ready.sort()
    if len(order) != len(nodes):
        raise ValueError(f"comorbidity DAG has a cycle among {sorted(set(nodes) - set(order))}")
    return order
