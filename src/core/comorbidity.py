"""Joint (multi-label) diagnosis over the comorbidity DAG (Step 3, 2026-11-28).

The single-label engine answers "which ONE diagnosis?" (a multinomial over the catalog plus "other"). Patients
often have more than one: 41% of admitted ED stays in MIMIC-IV carry two or more catalog diagnoses. This module
answers "WHICH SET of conditions is present?" without changing the single-label engine; it runs alongside it.

Model: a Bayesian network of binary nodes, in three layers.
  diseases   (catalog slugs present in this case, plus complications they can cause)
  mechanisms (latent physiology: congestion, myocardial injury, airflow obstruction, work of breathing,
              inflammation, hypoperfusion), which may also cause diseases (work of breathing -> demand ischemia)
  findings   (observed present or absent)
Every conditional is a noisy-OR with a leak. Inference is exact, by enumerating all 2^N joint states of the
disease and mechanism nodes (N <= MAX_NODES, vectorized in numpy), so the posterior is exact for the model.

What this buys over the multinomial:
- Co-existing conditions: P(COPD flare) and P(HF) are reported separately and can both be high; the joint states
  ("COPD flare + HF + demand ischemia") are ranked too.
- Explaining away: crackles, B-lines and BNP read out ONE mechanism (congestion). A finding counts once, and once the
  congestion is explained (by HF, or by demand ischemia after a COPD flare), it stops pushing other causes. This is
  the principled version of the family damping and explaining-away heuristics in the single-label engine.
- Mechanistic chains: COPD flare -> work of breathing -> demand ischemia -> congestion -> pulmonary edema findings.

Parameters. Disease -> disease strengths come from MIMIC-IV co-coding (data/comorbidity_edges.json); disease ->
finding activations are derived from the existing LR catalog (sensitivity / specificity back-solved from LR+ and
LR-), so the same evidence drives both engines; mechanism strengths are estimated (evidence/comorbidity_dag.py).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from evidence.comorbidity_dag import (
    DISEASE_EDGES,
    FINDING_ALIASES,
    MECHANISM_EDGES,
    MECHANISM_FINDINGS,
    MECHANISM_LEAK,
    MECHANISMS,
    MODEL_VERSION,
    SECONDARY_DISEASES,
    Edge,
    topological_order,
)

DATA = Path(__file__).resolve().parents[1] / "evidence" / "data" / "comorbidity_edges.json"
MAX_DISEASES = 11
MAX_NODES = 18
LEAK_BOUNDS = (0.01, 0.6)
ACTIVATION_CAP = 0.98
DEFAULT_BASE_RATE = 0.02
# Calibration in the large: on DiReCT dev the uncalibrated joint model predicted a mean prevalence of 6.4% against an
# observed (ICD-coded) 4.2%, i.e. 1.5x too high. Base rates are scaled by 0.65. One parameter, fitted on the dev split
# that is also used to report the multi-label metrics, so those metrics are mildly optimistic (disclosed).
BASE_RATE_SCALE = 0.65


@dataclass(frozen=True)
class FindingObservation:
    key: str
    present: bool


@dataclass
class JointResult:
    nodes: list[str]
    diseases: list[str]
    mechanisms: list[str]
    marginals: dict[str, float]                  # posterior P(node present)
    prior_marginals: dict[str, float]            # same model, no evidence
    configurations: list[tuple[tuple[str, ...], float]]   # disease sets, most probable first
    explained_by: dict[str, list[tuple[str, float]]]      # finding -> [(parent, share of the explanation)]
    active_edges: list[tuple[str, str, float]]   # (parent, child, P(both present)) for edges with P >= 0.05
    findings_used: list[str]
    findings_ignored: list[str]
    complaint: str | None
    version: str = MODEL_VERSION
    notes: list[str] = field(default_factory=list)

    def co_existing(self, threshold: float = 0.2) -> list[tuple[str, float]]:
        return sorted(((d, self.marginals[d]) for d in self.diseases if self.marginals[d] >= threshold),
                      key=lambda kv: -kv[1])


# ------------------------------------------------------------------------------------------ parameters
@lru_cache(maxsize=1)
def _data() -> dict:
    if DATA.exists():
        return json.loads(DATA.read_text(encoding="utf-8"))
    return {"base_rates": {}, "edges": {}}


def base_rate(slug: str, complaint: str | None) -> float:
    rates = _data().get("base_rates", {})
    cell = rates.get(complaint or "", rates.get("*", {}))
    raw = float(cell.get("p", {}).get(slug, rates.get("*", {}).get("p", {}).get(slug, DEFAULT_BASE_RATE)))
    return raw * BASE_RATE_SCALE


def edge_weight(edge: Edge) -> tuple[float, str]:
    """(weight, provenance). Empirical edges use the MIMIC estimate when one exists, else the fallback."""
    if edge.kind == "empirical":
        stats = _data().get("edges", {}).get(f"{edge.parent}->{edge.child}", {})
        if stats.get("w") is not None:
            return min(float(stats["w"]), ACTIVATION_CAP), "empirical:mimic_iv_cocoding"
        return edge.weight, "estimate:comorbidity_dag_v1 (too few co-coded stays)"
    return edge.weight, "estimate:comorbidity_dag_v1"


def _sens_spec(lr_pos: float, lr_neg: float) -> tuple[float, float] | None:
    """Back-solve (sensitivity, specificity) from an LR pair; None when the pair carries no positive association."""
    if lr_pos <= 1.0:
        return None
    if lr_neg >= 0.999:  # present-only finding: assume a 5% false-positive rate
        spec = 0.95
        return min(lr_pos * (1 - spec), 0.99), spec
    sens = lr_pos * (1 - lr_neg) / (lr_pos - lr_neg)
    spec = (lr_pos - 1) / (lr_pos - lr_neg)
    return min(max(sens, 0.01), 0.99), min(max(spec, 0.01), 0.995)


@lru_cache(maxsize=1)
def _catalog_activations() -> dict[str, dict[str, tuple[float, float]]]:
    """finding -> {disease: (sensitivity, specificity)} from the LR catalog (positive associations only)."""
    from evidence.lr_catalog import LR_CATALOG

    out: dict[str, dict[str, tuple[float, float]]] = {}
    for disease, rows in LR_CATALOG.items():
        for row in rows:
            ss = _sens_spec(row.lr.positive_lr, row.lr.negative_lr)
            if ss is not None:
                out.setdefault(row.finding_key, {})[disease] = ss
    return out


def finding_model(key: str, nodes: set[str]) -> tuple[dict[str, float], float] | None:
    """({parent: activation}, leak) for one finding, restricted to nodes in the model."""
    if key in MECHANISM_FINDINGS:
        parents, leak = MECHANISM_FINDINGS[key]
        active = {p: w for p, w in parents.items() if p in nodes}
        return (active, leak) if active else None
    by_disease = {d: ss for d, ss in _catalog_activations().get(key, {}).items() if d in nodes}
    if not by_disease:
        return None
    leak = float(np.median([1 - spec for _, spec in by_disease.values()]))
    leak = min(max(leak, LEAK_BOUNDS[0]), LEAK_BOUNDS[1])
    activations = {d: min(max(1 - (1 - sens) / (1 - leak), 0.0), ACTIVATION_CAP) for d, (sens, _) in by_disease.items()}
    activations = {d: w for d, w in activations.items() if w > 0.0}
    return (activations, leak) if activations else None


# ------------------------------------------------------------------------------------------ node selection
def select_nodes(candidates: Mapping[str, float], max_diseases: int = MAX_DISEASES) -> tuple[list[str], list[str]]:
    """Diseases: the strongest single-label candidates, plus complications their DAG edges point to."""
    ranked = [d for d, _ in sorted(candidates.items(), key=lambda kv: -kv[1])]
    diseases = ranked[: max(1, max_diseases - 3)]
    reachable = set(diseases)
    for edge in DISEASE_EDGES + MECHANISM_EDGES:  # one-hop complications (through mechanisms as well)
        if edge.parent in reachable or edge.parent in MECHANISMS:
            if edge.child in SECONDARY_DISEASES and edge.child not in diseases:
                diseases.append(edge.child)
    diseases = diseases[:max_diseases]
    mechanisms = [m for m in MECHANISMS
                  if any(e.child == m and e.parent in diseases for e in MECHANISM_EDGES)]
    while len(diseases) + len(mechanisms) > MAX_NODES:
        diseases.pop()
    return diseases, mechanisms


def _observations(findings: Iterable) -> list[FindingObservation]:
    seen: dict[str, bool] = {}
    for f in findings:
        present = getattr(f, "present", None)
        if present is None:
            continue
        key, flip = FINDING_ALIASES.get(f.key, (f.key, True))
        value = bool(present) if flip else not bool(present)
        seen[key] = seen.get(key, False) or value  # any positive mention wins, as in the extractor
    return [FindingObservation(k, v) for k, v in seen.items()]


# ------------------------------------------------------------------------------------------ inference
def infer(findings: Iterable, candidates: Mapping[str, float], complaint: str | None = None,
          extra_likelihood: np.ndarray | None = None, _cache: dict | None = None) -> JointResult:
    """Exact posterior over disease/mechanism states given findings. ``candidates``: single-label posteriors."""
    diseases, mechanisms = select_nodes(candidates)
    nodes = diseases + mechanisms
    node_set = set(nodes)
    index = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    states = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(bool)

    edges = [e for e in DISEASE_EDGES + MECHANISM_EDGES if e.parent in node_set and e.child in node_set]
    order = topological_order(node_set, edges)
    parents_of: dict[str, list[tuple[str, float]]] = {node: [] for node in nodes}
    for e in edges:
        parents_of[e.child].append((e.parent, edge_weight(e)[0]))

    # Leaks: roots get the multi-label base rate; children get a leak that keeps their marginal near the base rate.
    approx_marginal: dict[str, float] = {}
    leak: dict[str, float] = {}
    for node in order:
        target = MECHANISM_LEAK.get(node) if node in MECHANISMS else base_rate(node, complaint)
        if node in MECHANISMS:
            leak[node] = target
        else:
            through_parents = math.prod(1 - w * approx_marginal[p] for p, w in parents_of[node])
            leak[node] = min(max(1 - (1 - target) / max(through_parents, 1e-9), 1e-4), max(target, 1e-4))
        approx_marginal[node] = 1 - (1 - leak[node]) * math.prod(1 - w * approx_marginal[p] for p, w in parents_of[node])

    log_prior = np.zeros(len(states))
    for node in order:
        off = np.full(len(states), 1 - leak[node])
        for parent, w in parents_of[node]:
            off = off * np.where(states[:, index[parent]], 1 - w, 1.0)
        on = states[:, index[node]]
        log_prior += np.where(on, np.log(np.clip(1 - off, 1e-12, 1)), np.log(np.clip(off, 1e-12, 1)))

    log_lik = np.zeros(len(states))
    used, ignored = [], []
    finding_params: dict[str, tuple[dict[str, float], float, bool]] = {}
    for obs in _observations(findings):
        model = finding_model(obs.key, node_set)
        if model is None:
            ignored.append(obs.key)
            continue
        activations, f_leak = model
        off = np.full(len(states), 1 - f_leak)
        for parent, w in activations.items():
            off = off * np.where(states[:, index[parent]], 1 - w, 1.0)
        log_lik += np.log(np.clip(1 - off, 1e-12, 1)) if obs.present else np.log(np.clip(off, 1e-12, 1))
        used.append(obs.key)
        finding_params[obs.key] = (activations, f_leak, obs.present)
    if extra_likelihood is not None:
        log_lik += np.log(np.clip(extra_likelihood, 1e-12, None))

    prior = np.exp(log_prior - log_prior.max())
    prior /= prior.sum()
    post = np.exp(log_prior + log_lik - (log_prior + log_lik).max())
    post /= post.sum()
    if _cache is not None:
        _cache.update(states=states, post=post, index=index, nodes=nodes, diseases=diseases)

    marginals = {node: float(post @ states[:, index[node]]) for node in nodes}
    prior_marginals = {node: float(prior @ states[:, index[node]]) for node in nodes}

    disease_idx = [index[d] for d in diseases]
    codes = states[:, disease_idx] @ (1 << np.arange(len(disease_idx)))
    mass = np.bincount(codes, weights=post, minlength=2 ** len(disease_idx))
    top_codes = np.argsort(-mass)[:6]
    configurations = [(tuple(d for j, d in enumerate(diseases) if code >> j & 1), float(mass[code])) for code in top_codes]

    explained: dict[str, list[tuple[str, float]]] = {}
    for key, (activations, f_leak, present) in finding_params.items():
        if not present:
            continue
        # Responsibility: in each state, the chance each active parent (or the leak) is what produced the finding.
        hazards = {p: np.where(states[:, index[p]], -np.log(1 - w), 0.0) for p, w in activations.items()}
        leak_h = -math.log(1 - f_leak)
        total = leak_h + sum(hazards.values())
        shares = {p: float(post @ (h / total)) for p, h in hazards.items()}
        shares["(other causes)"] = float(post @ (leak_h / total))
        explained[key] = sorted(shares.items(), key=lambda kv: -kv[1])

    active_edges = []
    for e in edges:
        both = float(post @ (states[:, index[e.parent]] & states[:, index[e.child]]))
        if both >= 0.05:
            active_edges.append((e.parent, e.child, both))
    return JointResult(nodes=nodes, diseases=diseases, mechanisms=mechanisms, marginals=marginals,
                       prior_marginals=prior_marginals, configurations=configurations, explained_by=explained,
                       active_edges=sorted(active_edges, key=lambda t: -t[2]), findings_used=used,
                       findings_ignored=ignored, complaint=complaint)


def from_report(report) -> JointResult:
    """Run the joint model on an orchestrator ResearchReport (uses its findings and single-label candidates)."""
    from evidence.complaints import parse_presentation

    candidates = {e.slug: float(e.posterior) for e in report.differential.ranked}
    complaint = parse_presentation(report.context.symptoms_free_text or "").complaint
    return infer(report.context.findings, candidates, complaint)
