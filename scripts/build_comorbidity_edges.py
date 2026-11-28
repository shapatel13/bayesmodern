"""Estimate comorbidity-DAG edge strengths and multi-label base rates from MIMIC-IV co-coding (Step 2).

Population: the same as the empirical priors (adult MIMIC-IV-ED stays admitted to hospital, benchmark subjects
excluded). Labels: EVERY diagnosis position of the admission (``diagnoses_icd``, any seq_num) mapped to PRIORI-X slugs
with the same ICD rules as the priors, so a stay can carry several diagnoses (COPD flare + HF + AKI). Heart
failure counts when coded as acute, acute-on-chronic or unspecified (any position) or as the principal diagnosis: a
chronic stable HF code in a secondary position is not a decompensation. GERD and peptic ulcer/gastritis count only as
the principal diagnosis (as secondary codes they are background comorbidities). AF codes cannot separate chronic from
acute AF.

Outputs (aggregates only; every stored cell has n >= MIN_CELL_N):
- ``base_rates``: P(diagnosis coded anywhere | presenting complaint), smoothed toward the overall rate. These are the
  multi-label priors (the single-label priors in priors_mimic_ed_admitted.json use the principal diagnosis only).
- ``edges``: for each DAG edge parent -> child, the noisy-OR activation
      w = 1 - (1 - P(child | parent)) / (1 - P(child | no parent))
  computed within age bands and pooled (weighted by parent count), plus the Mantel-Haenszel risk ratio. Co-coding is
  association, not causation; the DAG's direction comes from clinical knowledge (evidence/comorbidity_dag.py).
- ``pairs``: age-adjusted risk ratios for every diagnosis pair with >= MIN_CELL_N co-coded stays (for the figure).

Usage (credentialed):
    PRIORI_ENABLE_MIMIC=true python scripts/build_comorbidity_edges.py --sdbench <dataset.json> --direct <DiReCT>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_ed_priors import ICD_CASE, MAX_BYTES, PRIOR_SLUGS, benchmark_subjects  # noqa: E402
from evidence.comorbidity_dag import DISEASE_EDGES  # noqa: E402
from evidence.complaints import classify_complaint  # noqa: E402

MIN_CELL_N = 30
SMOOTHING_K = 50.0
RAW_OUT = ROOT / "artifacts" / "evals" / "credentialed" / "priors" / "comorbidity_slugsets.json"
OUT = ROOT / "src" / "evidence" / "data" / "comorbidity_edges.json"

SQL = f"""
WITH stays AS (
  SELECT e.stay_id, e.hadm_id, LOWER(TRIM(t.chiefcomplaint)) AS cc,
         p.anchor_age + (EXTRACT(YEAR FROM e.intime) - p.anchor_year) AS age
  FROM `physionet-data.mimiciv_ed.edstays` e
  JOIN `physionet-data.mimiciv_ed.triage` t USING (stay_id)
  JOIN `physionet-data.mimiciv_3_1_hosp.patients` p ON p.subject_id = e.subject_id
  WHERE e.disposition = 'ADMITTED' AND e.hadm_id IS NOT NULL
    AND e.subject_id NOT IN UNNEST(@excluded_subjects)
),
dx AS (
  SELECT DISTINCT hadm_id, slug FROM (
    SELECT hadm_id, seq_num, icd_code, icd_version, {ICD_CASE} AS slug
    FROM `physionet-data.mimiciv_3_1_hosp.diagnoses_icd`
    WHERE hadm_id IN (SELECT hadm_id FROM stays)
  )
  -- Acute heart failure only: acute / acute-on-chronic / unspecified codes anywhere, or any HF code as principal.
  -- Chronic comorbidity codes (GERD, peptic ulcer/gastritis) count only as the principal diagnosis.
  WHERE NOT (slug = 'heart_failure' AND seq_num > 1
             AND NOT REGEXP_CONTAINS(icd_code, r'^(I50(21|23|31|33|41|43|811|813|1|9)|428(21|23|31|33|41|43|1|9|0))$'))
    AND NOT (slug IN ('gerd', 'peptic_ulcer_gastritis') AND seq_num > 1)
),
sets AS (
  SELECT hadm_id, ARRAY_TO_STRING(ARRAY_AGG(slug ORDER BY slug), ',') AS slugset
  FROM dx WHERE slug NOT IN ('other', 'sepsis') GROUP BY hadm_id
)
SELECT s.cc,
       CASE WHEN s.age < 40 THEN '18-39' WHEN s.age < 65 THEN '40-64' WHEN s.age < 80 THEN '65-79' ELSE '80+' END AS age_band,
       COALESCE(x.slugset, '') AS slugset, COUNT(*) AS n
FROM stays s LEFT JOIN sets x USING (hadm_id)
WHERE s.age >= 18
GROUP BY 1, 2, 3
"""


def fetch(project: str, excluded: list[int]) -> list[dict]:
    from google.cloud import bigquery

    client = bigquery.Client(project=project)
    params = [bigquery.ArrayQueryParameter("excluded_subjects", "INT64", excluded)]
    dry = client.query(SQL, job_config=bigquery.QueryJobConfig(dry_run=True, query_parameters=params))
    print(f"dry-run: {dry.total_bytes_processed / 1e9:.3f} GB")
    if dry.total_bytes_processed > MAX_BYTES:
        raise RuntimeError("Query exceeds the 5 GB cost ceiling; refusing to run.")
    return [dict(row) for row in client.query(SQL, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()]


def build(rows: list[dict]) -> dict:
    slugs = list(PRIOR_SLUGS)
    # stays: list of (complaint, band, frozenset(slugs), n)
    stays = [(classify_complaint(r["cc"] or ""), r["age_band"], frozenset(s for s in r["slugset"].split(",") if s),
              float(r["n"])) for r in rows]
    total = sum(n for *_, n in stays)
    overall_count = defaultdict(float)
    by_complaint_n = defaultdict(float)
    by_complaint_count = defaultdict(lambda: defaultdict(float))
    for complaint, _, labels, n in stays:
        by_complaint_n[complaint] += n
        for s in labels:
            overall_count[s] += n
            by_complaint_count[complaint][s] += n
    overall = {s: overall_count[s] / total for s in slugs}
    base_rates = {"*": {"n": int(total), "p": {s: round(overall[s], 5) for s in slugs}}}
    for complaint, n in by_complaint_n.items():
        if n < MIN_CELL_N:
            continue
        p = {s: (by_complaint_count[complaint][s] + SMOOTHING_K * overall[s]) / (n + SMOOTHING_K) for s in slugs}
        base_rates[complaint] = {"n": int(n), "p": {s: round(v, 5) for s, v in p.items()}}

    bands = sorted({band for _, band, _, _ in stays})

    def pair_stats(a: str, b: str) -> dict | None:
        """Age-band-stratified P(b | a), P(b | not a); pooled noisy-OR w and Mantel-Haenszel RR."""
        num_mh = den_mh = 0.0
        w_sum = w_weight = 0.0
        n_a_total = n_ab_total = 0.0
        for band in bands:
            n_a = n_ab = n_na = n_nab = 0.0
            for _, bnd, labels, n in stays:
                if bnd != band:
                    continue
                if a in labels:
                    n_a += n
                    n_ab += n if b in labels else 0.0
                else:
                    n_na += n
                    n_nab += n if b in labels else 0.0
            n_a_total += n_a
            n_ab_total += n_ab
            if n_a < MIN_CELL_N or n_na < MIN_CELL_N:
                continue
            n_band = n_a + n_na
            num_mh += n_ab * n_na / n_band
            den_mh += n_nab * n_a / n_band
            p1, p0 = n_ab / n_a, n_nab / n_na
            w_sum += n_a * max(0.0, 1.0 - (1.0 - p1) / (1.0 - p0))
            w_weight += n_a
        if n_ab_total < MIN_CELL_N or w_weight == 0 or den_mh == 0:
            return None
        return {"n_parent": int(n_a_total), "n_both": int(n_ab_total), "w": round(w_sum / w_weight, 4),
                "rr_mh": round(num_mh / den_mh, 3)}

    edges = {}
    for edge in DISEASE_EDGES:
        stats = pair_stats(edge.parent, edge.child)
        edges[f"{edge.parent}->{edge.child}"] = stats or {"n_both": f"<{MIN_CELL_N}", "w": None}
    pairs = {}
    for a, b in combinations(slugs, 2):
        stats = pair_stats(a, b)
        if stats is not None:
            pairs[f"{a}|{b}"] = {"n_both": stats["n_both"], "rr_mh": stats["rr_mh"]}
    multi = sum(n for *_, labels, n in stays if len(labels) >= 2)
    return {"base_rates": base_rates, "edges": edges, "pairs": pairs,
            "coverage": {"admitted_ed_stays": int(total), "share_with_2plus_catalog_dx": round(multi / total, 4),
                         "share_with_any_catalog_dx": round(sum(n for *_, l, n in stays if l) / total, 4)}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", default=os.getenv("BQ_PROJECT_ID", "causal-engine-mimic-470321"))
    parser.add_argument("--sdbench")
    parser.add_argument("--direct")
    parser.add_argument("--from-raw", action="store_true")
    args = parser.parse_args(argv)
    if os.getenv("PRIORI_ENABLE_MIMIC", "false").lower() != "true":
        raise SystemExit("Credentialed data: set PRIORI_ENABLE_MIMIC=true to opt in.")
    excluded = benchmark_subjects(args.sdbench, args.direct)
    if args.from_raw:
        rows = json.loads(RAW_OUT.read_text(encoding="utf-8"))["rows"]
    else:
        if not excluded:
            raise SystemExit("Refusing to build without benchmark exclusions (pass --sdbench/--direct).")
        rows = fetch(args.project, excluded)
        RAW_OUT.parent.mkdir(parents=True, exist_ok=True)
        RAW_OUT.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    built = build(rows)
    payload = {
        "description": "Comorbidity DAG edge strengths (noisy-OR w, age-band stratified) and multi-label base rates "
                       "(P(dx coded anywhere | complaint)) from MIMIC-IV co-coding.",
        "source": "MIMIC-IV-ED 2.2 + MIMIC-IV 3.1 hosp diagnoses_icd (all positions), BigQuery physionet-data",
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "excluded_benchmark_subjects": len(excluded),
        "min_cell_n": MIN_CELL_N,
        **built,
    }
    OUT.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps(built["coverage"]), "| edges with data:",
          sum(1 for e in built["edges"].values() if e.get("w") is not None), "/", len(built["edges"]),
          "| pairs:", len(built["pairs"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
