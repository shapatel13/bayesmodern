"""Build empirical diagnosis priors P(dx | presenting complaint, age band, sex) from MIMIC-IV-ED.

Population: adult ED stays in MIMIC-IV-ED that were ADMITTED (the population SDBench is drawn from), labelled
with the principal hospital diagnosis (MIMIC-IV hosp ``diagnoses_icd``, seq_num 1) mapped to PRIORI-X disease
slugs. When the principal code is sepsis, the first infection source among seq_num 2-4 is used instead
(e.g. A41.9 + J18.9 -> pneumonia), matching how clinicians and SDBench name the principal diagnosis. Every
diagnosis outside PRIORI-X's catalog is "other", which becomes the engine's unlisted-diagnosis mass.

Leakage control: every subject that appears in a benchmark (SDBench, DiReCT) is excluded from estimation.

Privacy: the BigQuery result (counts per raw complaint string) is written only to the gitignored
``artifacts/evals/credentialed/`` folder. The committed output holds smoothed probabilities for cells with at
least MIN_CELL_N stays; no raw counts below that and no complaint strings are written to the repo.

Usage (credentialed; needs gcloud ADC with PhysioNet BigQuery access):
    PRIORI_ENABLE_MIMIC=true python scripts/build_ed_priors.py \
        --sdbench <dataset.json> --direct <DiReCT folder> [--project causal-engine-mimic-470321]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evidence.catalog_expansion import ICD_RULES_AFTER, ICD_RULES_BEFORE  # noqa: E402
from evidence.complaints import COMPLAINT_CATEGORIES, classify_complaint  # noqa: E402


def _icd_lines(rules) -> str:
    newline = chr(10)
    return "".join(
        f"  WHEN icd_version = 10 AND REGEXP_CONTAINS(icd_code, r'{icd10}') THEN '{slug}'{newline}"
        f"  WHEN icd_version = 9  AND REGEXP_CONTAINS(icd_code, r'{icd9}') THEN '{slug}'{newline}"
        for slug, icd10, icd9 in rules
    )

PRIOR_SLUGS = (
    "acs", "pe", "heart_failure", "pneumonia", "upper_gi_bleed", "bacterial_meningitis", "hsv_encephalitis",
    "non_hsv_temporal_encephalitis", "pyelonephritis_urosepsis", "urinary_obstruction",
    "metabolic_encephalopathy", "iatrogenic_medication_toxicity",
) + tuple(slug for slug, *_ in (*ICD_RULES_BEFORE, *ICD_RULES_AFTER))
AGE_BANDS = ((18, 39, "18-39"), (40, 64, "40-64"), (65, 79, "65-79"), (80, 200, "80+"))
MIN_CELL_N = 30          # cells smaller than this are not stored; lookups back off to a coarser level
SMOOTHING_K = 20.0       # Dirichlet pseudo-count pulling each cell toward its parent level
MAX_BYTES = 5 * 10**9    # cost gate, same ceiling as minicausal
RAW_OUT = ROOT / "artifacts" / "evals" / "credentialed" / "priors" / "ed_admitted_counts_by_complaint.json"
PRIORS_OUT = ROOT / "src" / "evidence" / "data" / "priors_mimic_ed_admitted.json"

# ICD -> slug, applied per diagnosis row. 'sepsis' is an intermediate label resolved to its source infection.
ICD_CASE = r"""
CASE
  WHEN icd_version = 10 AND REGEXP_CONTAINS(icd_code, r'^(A40|A41|R652[01])') THEN 'sepsis'
  WHEN icd_version = 9  AND REGEXP_CONTAINS(icd_code, r'^(038|99591|99592|78552)') THEN 'sepsis'
{BEFORE}  WHEN icd_version = 10 AND REGEXP_CONTAINS(icd_code, r'^(I21|I22|I24|I200)') THEN 'acs'
  WHEN icd_version = 9  AND REGEXP_CONTAINS(icd_code, r'^(410|4111)') THEN 'acs'
  WHEN icd_version = 10 AND REGEXP_CONTAINS(icd_code, r'^I26') THEN 'pe'
  WHEN icd_version = 9  AND REGEXP_CONTAINS(icd_code, r'^4151') THEN 'pe'
  WHEN icd_version = 10 AND REGEXP_CONTAINS(icd_code, r'^(I50|I110|I130|I132|I0981)') THEN 'heart_failure'
  WHEN icd_version = 9  AND REGEXP_CONTAINS(icd_code, r'^(428|40201|40211|40291|40401|40403|40411|40413|40491|40493)') THEN 'heart_failure'
  WHEN icd_version = 10 AND REGEXP_CONTAINS(icd_code, r'^(J1[2-8]|J690)') THEN 'pneumonia'
  WHEN icd_version = 9  AND REGEXP_CONTAINS(icd_code, r'^(48[0-6]|5070)') THEN 'pneumonia'
  WHEN icd_version = 10 AND REGEXP_CONTAINS(icd_code, r'^(K2[5-8][0246]|K29[0-9]1|I8501|I8511|K226|K920|K921|K3182)') THEN 'upper_gi_bleed'
  WHEN icd_version = 9  AND REGEXP_CONTAINS(icd_code, r'^(53[1-4][0246]|535[0-6]1|4560|45620|5307|5780|5781)') THEN 'upper_gi_bleed'
  WHEN icd_version = 10 AND REGEXP_CONTAINS(icd_code, r'^(G00|A390)') THEN 'bacterial_meningitis'
  WHEN icd_version = 9  AND REGEXP_CONTAINS(icd_code, r'^(320|0360)') THEN 'bacterial_meningitis'
  WHEN icd_version = 10 AND REGEXP_CONTAINS(icd_code, r'^B004') THEN 'hsv_encephalitis'
  WHEN icd_version = 9  AND REGEXP_CONTAINS(icd_code, r'^0543') THEN 'hsv_encephalitis'
  WHEN icd_version = 10 AND REGEXP_CONTAINS(icd_code, r'^(G04|G05)') THEN 'non_hsv_temporal_encephalitis'
  WHEN icd_version = 9  AND REGEXP_CONTAINS(icd_code, r'^323') THEN 'non_hsv_temporal_encephalitis'
  WHEN icd_version = 10 AND REGEXP_CONTAINS(icd_code, r'^(N10|N12|N390|N300|N136|N151)') THEN 'pyelonephritis_urosepsis'
  WHEN icd_version = 9  AND REGEXP_CONTAINS(icd_code, r'^(5901|5908|5990|5950)') THEN 'pyelonephritis_urosepsis'
  WHEN icd_version = 10 AND REGEXP_CONTAINS(icd_code, r'^(N13|R33)') THEN 'urinary_obstruction'
  WHEN icd_version = 9  AND REGEXP_CONTAINS(icd_code, r'^(591|5996|7882)') THEN 'urinary_obstruction'
  WHEN icd_version = 10 AND REGEXP_CONTAINS(icd_code, r'^(G934[019]|G92|K7291|K7682)') THEN 'metabolic_encephalopathy'
  WHEN icd_version = 9  AND REGEXP_CONTAINS(icd_code, r'^(3483|34982|5722)') THEN 'metabolic_encephalopathy'
  WHEN icd_version = 10 AND REGEXP_CONTAINS(icd_code, r'^T(3[6-9]|4[0-9]|50)..5') THEN 'iatrogenic_medication_toxicity'
  WHEN icd_version = 9  AND REGEXP_CONTAINS(icd_code, r'^9952') THEN 'iatrogenic_medication_toxicity'
{AFTER}  ELSE 'other'
END
""".replace("{BEFORE}", _icd_lines(ICD_RULES_BEFORE)).replace("{AFTER}", _icd_lines(ICD_RULES_AFTER))

SQL = f"""
WITH stays AS (
  SELECT e.stay_id, e.hadm_id, e.gender AS sex,
         LOWER(TRIM(t.chiefcomplaint)) AS cc,
         p.anchor_age + (EXTRACT(YEAR FROM e.intime) - p.anchor_year) AS age
  FROM `physionet-data.mimiciv_ed.edstays` e
  JOIN `physionet-data.mimiciv_ed.triage` t USING (stay_id)
  JOIN `physionet-data.mimiciv_3_1_hosp.patients` p ON p.subject_id = e.subject_id
  WHERE e.disposition = 'ADMITTED' AND e.hadm_id IS NOT NULL
    AND e.subject_id NOT IN UNNEST(@excluded_subjects)
),
dx AS (
  SELECT hadm_id, seq_num, {ICD_CASE} AS slug
  FROM `physionet-data.mimiciv_3_1_hosp.diagnoses_icd`
  WHERE seq_num <= 4 AND hadm_id IN (SELECT hadm_id FROM stays)
),
principal AS (
  SELECT hadm_id,
    CASE WHEN MAX(IF(seq_num = 1 AND slug = 'sepsis', 1, 0)) = 1
         THEN COALESCE(ARRAY_AGG(IF(seq_num BETWEEN 2 AND 4 AND slug IN
                ('pneumonia', 'pyelonephritis_urosepsis', 'bacterial_meningitis'), slug, NULL)
                IGNORE NULLS ORDER BY seq_num LIMIT 1)[SAFE_OFFSET(0)], 'other')
         ELSE COALESCE(MAX(IF(seq_num = 1 AND slug != 'sepsis', slug, NULL)), 'other')
    END AS slug
  FROM dx GROUP BY hadm_id
)
SELECT s.cc,
       CASE WHEN s.age < 40 THEN '18-39' WHEN s.age < 65 THEN '40-64' WHEN s.age < 80 THEN '65-79' ELSE '80+' END AS age_band,
       s.sex, COALESCE(p.slug, 'other') AS slug, COUNT(*) AS n
FROM stays s LEFT JOIN principal p USING (hadm_id)
WHERE s.age >= 18
GROUP BY 1, 2, 3, 4
"""


def benchmark_subjects(sdbench_path: str | None, direct_root: str | None) -> list[int]:
    subjects: set[int] = set()
    if sdbench_path:
        for record in json.loads(Path(sdbench_path).read_text(encoding="utf-8")):
            subjects.add(int(str(record["mimic_note_id"]).split("-")[0]))
    if direct_root:
        for note in Path(direct_root).rglob("*.json"):
            match = re.match(r"(\d{8})-DS-\d+$", note.stem)
            if match:
                subjects.add(int(match.group(1)))
    return sorted(subjects)


def fetch_counts(project: str, excluded: list[int]) -> list[dict]:
    from google.cloud import bigquery

    client = bigquery.Client(project=project)
    params = [bigquery.ArrayQueryParameter("excluded_subjects", "INT64", excluded)]
    dry = client.query(SQL, job_config=bigquery.QueryJobConfig(dry_run=True, query_parameters=params))
    print(f"dry-run: {dry.total_bytes_processed / 1e9:.3f} GB")
    if dry.total_bytes_processed > MAX_BYTES:
        raise RuntimeError("Query exceeds the 5 GB cost ceiling; refusing to run.")
    rows = client.query(SQL, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
    return [dict(row) for row in rows]


def _smoothed(counts: dict[str, float], parent: dict[str, float], k: float = SMOOTHING_K) -> dict[str, float]:
    total = sum(counts.values())
    classes = (*PRIOR_SLUGS, "other")
    return {slug: (counts.get(slug, 0.0) + k * parent[slug]) / (total + k) for slug in classes}


def build_prior_table(rows: list[dict]) -> dict:
    by_cell: dict[tuple[str, str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    unmatched = 0
    total = 0
    for row in rows:
        complaint = classify_complaint(row["cc"] or "")
        n = float(row["n"])
        total += n
        unmatched += n if complaint == "other_complaint" else 0
        by_cell[(complaint, row["age_band"], row["sex"] or "U")][row["slug"]] += n

    def aggregate(key_fn) -> dict[tuple, dict[str, float]]:
        out: dict[tuple, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for cell, counts in by_cell.items():
            for slug, n in counts.items():
                out[key_fn(cell)][slug] += n
        return out

    overall_counts = aggregate(lambda cell: ())[()]
    overall_total = sum(overall_counts.values())
    classes = (*PRIOR_SLUGS, "other")
    overall = {slug: (overall_counts.get(slug, 0.0) + 0.5) / (overall_total + 0.5 * len(classes)) for slug in classes}

    levels = {
        "complaint": aggregate(lambda cell: (cell[0],)),
        "complaint_sex": aggregate(lambda cell: (cell[0], cell[2])),
        "complaint_age_sex": aggregate(lambda cell: cell),
    }
    table: dict[str, dict[str, dict]] = {"overall": {"*": {"n": int(overall_total), "p": overall}}}
    complaint_p: dict[tuple, dict[str, float]] = {}
    for key, counts in levels["complaint"].items():
        n = sum(counts.values())
        if n >= MIN_CELL_N:
            complaint_p[key] = _smoothed(counts, overall)
    table["complaint"] = {key[0]: {"n": int(sum(levels["complaint"][key].values())), "p": p} for key, p in complaint_p.items()}
    for level, parent_of in (("complaint_sex", lambda k: (k[0],)), ("complaint_age_sex", lambda k: (k[0],))):
        stored = {}
        for key, counts in levels[level].items():
            n = sum(counts.values())
            parent = complaint_p.get(parent_of(key))
            if n >= MIN_CELL_N and parent is not None:
                stored["|".join(key)] = {"n": int(n), "p": _smoothed(counts, parent)}
        table[level] = stored

    for level in table.values():
        for cell in level.values():
            cell["p"] = {slug: round(value, 5) for slug, value in cell["p"].items()}
    coverage = {
        "admitted_ed_stays": int(total),
        "complaint_unmatched_fraction": round(unmatched / total, 4) if total else None,
    }
    return {"table": table, "coverage": coverage}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", default=os.getenv("BQ_PROJECT_ID", "causal-engine-mimic-470321"))
    parser.add_argument("--sdbench", help="SDBench dataset.json (its subjects are excluded)")
    parser.add_argument("--direct", help="DiReCT root (its subjects are excluded)")
    parser.add_argument("--from-raw", action="store_true", help="rebuild from the cached raw counts, no BigQuery")
    args = parser.parse_args(argv)
    if os.getenv("PRIORI_ENABLE_MIMIC", "false").lower() != "true":
        raise SystemExit("Credentialed data: set PRIORI_ENABLE_MIMIC=true to opt in.")

    excluded = benchmark_subjects(args.sdbench, args.direct)
    if args.from_raw:
        rows = json.loads(RAW_OUT.read_text(encoding="utf-8"))["rows"]
    else:
        if not excluded:
            raise SystemExit("Refusing to build priors without benchmark exclusions (pass --sdbench/--direct).")
        print(f"excluding {len(excluded)} benchmark subjects")
        rows = fetch_counts(args.project, excluded)
        RAW_OUT.parent.mkdir(parents=True, exist_ok=True)
        RAW_OUT.write_text(json.dumps({"rows": rows}), encoding="utf-8")

    built = build_prior_table(rows)
    payload = {
        "description": "P(principal dx | presenting complaint, age band, sex) among adult MIMIC-IV-ED stays admitted "
                       "to hospital. 'other' = any diagnosis outside the PRIORI-X catalog.",
        "source": "MIMIC-IV-ED 2.2 + MIMIC-IV 3.1 hosp (PhysioNet, credentialed), via BigQuery physionet-data",
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "population": "adult ED stays with disposition ADMITTED; principal diagnosis = diagnoses_icd seq_num 1 "
                      "(sepsis resolved to the first infection source in seq_num 2-4)",
        "excluded_benchmark_subjects": len(excluded),
        "min_cell_n": MIN_CELL_N,
        "smoothing_k": SMOOTHING_K,
        "backoff_order": ["complaint_age_sex", "complaint_sex", "complaint", "overall"],
        "classes": [*PRIOR_SLUGS, "other"],
        "complaint_categories": list(COMPLAINT_CATEGORIES),
        "age_bands": [band for *_, band in AGE_BANDS],
        **built,
    }
    PRIORS_OUT.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps(payload["coverage"]), "| cells:", {k: len(v) for k, v in payload["table"].items()})
    print(f"wrote {PRIORS_OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
