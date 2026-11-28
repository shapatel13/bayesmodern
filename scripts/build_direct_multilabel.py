"""Multi-label ground truth for DiReCT DEV notes (Step 5): every catalog diagnosis coded for the admission.

DiReCT gives one diagnosis per note. The note is a MIMIC-IV discharge summary, so its admission's full ICD code
list (``diagnoses_icd``, all positions) tells us which OTHER catalog conditions were present, e.g. a COPD note whose
admission was also coded for acute HF and AKI. That is the reference standard for scoring the joint model.

Only the dev split is queried (the held-out test split is never touched). The per-note label file is written to the
gitignored credentialed folder and is read only by local scripts that print aggregates.

    PRIORI_ENABLE_MIMIC=true python scripts/build_direct_multilabel.py --direct <DiReCT Finished folder>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_ed_priors import ICD_CASE, MAX_BYTES  # noqa: E402
from datasets.adapters.direct import split_for  # noqa: E402

OUT = ROOT / "artifacts" / "evals" / "credentialed" / "multilabel" / "direct_dev_labels.json"

SQL = f"""
WITH notes AS (
  SELECT note_id, hadm_id FROM `physionet-data.mimiciv_note.discharge` WHERE note_id IN UNNEST(@note_ids)
),
dx AS (
  SELECT d.hadm_id, d.seq_num, d.icd_code, {ICD_CASE} AS slug
  FROM `physionet-data.mimiciv_3_1_hosp.diagnoses_icd` d
  WHERE d.hadm_id IN (SELECT hadm_id FROM notes)
)
SELECT n.note_id, ARRAY_AGG(DISTINCT x.slug IGNORE NULLS) AS slugs
FROM notes n LEFT JOIN dx x ON x.hadm_id = n.hadm_id
  AND x.slug NOT IN ('other', 'sepsis')
  AND NOT (x.slug = 'heart_failure' AND x.seq_num > 1
           AND NOT REGEXP_CONTAINS(x.icd_code, r'^(I50(21|23|31|33|41|43|811|813|1|9)|428(21|23|31|33|41|43|1|9|0))$'))
  AND NOT (x.slug IN ('gerd', 'peptic_ulcer_gastritis') AND x.seq_num > 1)
GROUP BY n.note_id
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--direct", required=True)
    parser.add_argument("--project", default=os.getenv("BQ_PROJECT_ID", "causal-engine-mimic-470321"))
    args = parser.parse_args(argv)
    if os.getenv("PRIORI_ENABLE_MIMIC", "false").lower() != "true":
        raise SystemExit("Credentialed data: set PRIORI_ENABLE_MIMIC=true to opt in.")
    note_ids = sorted({p.stem for p in Path(args.direct).rglob("*.json") if split_for(p.stem) == "dev"})
    from google.cloud import bigquery

    client = bigquery.Client(project=args.project)
    params = [bigquery.ArrayQueryParameter("note_ids", "STRING", note_ids)]
    dry = client.query(SQL, job_config=bigquery.QueryJobConfig(dry_run=True, query_parameters=params))
    print(f"dev notes: {len(note_ids)}; dry-run: {dry.total_bytes_processed / 1e9:.3f} GB")
    if dry.total_bytes_processed > MAX_BYTES:
        raise RuntimeError("Query exceeds the 5 GB cost ceiling; refusing to run.")
    rows = list(client.query(SQL, job_config=bigquery.QueryJobConfig(query_parameters=params)).result())
    labels = {f"direct-{row['note_id']}": sorted(row["slugs"] or []) for row in rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(labels), encoding="utf-8")
    with_two = sum(len(v) >= 2 for v in labels.values())
    print(f"linked {len(labels)} of {len(note_ids)} dev notes; {with_two} carry >= 2 catalog diagnoses")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
