"""T11: coverage curve and the decomposition of "other" (BigQuery, aggregate only).

Cohort: as scripts/build_ed_priors.py (adult MIMIC-IV-ED stays admitted to hospital, SDBench and DiReCT subjects
excluded), restricted to stays whose principal diagnosis is ICD-10 coded so categories are consistent (mixing ICD-9
and ICD-10 would split one disease into two). Principal diagnoses outside PRIORI-X's 12 slugs are grouped by ICD-10
3-character category (CCSR is not available in BigQuery), labelled by the most frequent full-code title.

Outputs (n >= 30 kept, the rest folded into "rare"):
- src/evidence/data/other_decomposition.json: category counts overall and per presenting complaint
- artifacts/figures/coverage_curve.png / .svg: cumulative share of admissions covered vs number of categories

    PRIORI_ENABLE_MIMIC=true python scripts/t11_coverage.py --sdbench <dataset.json> --direct <DiReCT folder>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_ed_priors import ICD_CASE, MAX_BYTES, PRIOR_SLUGS, benchmark_subjects  # noqa: E402
from evidence.complaints import classify_complaint  # noqa: E402

MIN_N = 30
RAW_OUT = ROOT / "artifacts" / "evals" / "credentialed" / "coverage" / "counts_by_complaint_category.json"
TABLE_OUT = ROOT / "src" / "evidence" / "data" / "other_decomposition.json"
FIG_DIR = ROOT / "artifacts" / "figures"

SQL = f"""
WITH stays AS (
  SELECT e.stay_id, e.hadm_id, LOWER(TRIM(t.chiefcomplaint)) AS cc,
         p.anchor_age + (EXTRACT(YEAR FROM e.intime) - p.anchor_year) AS age
  FROM `physionet-data.mimiciv_ed.edstays` e
  JOIN `physionet-data.mimiciv_ed.triage` t USING (stay_id)
  JOIN `physionet-data.mimiciv_3_1_hosp.patients` p ON p.subject_id = e.subject_id
  WHERE e.disposition = 'ADMITTED' AND e.hadm_id IS NOT NULL AND e.subject_id NOT IN UNNEST(@excluded_subjects)
),
dx AS (
  SELECT hadm_id, seq_num, icd_code, icd_version, {ICD_CASE} AS slug
  FROM `physionet-data.mimiciv_3_1_hosp.diagnoses_icd`
  WHERE seq_num <= 4 AND hadm_id IN (SELECT hadm_id FROM stays)
),
principal AS (
  SELECT hadm_id,
    MAX(IF(seq_num = 1, icd_version, NULL)) AS version,
    MAX(IF(seq_num = 1, icd_code, NULL)) AS code,
    CASE WHEN MAX(IF(seq_num = 1 AND slug = 'sepsis', 1, 0)) = 1
         THEN COALESCE(ARRAY_AGG(IF(seq_num BETWEEN 2 AND 4 AND slug IN
                ('pneumonia', 'pyelonephritis_urosepsis', 'bacterial_meningitis'), slug, NULL)
                IGNORE NULLS ORDER BY seq_num LIMIT 1)[SAFE_OFFSET(0)], 'other')
         ELSE COALESCE(MAX(IF(seq_num = 1 AND slug != 'sepsis', slug, NULL)), 'other')
    END AS slug
  FROM dx GROUP BY hadm_id
)
SELECT s.cc,
       IF(p.slug != 'other', p.slug, CONCAT('ICD10:', SUBSTR(p.code, 1, 3))) AS category,
       p.code AS code, COUNT(*) AS n
FROM stays s JOIN principal p USING (hadm_id)
WHERE s.age >= 18 AND p.version = 10
GROUP BY 1, 2, 3
"""
TITLES_SQL = """
SELECT icd_code, long_title FROM `physionet-data.mimiciv_3_1_hosp.d_icd_diagnoses`
WHERE icd_version = 10 AND icd_code IN UNNEST(@codes)
"""


def fetch(project: str, excluded: list[int]) -> tuple[list[dict], dict[str, str]]:
    from google.cloud import bigquery

    client = bigquery.Client(project=project)
    params = [bigquery.ArrayQueryParameter("excluded_subjects", "INT64", excluded)]
    dry = client.query(SQL, job_config=bigquery.QueryJobConfig(dry_run=True, query_parameters=params))
    print(f"dry-run: {dry.total_bytes_processed / 1e9:.3f} GB")
    if dry.total_bytes_processed > MAX_BYTES:
        raise RuntimeError("Query exceeds the 5 GB cost ceiling; refusing to run.")
    rows = [dict(r) for r in client.query(SQL, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()]
    by_code = Counter()
    for row in rows:
        by_code[row["code"]] += row["n"]
    top_codes = [code for code, _ in by_code.most_common(3000)]
    titles = {r["icd_code"]: r["long_title"] for r in client.query(
        TITLES_SQL, job_config=bigquery.QueryJobConfig(
            query_parameters=[bigquery.ArrayQueryParameter("codes", "STRING", top_codes)])).result()}
    return rows, titles


def build(rows: list[dict], titles: dict[str, str]) -> dict:
    overall: Counter = Counter()
    by_complaint: dict[str, Counter] = defaultdict(Counter)
    code_counts: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        overall[row["category"]] += row["n"]
        by_complaint[classify_complaint(row["cc"] or "")][row["category"]] += row["n"]
        code_counts[row["category"]][row["code"]] += row["n"]
    total = sum(overall.values())

    def label(category: str) -> str:
        if not category.startswith("ICD10:"):
            return f"PRIORI-X: {category}"
        code = code_counts[category].most_common(1)[0][0]
        return f"{category[6:]} ({titles.get(code, code)})"

    def keep(counter: Counter) -> dict:
        kept = {c: n for c, n in counter.most_common() if n >= MIN_N}
        rare = sum(counter.values()) - sum(kept.values())
        out = [{"category": c, "label": label(c), "n": n, "share": round(n / sum(counter.values()), 5),
                "in_catalog": not c.startswith("ICD10:")} for c, n in kept.items()]
        if rare:
            out.append({"category": "rare", "label": f"rare categories (each n < {MIN_N})", "n": rare,
                        "share": round(rare / sum(counter.values()), 5), "in_catalog": False})
        return {"n": sum(counter.values()), "categories": out}

    return {"total_admissions": total, "overall": keep(overall),
            "by_complaint": {c: keep(cnt) for c, cnt in sorted(by_complaint.items()) if sum(cnt.values()) >= MIN_N}}


def plot(table: dict) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, ink2, grid, series, catalog = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"
    cats = [c for c in table["overall"]["categories"] if c["category"] != "rare"]
    total = table["total_admissions"]
    cumulative, xs, running = [], [], 0
    for index, cat in enumerate(cats, start=1):
        running += cat["n"]
        xs.append(index)
        cumulative.append(running / total)
    catalog_share = sum(c["n"] for c in cats if c["in_catalog"]) / total
    fig, ax = plt.subplots(figsize=(10, 5.2), facecolor=surface)
    ax.set_facecolor(surface)
    ax.grid(True, color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.plot(xs, cumulative, color=series, linewidth=2, label="Ranked diagnostic categories", zorder=3)
    marks = [(x, y) for x, y, c in zip(xs, cumulative, cats) if c["in_catalog"]]
    ax.scatter([m[0] for m in marks], [m[1] for m in marks], s=64, color=catalog, edgecolor=surface, linewidth=2,
               marker="s", zorder=4, label=f"PRIORI-X catalog diagnoses ({len(marks)} with n >= {MIN_N})")
    for n_cat in (12, 50, 100):
        if n_cat <= len(cumulative):
            ax.annotate(f"top {n_cat}: {cumulative[n_cat - 1]:.0%}", (n_cat, cumulative[n_cat - 1]), xytext=(6, -14),
                        textcoords="offset points", color=ink2, fontsize=9)
    ax.axhline(catalog_share, color="#8a8984", linewidth=1.2, linestyle=(0, (4, 3)))
    ax.annotate(f"PRIORI-X's 12 diagnoses cover {catalog_share:.0%}", (1.2, catalog_share), xytext=(0, 5),
                textcoords="offset points", color=ink2, fontsize=9)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Number of diagnostic categories (ranked by frequency, log scale)", color=ink2)
    ax.set_ylabel("Share of admissions covered", color=ink2)
    ax.tick_params(colors=ink2)
    ax.set_title(f"Coverage of {total:,} adult ED admissions (MIMIC-IV-ED, ICD-10 era, benchmark patients excluded)",
                 loc="left", color=ink, fontsize=12)
    ax.legend(frameon=False, loc="lower right", labelcolor=ink)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = [FIG_DIR / "coverage_curve.png", FIG_DIR / "coverage_curve.svg"]
    for path in paths:
        fig.savefig(path, dpi=200, facecolor=surface)
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", default=os.getenv("BQ_PROJECT_ID", "causal-engine-mimic-470321"))
    parser.add_argument("--sdbench")
    parser.add_argument("--direct")
    parser.add_argument("--from-raw", action="store_true")
    args = parser.parse_args(argv)
    if os.getenv("PRIORI_ENABLE_MIMIC", "false").lower() != "true":
        raise SystemExit("Credentialed data: set PRIORI_ENABLE_MIMIC=true to opt in.")
    if args.from_raw:
        payload = json.loads(RAW_OUT.read_text(encoding="utf-8"))
        rows, titles = payload["rows"], payload["titles"]
    else:
        excluded = benchmark_subjects(args.sdbench, args.direct)
        if not excluded:
            raise SystemExit("Refusing to run without benchmark exclusions (pass --sdbench/--direct).")
        rows, titles = fetch(args.project, excluded)
        RAW_OUT.parent.mkdir(parents=True, exist_ok=True)
        RAW_OUT.write_text(json.dumps({"rows": rows, "titles": titles}), encoding="utf-8")
    table = build(rows, titles)
    table.update({"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "min_n": MIN_N,
                  "cohort": "adult MIMIC-IV-ED stays admitted to hospital, ICD-10-coded principal diagnosis, "
                            "SDBench + DiReCT subjects excluded", "catalog_slugs": list(PRIOR_SLUGS)})
    TABLE_OUT.write_text(json.dumps(table, indent=1), encoding="utf-8")
    figures = plot(table)
    cats = table["overall"]["categories"]
    catalog = sum(c["n"] for c in cats if c["in_catalog"])
    print(f"admissions (ICD-10 era): {table['total_admissions']:,}; categories kept (n>={MIN_N}): "
          f"{len([c for c in cats if c['category'] != 'rare'])}; catalog share {catalog / table['total_admissions']:.1%}")
    print("top 12 non-catalog categories:", [(c["label"][:48], c["n"]) for c in cats if not c["in_catalog"]][:12])
    print("wrote", TABLE_OUT.relative_to(ROOT), *[p.relative_to(ROOT) for p in figures])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
