"""Lexicon ratchet: propose phrases, keep them only if the engine gets better on notes the proposer never saw.

    PYTHONPATH=src python -m learning.ratchet [--proposer offline|lightning] [--direct-root <DiReCT samples dir>]
                                              [--stage-only] [--out <dir>]

Pipeline (each arrow is a gate; a failure leaves the active lexicon unchanged):

    synthetic TRAIN notes --proposer--> candidate phrases
        -> precision screen on TRAIN: a phrase must add a labelled finding somewhere and never a wrong one
        -> synthetic HOLDOUT gate: recall up, no new false findings, no negation lost
        -> real-data gate (local only, aggregates only): DiReCT dev split in two halves by note id
              half A: one backward-elimination pass over finding groups
              half B: confirm. Pass = log loss down, top-1 not down (overall and on the original 12-diagnosis
                      scope), confident errors on out-of-catalog cases not up
        -> registry: active (pass), candidate (pass with --stage-only, or no real-data gate), rejected (fail)

Proposers:
- ``offline`` (default, free, deterministic): learns the labelled phrase spans the current lexicon misses.
- ``lightning``: Microsoft Agent Lightning APO edits the lexicon text from scored rollouts on the synthetic TRAIN
  notes (``learning/lightning_lexicon.py``). Needs WSL/Linux, the ``lightning`` extra and offline-eval OpenAI
  credentials; it is billable. Only synthetic notes are ever sent to the model.

Credentialed notes never leave this process: the real-data gate reads them locally and prints only rates over the
whole half (n >= 30), as the project's data rules require.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from learning import lexicon
from learning.lexicon import LexiconEntry

NOTES_PATH = Path(__file__).resolve().parent / "data" / "synthetic_notes.json"
ORIGINAL_SCOPE = {"acs", "pe", "heart_failure", "pneumonia", "upper_gi_bleed", "bacterial_meningitis", "hsv_encephalitis",
                  "non_hsv_temporal_encephalitis", "pyelonephritis_urosepsis", "urinary_obstruction",
                  "metabolic_encephalopathy", "iatrogenic_medication_toxicity"}
MIN_CELL = 30
LOG_FLOOR = 1e-3


# ------------------------------------------------------------------------------------------ synthetic


def load_notes(split: str | None = None, path: Path = NOTES_PATH) -> list[dict]:
    notes = json.loads(path.read_text(encoding="utf-8"))["notes"]
    return [n for n in notes if split is None or n["split"] == split]


def extract_states(text: str, entries: Iterable[LexiconEntry]) -> dict[str, bool]:
    """Finding key -> present/absent, as the deterministic extractor reads ``text`` with these learned entries."""
    from llm.extraction import _keyword_extract_context

    with lexicon.using(entries):
        context = _keyword_extract_context("ratchet", text)
    return {f.key: bool(f.present) for f in context.findings}


@dataclass
class SyntheticScore:
    present_total: int = 0
    present_found: int = 0
    absent_total: int = 0
    absent_respected: int = 0
    false_gains: int = 0                       # findings set present that the note's labels do not support
    gains: int = 0                             # labelled findings newly found relative to the base lexicon
    false_examples: list[str] = field(default_factory=list)

    @property
    def recall(self) -> float:
        return self.present_found / self.present_total if self.present_total else 0.0

    @property
    def absent_accuracy(self) -> float:
        return self.absent_respected / self.absent_total if self.absent_total else 1.0

    def as_dict(self) -> dict:
        return {"present_total": self.present_total, "recall": round(self.recall, 4),
                "absent_accuracy": round(self.absent_accuracy, 4), "gains": self.gains,
                "false_gains": self.false_gains, "false_examples": self.false_examples[:10]}


def score_synthetic(notes: Sequence[dict], entries: Sequence[LexiconEntry],
                    base: Sequence[LexiconEntry] = ()) -> SyntheticScore:
    score = SyntheticScore()
    for note in notes:
        now = extract_states(note["text"], entries)
        before = extract_states(note["text"], base)
        labelled = {key for key, _ in note["present"]}
        negated = {key for key, _ in note["absent"]}
        score.present_total += len(labelled)
        score.present_found += sum(now.get(key) is True for key in labelled)
        score.absent_total += len(negated)
        score.absent_respected += sum(now.get(key) is not True for key in negated)
        for key, present in now.items():
            if present and before.get(key) is not True:
                if key in labelled:
                    score.gains += 1
                else:
                    score.false_gains += 1
                    score.false_examples.append(f"{note['id']}:{key}")
    return score


def propose_offline(train: Sequence[dict], base: Sequence[LexiconEntry]) -> list[LexiconEntry]:
    """Labelled phrase spans whose finding the current lexicon misses on that note."""
    proposals = []
    for note in train:
        states = extract_states(note["text"], base)
        for key, phrase in note["present"]:
            if states.get(key) is not True and phrase.lower() in note["text"].lower():
                proposals.append(LexiconEntry(phrase, key))
    return proposals


def precision_screen(candidates: Sequence[LexiconEntry], train: Sequence[dict],
                     base: Sequence[LexiconEntry]) -> tuple[list[LexiconEntry], dict[str, int]]:
    """Keep a phrase only if, added alone, it finds a labelled finding on TRAIN and never sets an unlabelled one."""
    kept, dropped = [], defaultdict(int)
    for entry in candidates:
        result = score_synthetic(train, [*base, entry], base)
        if result.false_gains:
            dropped["false_finding_on_train"] += 1
        elif result.absent_accuracy < score_synthetic(train, base, base).absent_accuracy:
            dropped["breaks_negation_on_train"] += 1
        elif result.gains == 0:
            dropped["no_gain_on_train"] += 1
        else:
            kept.append(entry)
    return kept, dict(dropped)


# ------------------------------------------------------------------------------------------ real data


def _half(task_id: str) -> str:
    return "A" if int(hashlib.sha256(task_id.encode()).hexdigest(), 16) % 2 == 0 else "B"


def _case_metrics(report, task) -> dict:
    ranked = [(e.slug, float(e.posterior)) for e in report.differential.ranked]
    gold = task.gold_diagnosis
    gold_p = next((p for slug, p in ranked if slug == gold), 0.0)
    top = ranked[0] if ranked else (None, 0.0)
    return {"gold": gold, "top1": top[0] == gold if gold else None,
            "logloss": -math.log(max(gold_p, LOG_FLOOR)) if gold else None,
            "silent_confident": (not gold) and top[1] >= 0.5 and not report.decision_quality.needs_clinician_review}


def summarize_half(rows: Sequence[dict]) -> dict:
    scope = [r for r in rows if r["gold"]]
    orig = [r for r in scope if r["gold"] in ORIGINAL_SCOPE]
    oos = [r for r in rows if not r["gold"]]
    mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    return {"n_in_scope": len(scope), "n_original_scope": len(orig), "n_out_of_scope": len(oos),
            "top1": mean([r["top1"] for r in scope]), "top1_original": mean([r["top1"] for r in orig]),
            "logloss": mean([r["logloss"] for r in scope]),
            "oos_silent_confident": mean([r["silent_confident"] for r in oos])}


def passes(base: dict, cand: dict) -> bool:
    eps = 1e-9
    return (cand["logloss"] < base["logloss"] - eps and cand["top1"] >= base["top1"] - eps
            and (cand["top1_original"] or 0) >= (base["top1_original"] or 0) - eps
            and (cand["oos_silent_confident"] or 0) <= (base["oos_silent_confident"] or 0) + eps)


class RealDataGate:
    """Runs the offline engine on DiReCT dev locally; re-runs only notes a changed phrase can touch."""

    def __init__(self, root: str, base: Sequence[LexiconEntry]):
        from eval.diagnostic_eval import _load, build_offline_orchestrator

        self.tasks = [t for t in _load("direct", root, "dev") if t.metadata.get("label_status", "in_scope") != "ambiguous"]
        self.orchestrator = build_offline_orchestrator(empirical_priors=True)
        self.lowered = {t.task_id: t.prompt.lower() for t in self.tasks}
        self.base = tuple(base)
        started = time.perf_counter()
        self.base_rows = {t.task_id: self._run(t, self.base) for t in self.tasks}
        self.seconds_per_case = (time.perf_counter() - started) / max(len(self.tasks), 1)

    def _run(self, task, entries: Sequence[LexiconEntry]) -> dict:
        with lexicon.using(entries):
            return _case_metrics(self.orchestrator.analyze_text_case(task.task_id, task.prompt), task)

    def rows(self, entries: Sequence[LexiconEntry], half: str) -> list[dict]:
        added = [e for e in entries if e not in self.base]
        out = []
        for task in self.tasks:
            if _half(task.task_id) != half:
                continue
            touched = any(lexicon.signal_state(self.lowered[task.task_id], e.phrase) is not None for e in added)
            out.append(self._run(task, entries) if touched else self.base_rows[task.task_id])
        return out

    def evaluate(self, entries: Sequence[LexiconEntry], half: str) -> dict:
        return summarize_half(self.rows(entries, half))

    def base_summary(self, half: str) -> dict:
        return summarize_half([self.base_rows[t.task_id] for t in self.tasks if _half(t.task_id) == half])


def _better(a: dict, b: dict) -> bool:
    """a strictly better than b: more top-1, or equal top-1 and lower log loss."""
    if a["top1"] != b["top1"]:
        return a["top1"] > b["top1"]
    return a["logloss"] < b["logloss"] - 1e-6


def backward_eliminate(gate: RealDataGate, base: Sequence[LexiconEntry], added: Sequence[LexiconEntry],
                       half: str = "A") -> tuple[list[LexiconEntry], list[str]]:
    """One pass: drop a finding group's new phrases when the engine does better on half A without them."""
    groups: dict[str, list[LexiconEntry]] = defaultdict(list)
    for entry in added:
        groups[entry.key].append(entry)
    keep = list(added)
    current = gate.evaluate([*base, *keep], half)
    dropped = []
    for key in sorted(groups):
        trial = [e for e in keep if e.key != key]
        result = gate.evaluate([*base, *trial], half)
        if _better(result, current):     # strictly better without it; no-effect groups stay for half B to judge
            keep, current = trial, result
            dropped.append(key)
    return keep, dropped


def _suppress(summary: dict) -> dict:
    """Blank any rate whose denominator is below the disclosure threshold."""
    out = dict(summary)
    for rate, n in (("top1", "n_in_scope"), ("logloss", "n_in_scope"), ("top1_original", "n_original_scope"),
                    ("oos_silent_confident", "n_out_of_scope")):
        if summary.get(n, 0) < MIN_CELL:
            out[rate] = None
            out[n] = f"<{MIN_CELL}"
        elif isinstance(out[rate], float):
            out[rate] = round(out[rate], 4)
    return out


# --------------------------------------------------------------------------------------------- driver


def run(*, proposer: str = "offline", direct_root: str | None = None, stage_only: bool = False,
        registry_path: Path = lexicon.REGISTRY_PATH, out_dir: Path | None = None,
        lightning_proposals: Sequence[LexiconEntry] | None = None) -> dict:
    registry = lexicon.load_registry(registry_path)
    based_on = registry["active_version"]
    base = lexicon.version_entries(registry, based_on)
    train, holdout = load_notes("train"), load_notes("holdout")
    report: dict = {"proposer": proposer, "based_on": based_on, "synthetic": {}, "real": None, "notes": []}

    if proposer == "offline":
        raw = propose_offline(train, base)
    elif proposer == "lightning":
        if lightning_proposals is None:
            from learning.lightning_lexicon import propose_with_lightning

            lightning_proposals, info = propose_with_lightning(train, base)
            report["lightning"] = info
        raw = list(lightning_proposals)
    else:
        raise ValueError(f"unknown proposer {proposer}")

    valid, rejected = lexicon.validate(raw, base)
    screened, dropped = precision_screen(valid, train, base)
    report["synthetic"]["proposed"] = len(raw)
    report["synthetic"]["rejected_by_rules"] = rejected
    report["synthetic"]["dropped_by_precision_screen"] = dropped
    report["synthetic"]["kept_after_screen"] = len(screened)
    candidate = [*base, *screened]

    hold_base, hold_cand = score_synthetic(holdout, base, base), score_synthetic(holdout, candidate, base)
    report["synthetic"]["holdout_base"] = hold_base.as_dict()
    report["synthetic"]["holdout_candidate"] = hold_cand.as_dict()
    synthetic_ok = bool(screened) and hold_cand.recall >= hold_base.recall and hold_cand.false_gains == 0 \
        and hold_cand.absent_accuracy >= hold_base.absent_accuracy
    report["synthetic"]["passed"] = synthetic_ok

    status, kept = "rejected", screened
    if synthetic_ok and direct_root:
        gate = RealDataGate(direct_root, base)
        kept, dropped_groups = backward_eliminate(gate, base, screened, "A")
        final = [*base, *kept]
        a_base, a_cand = gate.base_summary("A"), gate.evaluate(final, "A")
        b_base, b_cand = gate.base_summary("B"), gate.evaluate(final, "B")
        all_base = summarize_half([*gate.rows(base, "A"), *gate.rows(base, "B")])
        all_cand = summarize_half([*gate.rows(final, "A"), *gate.rows(final, "B")])
        real_ok = bool(kept) and passes(b_base, b_cand)
        report["real"] = {"dataset": "DiReCT dev (local, aggregates only)", "seconds_per_case": round(gate.seconds_per_case, 2),
                          "groups_dropped_on_A": dropped_groups, "kept_phrases": len(kept),
                          "A_base": _suppress(a_base), "A_candidate": _suppress(a_cand),
                          "B_base": _suppress(b_base), "B_candidate": _suppress(b_cand),
                          "all_dev_base": _suppress(all_base), "all_dev_candidate": _suppress(all_cand),
                          "passed": real_ok}
        status = ("candidate" if stage_only else "active") if real_ok else "rejected"
    elif synthetic_ok:
        status = "candidate"
        report["notes"].append("No real-data gate was run, so the candidate is staged, not activated.")

    if not kept:
        status = "rejected"
    gate_record = {"synthetic_holdout": {"base": hold_base.as_dict(), "candidate": hold_cand.as_dict()},
                   "real": report["real"]}
    version = lexicon.add_version(
        registry, entries=[*base, *kept] if status != "rejected" else [*base, *screened], source=proposer,
        status=status, based_on=based_on, gate=gate_record,
        notes=[f"{len(kept)} new phrases" + ("" if status != "rejected" else " (not adopted)")] + report["notes"])
    lexicon.save_registry(registry, registry_path)
    report.update(version=version, status=status, added=[e.as_dict() for e in kept])
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ratchet_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--proposer", choices=["offline", "lightning"], default="offline")
    parser.add_argument("--direct-root", default=None, help="DiReCT samples folder; needs PRIORI_ENABLE_MIMIC=true")
    parser.add_argument("--stage-only", action="store_true", help="never activate; record a candidate")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    if args.proposer == "lightning":   # keep APO's INFO log (scores, beam) visible; it only ever sees synthetic notes
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    else:
        logging.disable(logging.WARNING)
    if args.direct_root and os.environ.get("PRIORI_ENABLE_MIMIC", "").lower() != "true":
        parser.error("the real-data gate reads credentialed notes; set PRIORI_ENABLE_MIMIC=true")
    report = run(proposer=args.proposer, direct_root=args.direct_root, stage_only=args.stage_only,
                 out_dir=Path(args.out) if args.out else None)
    print(json.dumps({k: v for k, v in report.items() if k != "added"}, indent=2))
    print(f"added {len(report['added'])} phrases -> {report['version']} ({report['status']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
