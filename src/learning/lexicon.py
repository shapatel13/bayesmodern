"""Learned extraction lexicon: the only part of PRIORI-X that changes itself.

The engine reads a note with a deterministic keyword lexicon (``llm/extraction.py``). On DiReCT dev, cases the engine
gets wrong carry about half the supporting evidence of the cases it gets right (1.35 vs 2.69 extracted findings that
favour the gold diagnosis), so the reader, not the Bayesian arithmetic, is the bottleneck. This module adds a
versioned layer of phrases on top of the hand-written lexicon. New phrases come from a proposer (offline span learner
or Microsoft Agent Lightning APO, see ``learning/ratchet.py``) and enter the runtime only after a promotion gate.

Rules that keep learning safe:
- Learned phrases map to an existing finding key; they never change a likelihood ratio, prior or test.
- A phrase may not name a diagnosis (label-leak guard) and must be matched on word boundaries.
- Negation uses the same cues and 80-character window as the hand-written lexicon.
- The runtime stays LLM-free: the registry file is plain JSON; an LLM can only *propose* phrases offline.

Registry: ``src/evidence/data/learned_lexicon.json``. Disable at runtime with ``PRIORI_LEARNED_LEXICON=off``.
"""

from __future__ import annotations

import contextvars
import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator

REGISTRY_PATH = Path(__file__).resolve().parents[1] / "evidence" / "data" / "learned_lexicon.json"
ENV_SWITCH = "PRIORI_LEARNED_LEXICON"
HEADER = (
    "# PRIORI-X learned extraction lexicon. One mapping per line: <phrase as written in notes> => <finding_key>.\n"
    "# Phrases are matched case-insensitively on word boundaries, with the engine's negation handling.\n"
    "# Add phrases clinicians actually write (abbreviations, synonyms, exam shorthand). Never write a diagnosis name.\n"
)
LINE = re.compile(r"^\s*[-*]?\s*[\"']?(?P<phrase>[^=>\"'#]+?)[\"']?\s*(?:=>|->|:)\s*`?(?P<key>[a-z0-9_]+)`?\s*$")

# Threshold-specific or test-result keys a free-text phrase must not set (numeric parsers own them).
BLOCKED_KEY_PATTERNS = re.compile(
    r"(_below_|_above_|_or_more|_grey_zone|^ntprobnp|^bnp_1|^d_dimer|hsv_pcr|^repeat_hsv|^no_csf|^eeg_|_timed$)"
)
# Diagnosis names and abbreviations a phrase may not contain or be part of (on top of the dataset leak terms).
DIAGNOSIS_TERMS = (
    "chf", "hfref", "hfpef", "heart failure", "nstemi", "stemi", "myocardial infarction", "acs", "acute coronary",
    "pulmonary embolism", "pe", "uti", "pyelonephritis", "pyelo", "urosepsis", "sepsis", "ugib", "gi bleed", "pud",
    "dka", "ketoacidosis", "hhs", "aki", "acute kidney injury", "cva", "tia", "stroke", "pancreatitis", "cholecystitis",
    "pericarditis", "pneumothorax", "pneumonia", "cap", "hcap", "meningitis", "encephalitis", "dissection", "seizure",
    "seizures", "epilepsy", "copd", "asthma", "gerd", "reflux", "gastritis", "ulcer", "afib with rvr", "rvr",
    "toxicity", "overdose", "encephalopathy", "obstruction", "ptx",
)


@dataclass(frozen=True)
class LexiconEntry:
    phrase: str
    key: str

    def as_dict(self) -> dict[str, str]:
        return {"phrase": self.phrase, "key": self.key}


# ------------------------------------------------------------------------------------------ vocabulary


@lru_cache(maxsize=1)
def finding_labels() -> dict[str, str]:
    """Finding keys a learned phrase may set, with display labels (catalog keys plus hand-written lexicon keys)."""
    from evidence.lr_catalog import LR_CATALOG
    from llm.extraction import KEYWORD_FINDINGS

    labels: dict[str, str] = {}
    for evidence in (ev for rows in LR_CATALOG.values() for ev in rows):
        labels.setdefault(evidence.finding_key, evidence.label)
    for key, label in KEYWORD_FINDINGS.values():
        labels.setdefault(key, label)
    return {key: label for key, label in labels.items() if not BLOCKED_KEY_PATTERNS.search(key)}


@lru_cache(maxsize=1)
def _leak_terms() -> tuple[str, ...]:
    from datasets.adapters.direct import LABEL_LEAK_TERMS
    from evidence.disease_profiles import DISEASE_PROFILES

    terms = set(DIAGNOSIS_TERMS)
    for values in LABEL_LEAK_TERMS.values():
        terms.update(v.lower() for v in values)
    for profile in DISEASE_PROFILES.values():
        terms.add(profile.name.lower())
    return tuple(sorted(terms))


def _whole_words(needle: str, haystack: str) -> bool:
    return re.search(r"(?<![a-z0-9])" + re.escape(needle) + r"(?![a-z0-9])", haystack) is not None


def normalize_phrase(phrase: str) -> str:
    return re.sub(r"\s+", " ", phrase.strip().lower().strip(".,;:"))


def rejection_reason(entry: LexiconEntry, base_needles: Iterable[str] | None = None) -> str | None:
    """Why an entry may not enter the lexicon, or None if it may."""
    phrase = entry.phrase
    if entry.key not in finding_labels():
        return "unknown_or_blocked_key"
    if not 2 <= len(phrase) <= 60 or not re.search(r"[a-z]", phrase):
        return "bad_length"
    if any(_whole_words(term, phrase) or _whole_words(phrase, term) for term in _leak_terms()):
        return "names_a_diagnosis"
    if base_needles is not None and phrase in set(base_needles):
        return "already_in_base_lexicon"
    return None


def validate(entries: Iterable[LexiconEntry], base: Iterable[LexiconEntry] = ()) -> tuple[list[LexiconEntry], dict[str, int]]:
    """Normalize, drop invalid or duplicate entries; returns (kept, rejection counts)."""
    from llm.extraction import KEYWORD_FINDINGS

    seen = {(e.phrase, e.key) for e in base}
    kept, rejected = [], {}
    for raw in entries:
        entry = LexiconEntry(normalize_phrase(raw.phrase), raw.key.strip())
        reason = rejection_reason(entry, KEYWORD_FINDINGS)
        if reason is None and (entry.phrase, entry.key) in seen:
            reason = "duplicate"
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        seen.add((entry.phrase, entry.key))
        kept.append(entry)
    return kept, rejected


# ------------------------------------------------------------------------------------------- text form


def render_text(entries: Iterable[LexiconEntry]) -> str:
    return HEADER + "".join(f"{e.phrase} => {e.key}\n" for e in entries)


def parse_text(text: str) -> list[LexiconEntry]:
    """Parse the lexicon text an optimizer edited. Tolerates bullets, quotes, ``->`` and ``:`` separators."""
    entries = []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = LINE.match(line)
        if match:
            entries.append(LexiconEntry(normalize_phrase(match["phrase"]), match["key"]))
    return entries


# -------------------------------------------------------------------------------------------- registry


def load_registry(path: Path = REGISTRY_PATH) -> dict:
    if not path.exists():
        return {"schema": 1, "active_version": "lex-v0", "versions": [
            {"version": "lex-v0", "status": "active", "source": "seed", "entries": [], "created_at": None,
             "gate": None, "notes": ["Empty seed: the hand-written lexicon only."]}]}
    return json.loads(path.read_text(encoding="utf-8"))


def save_registry(registry: dict, path: Path = REGISTRY_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(registry, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    if path == REGISTRY_PATH:
        getattr(_active_from_disk, "cache_clear", lambda: None)()


def version_entries(registry: dict, version: str) -> list[LexiconEntry]:
    row = next(v for v in registry["versions"] if v["version"] == version)
    return [LexiconEntry(e["phrase"], e["key"]) for e in row["entries"]]


def add_version(registry: dict, *, entries: list[LexiconEntry], source: str, status: str, based_on: str,
                gate: dict | None, notes: list[str]) -> str:
    number = 1 + max(int(v["version"].split("-v")[-1]) for v in registry["versions"])
    version = f"lex-v{number}"
    if status == "active":
        for row in registry["versions"]:
            if row["status"] == "active":
                row["status"] = "archived"
        registry["active_version"] = version
    registry["versions"].append({
        "version": version, "status": status, "source": source, "based_on": based_on,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "entries": [e.as_dict() for e in entries], "gate": gate, "notes": notes,
    })
    return version


@lru_cache(maxsize=1)
def _active_from_disk() -> tuple[LexiconEntry, ...]:
    registry = load_registry()
    return tuple(version_entries(registry, registry["active_version"]))


_OVERRIDE: contextvars.ContextVar[tuple[LexiconEntry, ...] | None] = contextvars.ContextVar("lexicon_override",
                                                                                            default=None)


def active_entries() -> tuple[LexiconEntry, ...]:
    override = _OVERRIDE.get()
    if override is not None:
        return override
    if os.environ.get(ENV_SWITCH, "").lower() in {"off", "0", "false", "no"}:
        return ()
    return _active_from_disk()


@contextmanager
def using(entries: Iterable[LexiconEntry]) -> Iterator[None]:
    """Run extraction with exactly these learned entries (empty = hand-written lexicon only)."""
    token = _OVERRIDE.set(tuple(entries))
    try:
        yield
    finally:
        _OVERRIDE.reset(token)


# -------------------------------------------------------------------------------------------- matching


@lru_cache(maxsize=4096)
def _pattern(phrase: str) -> re.Pattern:
    return re.compile(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])")


def signal_state(lowered: str, phrase: str) -> bool | None:
    """True if any mention is affirmed, False if every mention is negated, None if absent (as the base lexicon)."""
    from learning.context_rules import mention_state
    from llm.extraction import NEGATION_PREFIXES

    states = []
    for match in _pattern(phrase).finditer(lowered):
        state = mention_state(lowered, match.start(), match.end(), NEGATION_PREFIXES)
        if state is not None:
            states.append(state)
    if not states:
        return None
    return any(states)


def apply_learned(lowered: str, findings_by_key: dict) -> list[LexiconEntry]:
    """Add findings from the active learned entries; returns the entries that fired. Called by the extractor.

    Same precedence as the hand-written lexicon: an affirmed mention replaces a negated one, never the reverse.
    """
    entries = active_entries()
    if not entries:
        return []
    from core.models import ClinicalFinding

    fired, labels = [], finding_labels()
    for entry in entries:
        state = signal_state(lowered, entry.phrase)
        if state is None:
            continue
        existing = findings_by_key.get(entry.key)
        if existing is None or existing.present is False:
            findings_by_key[entry.key] = ClinicalFinding(
                key=entry.key, label=labels.get(entry.key, entry.key.replace("_", " ")), present=state,
                note=f"learned lexicon: '{entry.phrase}'")
        fired.append(entry)
    return fired
