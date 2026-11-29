"""ConText-style assertion rules for the deterministic reader (opt-in: ``PRIORI_CONTEXT_RULES=on``).

The hand-written reader negates a mention when "no", "without", "denies", "denied" or "not" appears earlier in the
same sentence. ConText (Harkema, Dowling, Thornblade, Chapman, J Biomed Inform 2009;42:839-51; implemented in
medspaCy, github.com/medspacy/medspacy) adds what discharge notes need:

- more pre-negation cues ("negative for", "free of", "absence of") and post-negation cues ("troponin negative",
  "pneumonia was ruled out"), so a test named in a note is not read as a positive result;
- pseudo-triggers that contain a cue but do not negate ("no change in", "not only", "gram negative");
- termination terms that end a cue's scope ("no fever but cough": cough stays affirmed);
- hypothetical and other-experiencer scope ("return if chest pain", "family history of MI", "rule out PE"): the
  mention is ignored rather than read as present or absent.

Off by default; turned on only after it passes the same real-notes gate as the learned lexicon.
"""

from __future__ import annotations

import os
import re

ENV_SWITCH = "PRIORI_CONTEXT_RULES"
WINDOW = 80
PRE_NEGATION = ("no ", "without ", "denies ", "denied ", "not ", "negative for ", "neg for ", "free of ",
                "absence of ", "never had ", "no evidence of ", "no signs of ")
PSEUDO = ("no change", "no increase", "no further", "not only", "not necessarily", "not certain", "gram negative",
          "no significant change", "without change", "not been able")
TERMINATION = (" but ", " however", " although", " though ", " except", " aside from", " apart from", " which ",
               " secondary to", " due to")
HYPOTHETICAL = ("family history", "fhx", "fh of", "mother had", "father had", "brother had", "sister had",
                "return if", "return to the ed", "return for", "return with", "call if", "call your", "seek medical",
                "seek care", "if you", "if he ", "if she ", "precautions", "monitor for", "watch for", "risk of",
                "rule out", "r/o ", "to evaluate for", "evaluate for", "screen for", "concern for development")
POST_NEGATION = re.compile(r"^[\s:,-]{0,3}(?:was |were |is |are |has been |have been |)?(?:negative|neg\b|ruled out|"
                           r"absent|not present|denied|unremarkable|within normal limits|wnl\b|normal\b)")
BOUNDARY = re.compile(r"[.;:\n]")


def enabled() -> bool:
    return os.environ.get(ENV_SWITCH, "").lower() in {"on", "1", "true", "yes"}


def _scope(prefix: str) -> str:
    """Text between the last sentence boundary and the mention."""
    cut = max((m.end() for m in BOUNDARY.finditer(prefix)), default=0)
    return prefix[cut:]


def assertion(lowered: str, start: int, end: int) -> bool | None:
    """True = affirmed, False = negated, None = hypothetical / other person (ignore this mention)."""
    scope = _scope(lowered[max(0, start - WINDOW):start])
    for term in TERMINATION:
        index = scope.rfind(term)
        if index != -1:
            scope = scope[index + len(term):]
    if any(term in scope for term in HYPOTHETICAL):
        return None
    cleaned = scope
    for pseudo in PSEUDO:
        cleaned = cleaned.replace(pseudo, " " * len(pseudo))
    if any(cue in cleaned for cue in PRE_NEGATION):
        return False
    after = lowered[end:end + 40]
    if POST_NEGATION.match(BOUNDARY.split(after, maxsplit=1)[0]):
        return False
    return True


def legacy_negated(lowered: str, start: int, cues: tuple[str, ...]) -> bool:
    """The original rule, kept verbatim for when ConText rules are off."""
    prefix = lowered[max(0, start - WINDOW):start]
    boundary = max(prefix.rfind("."), prefix.rfind(";"), prefix.rfind(":"), prefix.rfind("\n"))
    return any((index := prefix.rfind(cue)) != -1 and index > boundary for cue in cues)


def mention_state(lowered: str, start: int, end: int, cues: tuple[str, ...]) -> bool | None:
    if enabled():
        return assertion(lowered, start, end)
    return not legacy_negated(lowered, start, cues)
