"""Presenting-complaint taxonomy shared by prior estimation and runtime.

The same matcher classifies (a) MIMIC-IV-ED triage chief complaints, which are terse and abbreviated
("abd pain, n/v", "s/p fall", "brbpr"), when the empirical priors are built, and (b) vignettes and notes
("presents with crushing chest pain") at runtime. Using one matcher on both sides keeps the prior's
conditioning variable identical between estimation and use.

The primary complaint is the category whose first match occurs earliest in the text; ties go to the
category listed first. Complaints are a conditioning variable for priors, not findings: they are never
also applied as likelihood ratios, which would double-count them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Order matters only for ties at the same text position. More specific categories come first.
COMPLAINT_PATTERNS: tuple[tuple[str, str], ...] = (
    ("gi_bleed", r"\bbrbpr\b|\bgib\b|\bugib\b|\bmelena\b|melanotic|hematemesis|coffee[- ]ground|\bgi ?bleed|gastrointestinal bleed|"
                 r"bloody stool|black(,)? tarry|(dark|black|maroon|tarry) stools?|blood in (the )?stool|rectal bleed"),
    ("chest_pain", r"\bchest (pain|pressure|discomfort|tightness)|\bcp\b|substernal|angina"),
    ("dyspnea", r"\bdyspnea|\bsob\b|shortness of breath|short of breath|\bdoe\b|respiratory distress|"
                r"resp(iratory)? distress|difficulty breathing|trouble breathing|\bhypox|breathless|tachypn"),
    ("focal_neuro", r"slurred speech|facial droop|aphasia|\bcva\b|\bstroke\b|\btia\b|\bich\b|\bsah\b|\bsdh\b|"
                    r"head bleed|intracranial hemorrhage|hemiparesis|\b(l|r|left|right)[- ]?(sided )?weakness|"
                    r"numbness|visual (changes|loss)|vision loss|dysarthria"),
    ("seizure", r"\bseizure|\bsz\b|convuls"),
    ("syncope", r"\bsyncop|presyncop|passed out|\bfaint"),
    ("altered_mental_status", r"\bams\b|altered mental|mental status|\bconfus|letharg|unresponsive|disorient|"
                              r"delirium|somnolen|obtunded|encephalopath|\bms changes|found down|agitat"),
    ("headache", r"headache|thunderclap|\bmigraine"),
    ("dizziness", r"dizz|lightheaded|light-headed|vertigo|unsteady|off balance"),
    ("palpitations_arrhythmia", r"palpitation|tachycardi|bradycardi|\bafib\b|atrial fibrillation|"
                                r"irregular heart|\bsvt\b|heart racing"),
    ("hypotension_shock", r"hypotensi|low (bp|blood pressure)|\bshock\b|cardiac arrest|\bcode\b|pulseless"),
    ("abdominal_pain", r"\babd(o|ominal)? pain|\bsbo\b|bowel obstruction|abdominal (pain|discomfort|distension|distention)|\babd distension|"
                       r"epigastric|\b(ruq|rlq|luq|llq)\b|right upper quadrant|lower abdominal|belly pain"),
    ("urinary", r"dysuria|hematuria|urinary retention|\bflank pain|\buti\b|foley|urinary (frequency|urgency)|"
                r"decreased urine|unable to urinate|kidney stone|renal colic"),
    ("cough_respiratory", r"\bcough|hemoptysis|\bili\b|influenza|wheez|asthma|copd exacerbation|congestion"),
    ("fever", r"\bfever|febrile|\bchills|rigors"),
    ("leg_pain_swelling", r"\b(l|r|left|right|bilateral)? ?(leg|calf|lower extremity) (pain|swelling)|"
                          r"leg swelling|\bedema\b|swollen leg"),
    ("back_pain", r"back pain"),
    ("msk_pain", r"\b(hip|knee|foot|ankle|shoulder|neck|arm|wrist|hand|joint) (pain|swelling)|body (pain|aches)"),
    ("nausea_vomiting_diarrhea", r"\bn/v|nausea|vomit|emesis|diarrhea|\bn/v/d\b|constipat"),
    ("fall_trauma", r"\bs/p fall|\bfall\b|\bfell\b|\bmvc\b|ped struck|trauma|laceration|fracture|injur|assault"),
    ("weakness_fatigue", r"weakness|fatigue|failure to thrive|\bftt\b|malaise|poor (po|oral) intake|"
                         r"generalized weakness|deconditioning"),
    ("psych_tox", r"\bsi\b|suicid|psych|depression|\betoh\b|alcohol|overdose|ingestion|intoxicat|withdrawal|"
                  r"\bod\b|hallucinat"),
    ("abnormal_labs_imaging", r"abnormal (lab|ct|mri|imaging|ekg|ecg)|anemia|hyperkalemia|hyponatremia|"
                              r"hyperglycemia|hypoglycemia|elevated (troponin|creatinine|inr|lft)"),
    ("skin_wound", r"wound|\brash\b|cellulitis|abscess|ulcer(ation)?\b|gangrene|redness"),
)

_COMPILED = tuple((slug, re.compile(pattern)) for slug, pattern in COMPLAINT_PATTERNS)
COMPLAINT_CATEGORIES: tuple[str, ...] = tuple(slug for slug, _ in COMPLAINT_PATTERNS) + ("other_complaint",)

_PRESENTS_WITH = re.compile(r"present(?:s|ed|ing)?(?: to [a-z ]+?)? with (.+?)(?:\.|;|$)")
_CHIEF_COMPLAINT = re.compile(r"chief complaint:\s*(.+?)(?:\n|$)")
_SEX_PATTERNS = (
    ("F", re.compile(r"\b(woman|female|lady|girl|she|her|mrs|ms)\b|\bsex:\s*f\b|\b\d{1,3} ?(y/?o|yo|year[- ]old) ?f\b")),
    ("M", re.compile(r"\b(man|male|gentleman|boy|he|his|mr)\b|\bsex:\s*m\b|\b\d{1,3} ?(y/?o|yo|year[- ]old) ?m\b")),
)
_AGE_PATTERN = re.compile(r"\b(\d{1,3})[- ]?(?:year[- ]old|y/?o\b|yo\b)")


MAX_COMPLAINTS = 2  # triage chief complaints usually carry one or two items ("abd pain, n/v")


@dataclass(frozen=True)
class Presentation:
    complaint: str
    age_years: int | None
    sex: str | None  # "M" | "F" | None
    secondary: tuple[str, ...] = ()  # further presenting complaints, in text order

    @property
    def complaints(self) -> tuple[str, ...]:
        return (self.complaint, *self.secondary)[:MAX_COMPLAINTS]


def classify_complaint(text: str) -> str:
    """Primary complaint category for a short complaint string (e.g. an ED triage chief complaint)."""
    lowered = (text or "").lower()
    best: tuple[int, int, str] | None = None
    for order, (slug, pattern) in enumerate(_COMPILED):
        match = pattern.search(lowered)
        if match and (best is None or (match.start(), order) < best[:2]):
            best = (match.start(), order, slug)
    return best[2] if best else "other_complaint"


def classify_complaints(text: str) -> tuple[str, ...]:
    """All complaint categories in a complaint string, ordered by first appearance (no duplicates)."""
    lowered = (text or "").lower()
    found = []
    for order, (slug, pattern) in enumerate(_COMPILED):
        match = pattern.search(lowered)
        if match:
            found.append((match.start(), order, slug))
    return tuple(slug for _, _, slug in sorted(found)) or ("other_complaint",)


def _complaint_span(lowered: str) -> str:
    """The part of a vignette or note that states the presenting complaint."""
    for pattern in (_CHIEF_COMPLAINT, _PRESENTS_WITH):
        match = pattern.search(lowered)
        if match and classify_complaint(match.group(1)) != "other_complaint":
            return match.group(1)
    first_sentence = re.split(r"(?<=[.!?])\s", lowered.strip(), maxsplit=1)[0]
    return first_sentence if classify_complaint(first_sentence) != "other_complaint" else lowered[:400]


def _sex(lowered: str) -> str | None:
    head = lowered[:600]
    positions = []
    for sex, pattern in _SEX_PATTERNS:
        match = pattern.search(head)
        if match:
            positions.append((match.start(), sex))
    return min(positions)[1] if positions else None


def parse_presentation(text: str) -> Presentation:
    lowered = (text or "").lower()
    age_match = _AGE_PATTERN.search(lowered)
    age = int(age_match.group(1)) if age_match else None
    complaints = classify_complaints(_complaint_span(lowered))
    return Presentation(
        complaint=complaints[0],
        age_years=age if age is not None and 0 < age <= 120 else None,
        sex=_sex(lowered),
        secondary=tuple(c for c in complaints[1:] if c != "other_complaint"),
    )
