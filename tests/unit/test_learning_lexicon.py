"""Learned lexicon + ratchet: synthetic fixtures only."""

from __future__ import annotations

import sys
import types

import pytest

from learning import lexicon, ratchet
from learning.lexicon import LexiconEntry


def test_phrases_match_on_word_boundaries_and_respect_negation():
    assert lexicon.signal_state("pt with sob at rest", "sob") is True
    assert lexicon.signal_state("he is sober today", "sob") is None
    assert lexicon.signal_state("he doesn't drive", "doe") is None
    assert lexicon.signal_state("denies sob. jvd present", "sob") is False
    assert lexicon.signal_state("afebrile on arrival", "febrile") is None
    assert lexicon.signal_state("febrile to 39", "febrile") is True


def test_validation_blocks_diagnosis_names_unknown_keys_and_numeric_keys():
    kept, rejected = lexicon.validate([
        LexiconEntry("Rales", "crackles"),
        LexiconEntry("aortic dissection", "ct_aortic_dissection"),
        LexiconEntry("nstemi", "troponin_positive"),
        LexiconEntry("rvr", "atrial_fibrillation_rhythm"),
        LexiconEntry("jvd", "not_a_key"),
        LexiconEntry("bnp high", "bnp_100_or_more"),
        LexiconEntry("rales", "crackles"),
    ])
    assert kept == [LexiconEntry("rales", "crackles")]
    assert rejected == {"names_a_diagnosis": 3, "unknown_or_blocked_key": 2, "duplicate": 1}


def test_text_round_trip_tolerates_optimizer_formatting():
    entries = [LexiconEntry("jvd", "elevated_jvp"), LexiconEntry("rales", "crackles")]
    text = lexicon.render_text(entries) + "- 'black stools' -> melena\n* sob: dyspnea\nnot a mapping line\n"
    assert lexicon.parse_text(text) == [*entries, LexiconEntry("black stools", "melena"), LexiconEntry("sob", "dyspnea")]


def test_using_overrides_and_restores_the_active_lexicon():
    note = "SOB and JVD on exam."
    with lexicon.using([]):
        before = ratchet.extract_states(note, [])
    with lexicon.using([LexiconEntry("jvd", "elevated_jvp")]):
        assert lexicon.active_entries() == (LexiconEntry("jvd", "elevated_jvp"),)
    after = ratchet.extract_states(note, [LexiconEntry("jvd", "elevated_jvp"), LexiconEntry("sob", "dyspnea")])
    assert before.get("elevated_jvp") is None and after["elevated_jvp"] is True and after["dyspnea"] is True


def test_learned_phrase_never_overrides_an_affirmed_finding_with_a_negation():
    states = ratchet.extract_states("Shortness of breath. Denies SOB at night.", [LexiconEntry("sob", "dyspnea")])
    assert states["dyspnea"] is True


def test_synthetic_notes_are_well_formed():
    notes = ratchet.load_notes()
    assert {n["split"] for n in notes} == {"train", "holdout"}
    assert len({n["id"] for n in notes}) == len(notes)
    keys = lexicon.finding_labels()
    for note in notes:
        for key, phrase in note["present"] + note["absent"]:
            assert phrase.lower() in note["text"].lower(), (note["id"], phrase)
            assert key in keys, (note["id"], key)


def test_offline_proposer_improves_holdout_without_false_findings():
    train, holdout = ratchet.load_notes("train"), ratchet.load_notes("holdout")
    valid, _ = lexicon.validate(ratchet.propose_offline(train, []))
    kept, dropped = ratchet.precision_screen(valid, train, [])
    assert kept and dropped.get("false_finding_on_train", 0) >= 1    # "ste" also fires on "diffuse STE"
    base, cand = ratchet.score_synthetic(holdout, [], []), ratchet.score_synthetic(holdout, kept, [])
    assert cand.recall > base.recall + 0.2
    assert cand.false_gains == 0 and cand.absent_accuracy == 1.0


def test_gate_rules():
    base = {"top1": 0.5, "top1_original": 0.8, "logloss": 1.2, "oos_silent_confident": 0.1}
    assert ratchet.passes(base, {**base, "logloss": 1.1})
    assert not ratchet.passes(base, {**base, "logloss": 1.1, "top1_original": 0.75})
    assert not ratchet.passes(base, {**base, "logloss": 1.1, "oos_silent_confident": 0.12})
    assert not ratchet.passes(base, dict(base))
    assert ratchet._suppress({"n_in_scope": 12, "top1": 0.5, "logloss": 1.0, "n_original_scope": 40,
                              "top1_original": 0.81234, "n_out_of_scope": 3, "oos_silent_confident": 0.0}) == {
        "n_in_scope": "<30", "top1": None, "logloss": None, "n_original_scope": 40, "top1_original": 0.8123,
        "n_out_of_scope": "<30", "oos_silent_confident": None}


def test_run_without_real_gate_stages_a_candidate(tmp_path):
    registry = tmp_path / "lexicon.json"
    report = ratchet.run(proposer="offline", registry_path=registry)
    assert report["status"] == "candidate" and report["added"]
    saved = lexicon.load_registry(registry)
    assert saved["active_version"] == "lex-v0"                     # never activated without the real-data gate
    assert saved["versions"][-1]["status"] == "candidate"


def test_lightning_proposals_go_through_the_same_screen(tmp_path):
    proposals = [LexiconEntry("jvd", "elevated_jvp"), LexiconEntry("heart failure", "elevated_jvp"),
                 LexiconEntry("pitting edema", "fever")]
    report = ratchet.run(proposer="lightning", registry_path=tmp_path / "lex.json", lightning_proposals=proposals)
    assert report["synthetic"]["rejected_by_rules"] == {"names_a_diagnosis": 1}
    assert {e["phrase"] for e in report["added"]} == {"jvd"}       # "pitting edema => fever" invents a finding


def test_lightning_rollout_scores_the_lexicon_text(monkeypatch):
    emitted = []
    fake = types.SimpleNamespace(
        rollout=lambda fn: fn,
        emit_object=lambda obj, attributes, propagate: emitted.append(("object", obj, attributes)) or "span",
        emit_reward=lambda value, propagate: emitted.append(("reward", value)) or "reward",
    )
    monkeypatch.setitem(sys.modules, "agentlightning", fake)
    from learning.lightning_lexicon import create_lexicon_rollout_agent

    note = next(n for n in ratchet.load_notes("train") if n["id"] == "syn-hf-1")
    agent = create_lexicon_rollout_agent([])
    agent(note, types.SimpleNamespace(template=lexicon.HEADER))
    agent(note, types.SimpleNamespace(template=lexicon.HEADER + "jvd => elevated_jvp\nrales => crackles\n"))
    rewards = [value for kind, value, *_ in emitted if kind == "reward"]
    assert rewards[1] > rewards[0]
    prompt = emitted[0][2]["gen_ai.prompt.0.content"]
    assert "Synthetic note" in prompt and "elevated_jvp" in prompt


def test_registry_add_version_archives_previous_active(tmp_path):
    registry = lexicon.load_registry(tmp_path / "missing.json")
    version = lexicon.add_version(registry, entries=[LexiconEntry("jvd", "elevated_jvp")], source="offline",
                                  status="active", based_on="lex-v0", gate=None, notes=[])
    assert version == "lex-v1" and registry["active_version"] == "lex-v1"
    assert [v["status"] for v in registry["versions"]] == ["archived", "active"]


@pytest.fixture(autouse=True)
def _isolate_runtime_lexicon(monkeypatch):
    monkeypatch.setattr(lexicon, "_active_from_disk", lambda: ())


def test_context_rules_off_by_default_and_on_when_switched(monkeypatch):
    from learning import context_rules
    from llm.extraction import _keyword_signal_state

    note = "troponin negative x2. no fever but cough. return if chest pain. family history of seizure."
    monkeypatch.delenv(context_rules.ENV_SWITCH, raising=False)
    legacy = {n: _keyword_signal_state(note, n) for n in ("troponin", "fever", "chest pain", "seizure")}
    assert legacy == {"troponin": True, "fever": False, "chest pain": True, "seizure": True}
    monkeypatch.setenv(context_rules.ENV_SWITCH, "on")
    ctx = {n: _keyword_signal_state(note, n) for n in ("troponin", "fever", "chest pain", "seizure")}
    assert ctx == {"troponin": False, "fever": False, "chest pain": None, "seizure": None}
    assert context_rules.assertion("no fever but cough", 15, 20) is True
    assert context_rules.assertion("no change in dyspnea", 13, 20) is True
