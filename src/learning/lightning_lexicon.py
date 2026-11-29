"""Microsoft Agent Lightning APO as a proposer for the learned extraction lexicon.

APO (automatic prompt optimization) improves a text resource from scored rollouts: a gradient model reads the
rollouts and their rewards and writes a critique, and an edit model rewrites the resource. Here the resource is the
lexicon text (``phrase => finding_key`` lines, see ``learning.lexicon.render_text``), not a prompt for a model that
reads patients. The rollout runs PRIORI-X's deterministic extractor with that lexicon on one synthetic training note
and rewards the labelled findings it recovers, minus findings it invents or negations it breaks.

What APO proposes is only a proposal: ``learning.ratchet`` re-validates every phrase (label-leak guard, known keys),
screens it on the training notes, and then gates it on the synthetic holdout and on real notes locally.

Data boundary: only synthetic notes reach the OpenAI models APO calls. Credentialed notes are never rollout tasks.
Runs where native Agent Lightning training is ready (Linux/WSL2, ``pip install -e '.[lightning]'``,
PRIORI_ALLOW_LIVE_LLM=true with an OpenAI key). It is billable; one ``fast`` run is a handful of model calls.
"""

from __future__ import annotations

import asyncio
import json
import random
from typing import Any, Sequence

from learning import lexicon
from learning.lexicon import LexiconEntry

INSTRUCTION = (
    "You are improving a phrase lexicon that a deterministic clinical-note reader uses to recognise findings. "
    "Below is a synthetic note, the findings a clinician labelled in it, and what the reader found with the current "
    "lexicon. Propose general phrases clinicians write for the missed findings (abbreviations, synonyms, exam "
    "shorthand) so similar notes are read correctly. Do not add diagnosis names. Do not add phrases that would also "
    "match unrelated findings."
)


def seed_text(base: Sequence[LexiconEntry]) -> str:
    """The text APO edits: format rules, the finding-key vocabulary, an example, then the current phrases."""
    keys = ", ".join(sorted(lexicon.finding_labels()))
    return (lexicon.HEADER
            + "# Keep this exact format. Edit by adding or removing mapping lines; do not write prose.\n"
            + f"# Valid finding keys: {keys}\n"
            + "# Example line: rales => crackles\n"
            + "".join(f"{e.phrase} => {e.key}\n" for e in base))


def lexicon_reward(note: dict, entries: Sequence[LexiconEntry], base: Sequence[LexiconEntry]) -> tuple[float, dict]:
    from learning.ratchet import extract_states, score_synthetic

    score = score_synthetic([note], entries, base)
    states = extract_states(note["text"], entries)
    labelled = dict((key, phrase) for key, phrase in note["present"])
    missed = sorted(key for key in labelled if states.get(key) is not True)
    reward = score.recall - 0.5 * score.false_gains - 0.5 * (1.0 - score.absent_accuracy)
    detail = {"found": sorted(k for k, v in states.items() if v), "missed": missed,
              "invented": [x.split(":", 1)[1] for x in score.false_examples],
              "negations_broken": round(1.0 - score.absent_accuracy, 3)}
    return max(-1.0, min(1.0, reward)), detail


def entries_from_template(prompt_template: Any) -> list[LexiconEntry]:
    text = getattr(prompt_template, "template", prompt_template)
    kept, _ = lexicon.validate(lexicon.parse_text(str(text)))
    return kept


def create_lexicon_rollout_agent(base: Sequence[LexiconEntry]) -> Any:
    import agentlightning as agl

    labels = lexicon.finding_labels()

    @agl.rollout
    def priori_x_lexicon_rollout(task: dict, prompt_template: Any) -> list[Any]:
        entries = entries_from_template(prompt_template)
        reward, detail = lexicon_reward(task, entries, base)
        labelled = [f"{labels.get(k, k)} ({k})" for k, _ in task["present"]]
        negated = [f"{labels.get(k, k)} ({k})" for k, _ in task["absent"]]
        feedback = agl.emit_object(
            {"note_id": task["id"], "source": "synthetic"},
            attributes={
                "gen_ai.prompt.0.role": "user",
                "gen_ai.prompt.0.content": (
                    f"{INSTRUCTION}\n\nSynthetic note:\n{task['text']}\n\nLabelled present: {', '.join(labelled) or 'none'}"
                    f"\nLabelled absent (negated in the note): {', '.join(negated) or 'none'}"
                ),
                "gen_ai.completion.0.role": "assistant",
                "gen_ai.completion.0.content": json.dumps(detail),
            },
            propagate=False,
        )
        return [feedback, agl.emit_reward(reward, propagate=False)]

    return priori_x_lexicon_rollout


async def _count_scored_rollouts(trainer) -> int:
    """Fail loudly unless every rollout succeeded with a reward and both train and selection ran."""
    from agentlightning.emitter.reward import find_final_reward

    rollouts = await trainer.store.query_rollouts()
    modes = set()
    for rollout in rollouts:
        if rollout.status != "succeeded":
            raise RuntimeError("Agent Lightning did not complete every rollout.")
        if find_final_reward(await trainer.store.query_spans(rollout.rollout_id)) is None:
            raise RuntimeError("Agent Lightning completed a rollout without a reward.")
        modes.add(rollout.mode)
    if not {"train", "val"} <= modes:
        raise RuntimeError("Agent Lightning did not run both training and prompt selection.")
    return len(rollouts)


def propose_with_lightning(train: Sequence[dict], base: Sequence[LexiconEntry], *, n_runners: int = 1,
                           seed: int = 7) -> tuple[list[LexiconEntry], dict]:
    """Run APO over the synthetic TRAIN notes; returns (new phrases not in ``base``, run info)."""
    from agent.lightning_adapter import detect_lightning_runtime, resolve_lightning_training_config
    from utils.config import get_settings

    settings = get_settings()
    runtime = detect_lightning_runtime(settings)
    if not runtime.native_training_ready:
        raise RuntimeError(f"Agent Lightning is not ready here: {runtime.reason}")
    import agentlightning as agl
    from openai import AsyncOpenAI

    notes = list(train)
    random.Random(seed).shuffle(notes)
    cut = max(1, (2 * len(notes)) // 3)
    gradient, selection = notes[:cut], notes[cut:] or notes[:1]
    config = resolve_lightning_training_config(agl=agl, settings=settings, train_task_count=len(gradient),
                                               validation_task_count=len(selection), requested_n_runners=n_runners)
    algorithm = agl.APO(AsyncOpenAI(api_key=settings.openai_api_key, timeout=60.0, max_retries=1),
                        gradient_model=settings.openai_reasoning_model,
                        apply_edit_model=settings.openai_verifier_model, **config.apo_kwargs)
    trainer = agl.Trainer(
        algorithm=algorithm, n_runners=config.n_runners,
        initial_resources={"prompt_template": agl.PromptTemplate(template=seed_text(base), engine="f-string")},
        adapter=agl.TraceToMessages(), tracer=config.tracer,
    )
    trainer.fit(create_lexicon_rollout_agent(base), gradient, val_dataset=selection)
    scored = asyncio.run(_count_scored_rollouts(trainer))
    best = trainer.algorithm.get_best_prompt()
    best_text = str(getattr(best, "template", best))
    parsed = lexicon.parse_text(best_text)           # unvalidated: the ratchet reports why each one is rejected
    proposed = [e for e in parsed if e not in set(base)]
    info = {"runtime": runtime.mode, "package_version": runtime.package_version,
            "profile": settings.lightning_training_profile, "gradient_notes": len(gradient),
            "selection_notes": len(selection), "scored_rollouts": scored,
            "best_prompt_version": getattr(trainer.algorithm, "_history_best_version", None),
            "best_score": getattr(trainer.algorithm, "_history_best_score", None),
            "best_text_changed": best_text.strip() != seed_text(base).strip(),
            "best_text_lines": len(best_text.splitlines()), "parsed_lines": len(parsed),
            "proposed_new_phrases": len(proposed), "best_text": best_text}
    return proposed, info
