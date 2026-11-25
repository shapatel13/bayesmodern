"""T12: record the freeze (commit SHA, parameter-file hashes, settings hash) in docs/PREREG_DEC2.md and tag it.

    python scripts/t12_freeze.py            # appends the freeze block, commits it, tags dec2-freeze
Refuses to run with uncommitted changes under src/, scripts/ or tests/.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
PREREG = ROOT / "docs" / "PREREG_DEC2.md"
PARAMETER_FILES = (
    "src/evidence/data/priors_mimic_ed_admitted.json", "src/evidence/data/kp_wa_cpt_prices.json",
    "src/evidence/data/test_prices_kpwa.json", "src/evidence/data/harm_weights.json",
    "src/evidence/data/other_decomposition.json", "src/evidence/lr_catalog.py", "src/evidence/result_lrs.py",
    "src/evidence/cost_catalog.py", "src/evidence/disease_profiles.py", "src/evidence/complaints.py",
    "src/core/next_best_test.py", "src/core/differential.py", "src/sequential/policy.py",
    "src/sequential/gatekeeper.py", "src/sequential/result_parser.py", "src/datasets/adapters/sdbench.py",
    "src/datasets/adapters/direct.py",
)


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def main() -> int:
    if git("status", "--porcelain", "--", "src", "scripts", "tests"):
        raise SystemExit("Uncommitted changes under src/, scripts/ or tests/; commit them before freezing.")
    if "dec2-freeze" in git("tag", "--list"):
        raise SystemExit("Tag dec2-freeze already exists; the freeze happens once.")
    from utils.config import Settings

    settings = Settings(_env_file=None, allow_live_llm=False, default_model_provider="offline")
    reasoning = {k: getattr(settings, k) for k in ("empirical_priors_enabled", "closed_world_legacy",
                                                    "heuristic_multipliers_enabled", "family_damping_alpha",
                                                    "mechanism_dag_enabled", "open_world_reasoning_enabled", "seed")}
    hashes = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest()[:16] for f in PARAMETER_FILES}
    config_hash = hashlib.sha256(json.dumps({"settings": reasoning, "files": hashes}, sort_keys=True).encode()).hexdigest()
    code_sha = git("rev-parse", "HEAD")
    block = ["", f"- Frozen at: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
             f"- Code commit: `{code_sha}` (the `dec2-freeze` tag adds only this block)",
             f"- Config hash: `{config_hash}`",
             f"- Reasoning settings (defaults): `{json.dumps(reasoning)}`", "- Parameter-file SHA-256 (first 16 hex):"]
    block += [f"  - `{f}`: `{h}`" for f, h in hashes.items()]
    text = PREREG.read_text(encoding="utf-8")
    marker = "(Filled in by `scripts/t12_freeze.py`.)"
    if marker not in text:
        raise SystemExit("Freeze block already filled.")
    PREREG.write_text(text.replace(marker, "\n".join(block).lstrip("\n")), encoding="utf-8")
    git("add", str(PREREG))
    git("commit", "-q", "-m", "T12: freeze (pre-registration filled; held-out run follows)", "-m",
        "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
    git("tag", "dec2-freeze")
    print(f"frozen: code {code_sha[:10]}, config {config_hash[:12]}, tag dec2-freeze -> {git('rev-parse', 'HEAD')[:10]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
