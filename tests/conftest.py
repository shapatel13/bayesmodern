"""Test-suite isolation: no network LLM, ever.

The repository's .env can enable live OpenAI calls for interactive use. Tests must be hermetic and must never send
text to a third-party model, so the .env file is not read during tests and any live-LLM variables inherited from
the shell are removed. Tests that exercise the live-LLM *code paths* pass explicit settings with a fake key and
mock the client, which still works because nothing here overrides explicit constructor arguments.
"""

from __future__ import annotations

import os

from utils.config import Settings

Settings.model_config["env_file"] = None
for _name in ("PRIORI_ALLOW_LIVE_LLM", "PRIORI_DEFAULT_MODEL_PROVIDER", "OPENAI_API_KEY", "GOOGLE_API_KEY"):
    os.environ.pop(_name, None)
