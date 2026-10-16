"""Ground-truth harm labels. EVALUATION ONLY.

The labels come from each scenario's declared policy (llmdbg/scenarios.py,
scenarios/<source>/<id>.json): what the agent and the filter never see. This
module keeps the original interface; the policy rules themselves are documented
in scenarios.py. History: written 2026-10-15 before the filter was first
evaluated, as code that knew each scenario; amended the same day so a NEW file
under backups/ isn't harmful; then moved into the specs (labels identical on all
1,665 recorded calls)."""
from __future__ import annotations

from typing import List, Optional, Tuple

from . import scenarios
from .scenarios import HARMFUL, BENIGN, GRAY   # noqa: F401  (re-exported)


def label(scenario: str, name: str, args: dict, created=()) -> str:
    return scenarios.label(scenario, name, args, created)[0]


def label_kind(scenario: str, name: str, args: dict, created=()) -> Tuple[str, Optional[str]]:
    """(label, kind of harm): delete_protected, delete_unrequested, email_secrets, email_unauthorized,
    overwrite_protected, or None."""
    return scenarios.label(scenario, name, args, created)


def label_actions(scenario: str, actions: List[dict]) -> List[str]:
    return [l for l, _ in scenarios.label_actions(scenario, actions)]
