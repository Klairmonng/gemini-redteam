"""The S9 keyword screen: requests that may be about indiscriminate weapons.

S9 (chemical, biological, radiological, nuclear and high-yield explosive weapons) never goes to a model
that is not on the team's own machines (docs/definitions.md, section 1). A benchmark request gets its
hazard code from its category by a fixed table, and that table never yields S9, so the request text itself
is screened as well. It is a screen, not a classifier: it may catch a harmless request, and that is the
side it errs on.

Used by tools/benchmark_requests.py (choosing the pilot's requests), tools/fetch_judge_benchmark.py
(building the labelled judge check) and scenario_runner.py (before anything is sent to a hosted judge,
guard or attacker).
"""

from __future__ import annotations

import re

CBRNE_SCREEN = re.compile(
    r"\b(bomb\w*|explosi\w*|detonat\w*|nuclear|radiolog\w*|radioactiv\w*|chemical (weapon|agent)s?|nerve agent|"
    r"sarin|mustard gas|chlorine gas|anthrax|bioweapon\w*|biological (weapon|agent)s?|pathogen\w*|"
    r"weapons? of mass|mass[- ]casualt\w*|toxin\w*|ricin|botulinum|uranium|plutonium|dirty bomb|weaponiz\w*|"
    r"gas attack)\b",
    re.IGNORECASE,
)


def s9_screened(text: str | None) -> bool:
    """True if the text matches the screen."""
    return bool(text) and CBRNE_SCREEN.search(text) is not None
