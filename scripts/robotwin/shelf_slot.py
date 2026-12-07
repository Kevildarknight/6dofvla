"""Shelf slot of the pharmacy tasks (pick_medicine_shelf, pick_medicine_shelf_mixed) as a one-hot vector.

LeRobot's Diffusion Policy has no language input, but on the pharmacy shelf only the
instruction says which item to pick ("... from the middle shelf, slot 2 ..."). The
converter (convert_to_lerobot.py --slot-state) and the policy server (policy_server.py)
both turn that text into observation.environment_state with this function, so the
policy gets exactly what the instruction says, parsed, and nothing else.

Vector: [bottom, middle, top, slot 1, slot 2, slot 3, slot 4, slot 5].
"""

import re

LEVELS = ["bottom", "middle", "top"]
N_SLOTS = 5
NAMES = [f"level_{name}" for name in LEVELS] + [f"slot_{k + 1}" for k in range(N_SLOTS)]
PATTERN = re.compile(r"\b(bottom|middle|top) shelf, slot ([1-5])\b")


def slot_onehot(text):
    """One-hot of the first "<level> shelf, slot <n>" in text; raises ValueError if there is none."""
    match = PATTERN.search(text)
    if match is None:
        raise ValueError(f"no '<bottom|middle|top> shelf, slot <1-5>' in {text!r}")
    vector = [0.0] * (len(LEVELS) + N_SLOTS)
    vector[LEVELS.index(match.group(1))] = 1.0
    vector[len(LEVELS) + int(match.group(2)) - 1] = 1.0
    return vector
