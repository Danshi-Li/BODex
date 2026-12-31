"""Arm side of the G3 pipeline: G3_SIDE=right (default) | left. One process stack plans one side."""
import os

SIDE = os.environ.get("G3_SIDE", "right")
if SIDE not in ("right", "left"):
    raise ValueError(f"G3_SIDE must be right or left, got {SIDE!r}")
LEFT = SIDE == "left"
HAND_NAME = "sharpa_left" if LEFT else "sharpa"        # record["hand_name"]
HAND_CFG = "sharpa_left.yaml" if LEFT else "g3_sharpa.yaml"  # dexonomy/config/hand
MANIP = "sharpa/g3_left_dexonomy.yml" if LEFT else "sharpa/g3_dexonomy.yml"
LINK_PREFIXES = tuple(f"{SIDE}_{f}" for f in ("hand", "thumb", "index", "middle", "ring", "pinky"))
