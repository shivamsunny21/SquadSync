"""
Pre-shot feature engineering for the neural xG model.

Every feature here is known at (or before) the moment the shot is taken:
  * geometry of the shot location (distance, visible goal angle)
  * body part / technique / shot type / play pattern
  * StatsBomb situation flags (first time, one-on-one, open goal, under pressure ...)
  * the assisting pass (cross, through ball, cut-back, height, set piece)
  * the shot freeze frame: positions of all visible players at the moment of
    the shot (defenders in the shooting lane, goalkeeper position ...)

Post-shot information (end location, outcome, deflection, StatsBomb's own xG)
is never used as a model input.
"""

import math

from src.config import GOAL_CENTER, LEFT_POST, RIGHT_POST


def shot_distance(x, y):
    return math.hypot(GOAL_CENTER[0] - x, GOAL_CENTER[1] - y)


def shot_angle(x, y):
    """Visible goal angle (radians) subtended by the two posts."""
    ax, ay = LEFT_POST[0] - x, LEFT_POST[1] - y
    bx, by = RIGHT_POST[0] - x, RIGHT_POST[1] - y
    cross = ax * by - ay * bx
    dot = ax * bx + ay * by
    return abs(math.atan2(cross, dot))


def _point_in_triangle(px, py, a, b, c):
    def sign(p1x, p1y, p2, p3):
        return (p1x - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1y - p3[1])

    d1 = sign(px, py, a, b)
    d2 = sign(px, py, b, c)
    d3 = sign(px, py, c, a)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


def freeze_frame_features(x, y, freeze_frame):
    """
    Features from the StatsBomb shot freeze frame.

    freeze_frame: list of dicts with keys location, teammate, position.
    Returns a dict; when no freeze frame exists, ff_available = 0 and the
    remaining values are None (imputed later from the training set).
    """
    out = {
        "ff_available": 0,
        "n_def_in_cone": None,
        "n_att_in_cone": None,
        "gk_in_cone": None,
        "gk_dist_to_goal": None,
        "gk_dist_to_shooter": None,
        "nearest_def_dist": None,
        "n_def_within_5": None,
    }
    if not freeze_frame:
        return out

    shooter = (x, y)
    n_def_cone = 0
    n_att_cone = 0
    n_def_close = 0
    nearest = None
    gk = None

    for p in freeze_frame:
        loc = p.get("location")
        if not loc or len(loc) < 2:
            continue
        px, py = float(loc[0]), float(loc[1])
        teammate = bool(p.get("teammate", False))
        position = (p.get("position") or {}).get("name", "")
        in_cone = _point_in_triangle(px, py, shooter, LEFT_POST, RIGHT_POST)

        if teammate:
            if in_cone:
                n_att_cone += 1
            continue

        if position == "Goalkeeper":
            gk = (px, py, in_cone)
            continue

        dist = math.hypot(px - x, py - y)
        nearest = dist if nearest is None else min(nearest, dist)
        if dist <= 5.0:
            n_def_close += 1
        if in_cone:
            n_def_cone += 1

    out["ff_available"] = 1
    out["n_def_in_cone"] = n_def_cone
    out["n_att_in_cone"] = n_att_cone
    out["nearest_def_dist"] = nearest if nearest is not None else 30.0
    out["n_def_within_5"] = n_def_close

    if gk is not None:
        out["gk_in_cone"] = int(gk[2])
        out["gk_dist_to_goal"] = math.hypot(gk[0] - GOAL_CENTER[0], gk[1] - GOAL_CENTER[1])
        out["gk_dist_to_shooter"] = math.hypot(gk[0] - x, gk[1] - y)
    else:
        # No goalkeeper visible in the frame (e.g. keeper out of shot / open goal).
        out["gk_in_cone"] = 0
    return out
