"""Data loading, field normalization and feature tables for the
NFL Big Data Bowl 2026 (Prediction) competition.

Conventions
-----------
* Field: x in [0, 120] yards (including end zones), y in [0, 53.3] yards.
* Tracking is sampled at 10 Hz, so one frame = 0.1 s.
* NGS angles: 0 deg points to +y and angles grow clockwise, so a player
  moving with speed ``s`` and direction ``dir`` has
  ``vx = s * sin(dir)`` and ``vy = s * cos(dir)``.
* All modelling happens in a *normalized* frame where the offense always
  moves towards increasing x (plays with ``play_direction == "left"`` are
  rotated by 180 degrees). Predictions are rotated back at the end.
"""
from __future__ import annotations

import glob
import os
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd

FIELD_X = 120.0
FIELD_Y = 53.3
FPS = 10.0
DT = 1.0 / FPS

PLAY_KEYS = ["game_id", "play_id"]
PLAYER_KEYS = PLAY_KEYS + ["nfl_id"]
FRAME_KEYS = PLAYER_KEYS + ["frame_id"]

COMPETITION = "nfl-big-data-bowl-2026-prediction"

ROLE_MAP = {"Targeted Receiver": 0, "Defensive Coverage": 1, "Other Route Runner": 2, "Passer": 3}
POSITIONS = ["QB", "RB", "FB", "WR", "TE", "CB", "S", "FS", "SS", "ILB", "OLB", "MLB", "LB", "DE", "DT", "NT"]
POS_MAP = {p: i for i, p in enumerate(POSITIONS)}

_INPUT_DTYPES = {
    "game_id": "int64", "play_id": "int32", "nfl_id": "int32", "frame_id": "int16",
    "absolute_yardline_number": "int16", "player_weight": "int16", "num_frames_output": "int16",
    "x": "float32", "y": "float32", "s": "float32", "a": "float32", "dir": "float32", "o": "float32",
    "ball_land_x": "float32", "ball_land_y": "float32",
    "play_direction": "category", "player_position": "category", "player_side": "category",
    "player_role": "category",
}
_OUTPUT_DTYPES = {"game_id": "int64", "play_id": "int32", "nfl_id": "int32", "frame_id": "int16",
                  "x": "float32", "y": "float32"}


# --------------------------------------------------------------------------- loading
def find_data_dir(candidates: Optional[Iterable[str]] = None) -> str:
    """Return the first directory that contains the competition's ``train/`` folder."""
    env = os.environ.get("NFL_DATA_DIR")
    paths = [env] if env else []
    paths += list(candidates or []) + [
        f"/kaggle/input/{COMPETITION}",
        f"/kaggle/input/competitions/{COMPETITION}",
        f"/content/{COMPETITION}",
        f"/content/drive/MyDrive/{COMPETITION}",
        f"./data/{COMPETITION}",
        f"./{COMPETITION}",
        f"../{COMPETITION}",
    ]
    for p in paths:
        if p and os.path.isdir(os.path.join(p, "train")):
            return os.path.abspath(p)
    # Kaggle may mount competition data in a sub-folder (e.g. /kaggle/input/competitions/<slug>)
    for pattern in ["/kaggle/input/*/train/input_2023_w01.csv", "/kaggle/input/*/*/train/input_2023_w01.csv"]:
        hits = sorted(glob.glob(pattern))
        if hits:
            return os.path.dirname(os.path.dirname(hits[0]))
    raise FileNotFoundError(
        "Competition data not found. Set NFL_DATA_DIR or place the data in ./data/" + COMPETITION)


def _week_files(data_dir: str, kind: str, weeks: Optional[Iterable[int]]) -> list:
    files = sorted(glob.glob(os.path.join(data_dir, "train", f"{kind}_2023_w*.csv")))
    if weeks is not None:
        wanted = {f"w{int(w):02d}" for w in weeks}
        files = [f for f in files if os.path.basename(f).split("_")[-1][:3] in wanted]
    if not files:
        raise FileNotFoundError(f"No {kind} files in {data_dir}/train")
    return files


def load_train(data_dir: str, weeks: Optional[Iterable[int]] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the weekly input (pre-pass) and output (post-pass) files.

    A ``week`` column is added to both frames so results can be sliced by week.
    """
    ins, outs = [], []
    for f in _week_files(data_dir, "input", weeks):
        df = pd.read_csv(f, dtype=_INPUT_DTYPES)
        df["week"] = np.int8(os.path.basename(f)[-6:-4])
        ins.append(df)
    for f in _week_files(data_dir, "output", weeks):
        df = pd.read_csv(f, dtype=_OUTPUT_DTYPES)
        df["week"] = np.int8(os.path.basename(f)[-6:-4])
        outs.append(df)
    inp = pd.concat(ins, ignore_index=True)
    out = pd.concat(outs, ignore_index=True)
    for c in ["play_direction", "player_position", "player_side", "player_role"]:
        inp[c] = inp[c].astype("category")
    return inp, out


def load_test(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the public ``test.csv`` (rows to predict) and ``test_input.csv``."""
    test = pd.read_csv(os.path.join(data_dir, "test.csv"))
    test_input = pd.read_csv(os.path.join(data_dir, "test_input.csv"), dtype=_INPUT_DTYPES)
    return test, test_input


# --------------------------------------------------------------------------- normalization
def normalize_direction(df: pd.DataFrame) -> pd.DataFrame:
    """Rotate left-moving plays by 180 degrees so the offense always moves right.

    Adds ``is_left`` (1 for rotated plays) and ``los_x`` (line of scrimmage in the
    normalized frame). ``absolute_yardline_number`` is given in the original x
    coordinate, so it is rotated together with x.
    """
    df = df.copy()
    left = (df["play_direction"].astype(str) == "left").to_numpy()
    df["is_left"] = left.astype(np.int8)
    for c, L in [("x", FIELD_X), ("y", FIELD_Y), ("ball_land_x", FIELD_X), ("ball_land_y", FIELD_Y)]:
        if c in df:
            df[c] = np.where(left, L - df[c], df[c]).astype(np.float32)
    for c in ["dir", "o"]:
        if c in df:
            df[c] = np.where(left, (df[c] + 180.0) % 360.0, df[c]).astype(np.float32)
    if "absolute_yardline_number" in df:
        df["los_x"] = np.where(left, FIELD_X - df["absolute_yardline_number"],
                               df["absolute_yardline_number"]).astype(np.float32)
    return df


def flip_xy(x: np.ndarray, y: np.ndarray, is_left: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Apply (or undo - the transform is its own inverse) the 180 degree rotation."""
    left = np.asarray(is_left).astype(bool)
    return np.where(left, FIELD_X - x, x), np.where(left, FIELD_Y - y, y)


def height_to_inches(h) -> float:
    try:
        feet, inch = str(h).split("-")
        return int(feet) * 12 + int(inch)
    except (ValueError, AttributeError):
        return np.nan


def angle_diff(a, b):
    """Absolute smallest difference between two angles in degrees, in [0, 180]."""
    return np.abs((np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0)


# --------------------------------------------------------------------------- feature tables
def add_kinematics(df: pd.DataFrame) -> pd.DataFrame:
    """Velocity / acceleration components from s, a, dir and from position differences."""
    df = df.sort_values(FRAME_KEYS).copy()
    rad = np.deg2rad(df["dir"].to_numpy())
    df["vx"] = (df["s"].to_numpy() * np.sin(rad)).astype(np.float32)
    df["vy"] = (df["s"].to_numpy() * np.cos(rad)).astype(np.float32)
    g = df.groupby(PLAYER_KEYS, sort=False, observed=True)
    df["vx_pos"] = ((df["x"] - g["x"].shift(1)) / DT).astype(np.float32)
    df["vy_pos"] = ((df["y"] - g["y"].shift(1)) / DT).astype(np.float32)
    # acceleration vector from the change in velocity over the last 2 frames
    df["ax_est"] = ((df["vx"] - g["vx"].shift(2)) / (2 * DT)).astype(np.float32)
    df["ay_est"] = ((df["vy"] - g["vy"].shift(2)) / (2 * DT)).astype(np.float32)
    df["s_lag5"] = g["s"].shift(5)
    df["dir_lag5"] = g["dir"].shift(5)
    return df


def add_interactions(last: pd.DataFrame) -> pd.DataFrame:
    """Describe each player relative to the other players of the same play.

    ``last`` must hold *all* players of a play (one row each, at the last
    pre-pass frame), so call this before filtering on ``player_to_predict``.
    Differences are always "other minus me".

    * ``tr_*``: targeted receiver (zero for the receiver himself)
    * ``opp_*``: nearest opponent, plus opponents within 5 yards
    * ``ball_rank``: rank by distance to the landing spot within the own team
    * ``opp_ball_dist``: distance from the landing spot to the closest opponent
    * ``cv_miss_*``: ball minus the constant-velocity position at arrival
    """
    last = last.reset_index(drop=True)
    x, y, vx, vy = (last[c].to_numpy(np.float64) for c in ["x", "y", "vx", "vy"])
    off = last["is_offense"].to_numpy() == 1
    target = last["role_id"].to_numpy() == ROLE_MAP["Targeted Receiver"]
    ball = last["dist_ball"].to_numpy(np.float64)

    cols = {c: np.full(len(last), np.nan) for c in INTERACTION_PLAYER_FEATURES}
    for idx in last.groupby(PLAY_KEYS, sort=False).indices.values():
        tr = idx[target[idx]]
        if len(tr):
            j = tr[0]
            cols["tr_dx"][idx], cols["tr_dy"][idx] = x[j] - x[idx], y[j] - y[idx]
            cols["tr_dvx"][idx], cols["tr_dvy"][idx] = vx[j] - vx[idx], vy[j] - vy[idx]
            cols["tr_dist"][idx] = np.hypot(x[j] - x[idx], y[j] - y[idx])
            cols["tr_ball_dist"][idx] = ball[j]
        for me, opp in [(idx[off[idx]], idx[~off[idx]]), (idx[~off[idx]], idx[off[idx]])]:
            if not len(me):
                continue
            cols["ball_rank"][me] = ball[me].argsort().argsort()
            if not len(opp):
                continue
            d = np.hypot(x[opp][None, :] - x[me][:, None], y[opp][None, :] - y[me][:, None])
            j = opp[d.argmin(axis=1)]
            cols["opp_dx"][me], cols["opp_dy"][me] = x[j] - x[me], y[j] - y[me]
            cols["opp_dvx"][me], cols["opp_dvy"][me] = vx[j] - vx[me], vy[j] - vy[me]
            cols["opp_dist"][me] = d.min(axis=1)
            cols["opp_within5"][me] = (d < 5.0).sum(axis=1)
            cols["opp_ball_dist"][me] = ball[opp].min()
    T = last["flight_time"].to_numpy(np.float64)
    cols["cv_miss_dx"] = last["dx_ball"].to_numpy() - vx * T
    cols["cv_miss_dy"] = last["dy_ball"].to_numpy() - vy * T
    for c, v in cols.items():
        last[c] = v.astype(np.float32)
    return last


def build_player_table(inp: pd.DataFrame, only_to_predict: bool = True, interactions: bool = False) -> pd.DataFrame:
    """One row per player at the last pre-pass frame, with basic features.

    By default only the *simple* features of Assignment 1 are built (kinematics,
    ball landing spot, player attributes). ``interactions=True`` adds the
    Assignment 2 features that relate each player to the others.
    """
    df = add_kinematics(normalize_direction(inp))
    last = df.groupby(PLAYER_KEYS, sort=False, observed=True).tail(1).copy()
    last = last.rename(columns={"frame_id": "last_input_frame"})

    last["s_change5"] = last["s"] - last["s_lag5"]
    last["dir_change5"] = (last["dir"] - last["dir_lag5"] + 180.0) % 360.0 - 180.0
    for c in ["vx_pos", "vy_pos", "ax_est", "ay_est", "s_change5", "dir_change5"]:
        last[c] = last[c].fillna(0.0)

    T = last["num_frames_output"].to_numpy() * DT
    last["flight_time"] = T
    last["dx_ball"] = last["ball_land_x"] - last["x"]
    last["dy_ball"] = last["ball_land_y"] - last["y"]
    last["dist_ball"] = np.hypot(last["dx_ball"], last["dy_ball"])
    last["angle_to_ball"] = np.rad2deg(np.arctan2(last["dx_ball"], last["dy_ball"])) % 360.0
    last["dir_vs_ball"] = angle_diff(last["dir"], last["angle_to_ball"])
    last["o_vs_ball"] = angle_diff(last["o"], last["angle_to_ball"])
    last["req_speed"] = last["dist_ball"] / np.maximum(T, DT)
    last["closing_speed"] = (last["vx"] * last["dx_ball"] + last["vy"] * last["dy_ball"]) / (last["dist_ball"] + 1e-6)

    last["height_in"] = last["player_height"].map(height_to_inches)
    birth = pd.to_datetime(last["player_birth_date"], errors="coerce")
    last["age"] = (pd.Timestamp("2023-09-07") - birth).dt.days / 365.25
    last["role_id"] = last["player_role"].astype(str).map(ROLE_MAP).fillna(-1).astype(np.int8)
    last["pos_id"] = last["player_position"].astype(str).map(POS_MAP).fillna(-1).astype(np.int8)
    last["is_offense"] = (last["player_side"].astype(str) == "Offense").astype(np.int8)
    last["x_from_los"] = last["x"] - last["los_x"]
    last["dist_sideline"] = np.minimum(last["y"], FIELD_Y - last["y"])

    if interactions:
        last = add_interactions(last)
    if only_to_predict:
        last = last[last["player_to_predict"].astype(bool)]
    return last.reset_index(drop=True)


PLAYER_FEATURES = [
    "x", "y", "s", "a", "dir", "o", "vx", "vy", "vx_pos", "vy_pos", "ax_est", "ay_est",
    "s_change5", "dir_change5", "flight_time", "num_frames_output", "ball_land_x", "ball_land_y",
    "dx_ball", "dy_ball", "dist_ball", "angle_to_ball", "dir_vs_ball", "o_vs_ball", "req_speed",
    "closing_speed", "height_in", "player_weight", "age", "role_id", "pos_id", "is_offense",
    "x_from_los", "dist_sideline",
]
FRAME_FEATURES = ["frame_id", "t", "t_frac", "frames_left", "cv_dx", "cv_dy", "ball_dx_lin", "ball_dy_lin"]
FEATURES = PLAYER_FEATURES + FRAME_FEATURES

# Assignment 2: features that describe the other players of the play
INTERACTION_PLAYER_FEATURES = [
    "tr_dx", "tr_dy", "tr_dvx", "tr_dvy", "tr_dist", "tr_ball_dist",
    "opp_dx", "opp_dy", "opp_dvx", "opp_dvy", "opp_dist", "opp_within5", "opp_ball_dist",
    "ball_rank", "cv_miss_dx", "cv_miss_dy",
]
INTERACTION_FRAME_FEATURES = ["tr_path_dx", "tr_path_dy"]
INTERACTION_FEATURES = INTERACTION_PLAYER_FEATURES + INTERACTION_FRAME_FEATURES


def expand_to_frames(players: pd.DataFrame, frames: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Create one row per (player, output frame).

    If ``frames`` (with ``FRAME_KEYS``) is given, exactly those rows are produced
    (in that order); otherwise frames ``1..num_frames_output`` are generated.
    """
    if frames is None:
        reps = players["num_frames_output"].astype(int).to_numpy()
        rows = players.loc[players.index.repeat(reps)].reset_index(drop=True)
        rows["frame_id"] = np.concatenate([np.arange(1, r + 1) for r in reps]).astype(np.int16)
    else:
        rows = frames[FRAME_KEYS].merge(players, on=PLAYER_KEYS, how="left")
    t = rows["frame_id"].to_numpy() * DT
    rows["t"] = t
    rows["t_frac"] = rows["frame_id"] / rows["num_frames_output"]
    rows["frames_left"] = rows["num_frames_output"] - rows["frame_id"]
    rows["cv_dx"] = rows["vx"] * t
    rows["cv_dy"] = rows["vy"] * t
    rows["ball_dx_lin"] = rows["dx_ball"] * np.minimum(rows["t_frac"], 1.0)
    rows["ball_dy_lin"] = rows["dy_ball"] * np.minimum(rows["t_frac"], 1.0)
    if "tr_dx" in rows:
        # where the targeted receiver would be (on a straight line to the ball), relative to this player's start
        f = np.minimum(rows["t_frac"], 1.0)
        rows["tr_path_dx"] = (1 - f) * rows["tr_dx"] + f * rows["dx_ball"]
        rows["tr_path_dy"] = (1 - f) * rows["tr_dy"] + f * rows["dy_ball"]
    return rows


# --------------------------------------------------------------------------- mirror augmentation
_MIRROR_FIELD = ["y", "ball_land_y", "y_true"]
_MIRROR_ANGLE = ["dir", "o", "angle_to_ball"]
_MIRROR_NEGATE = ["vy", "vy_pos", "ay_est", "dir_change5", "dy_ball", "cv_dy", "ball_dy_lin",
                  "tr_dy", "tr_dvy", "opp_dy", "opp_dvy", "cv_miss_dy", "tr_path_dy"]


def mirror_y(rows: pd.DataFrame) -> pd.DataFrame:
    """Reflect rows across the long axis of the field (y -> 53.3 - y).

    Football is symmetric left/right, so the mirrored play is an equally valid
    example. With NGS angles (0 deg = +y, clockwise) a reflection in y maps an
    angle a to 180 - a. The transform is its own inverse.
    """
    rows = rows.copy()
    for c in _MIRROR_FIELD:
        if c in rows:
            rows[c] = FIELD_Y - rows[c]
    for c in _MIRROR_ANGLE:
        if c in rows:
            rows[c] = (180.0 - rows[c]) % 360.0
    for c in _MIRROR_NEGATE:
        if c in rows:
            rows[c] = -rows[c]
    return rows


def build_training_frame(inp: pd.DataFrame, out: pd.DataFrame, interactions: bool = False) -> pd.DataFrame:
    """Join the player table with the post-pass targets (in the normalized frame)."""
    players = build_player_table(inp, interactions=interactions)
    rows = expand_to_frames(players, frames=out)
    tx, ty = flip_xy(out["x"].to_numpy(), out["y"].to_numpy(), rows["is_left"].to_numpy())
    rows["x_true"] = tx.astype(np.float32)
    rows["y_true"] = ty.astype(np.float32)
    return rows


# --------------------------------------------------------------------------- very long flights
def clamp_long_flights(rows: pd.DataFrame, max_frames: int = 40) -> pd.DataFrame:
    """Treat flights longer than ``max_frames`` as if they lasted ``max_frames``.

    Only 2 of the 14,108 training plays stay in the air longer than 4 s (55 and
    94 frames), so nothing can be learned there and constant velocity runs off
    the field. After the clamp a player keeps the position predicted for
    ``max_frames`` until the ball arrives. All other rows are unchanged.
    """
    long = rows["num_frames_output"].to_numpy() > max_frames
    if not long.any():
        return rows
    rows = rows.copy()
    n = np.minimum(rows["num_frames_output"].to_numpy(np.float64), max_frames)
    f = np.minimum(rows["frame_id"].to_numpy(np.float64), max_frames)
    new = {"num_frames_output": n, "frame_id": f, "flight_time": n * DT, "t": f * DT, "t_frac": f / n,
           "frames_left": n - f, "req_speed": rows["dist_ball"] / (n * DT),
           "cv_dx": rows["vx"] * f * DT, "cv_dy": rows["vy"] * f * DT,
           "ball_dx_lin": rows["dx_ball"] * f / n, "ball_dy_lin": rows["dy_ball"] * f / n}
    if "tr_dx" in rows:
        new.update({"cv_miss_dx": rows["dx_ball"] - rows["vx"] * n * DT,
                    "cv_miss_dy": rows["dy_ball"] - rows["vy"] * n * DT,
                    "tr_path_dx": (1 - f / n) * rows["tr_dx"] + f / n * rows["dx_ball"],
                    "tr_path_dy": (1 - f / n) * rows["tr_dy"] + f / n * rows["dy_ball"]})
    for c, v in new.items():
        rows[c] = np.where(long, np.asarray(v), rows[c].to_numpy())
    return rows


# --------------------------------------------------------------------------- sequences for the GRU
SEQ_CHANNELS = ["dx", "dy", "vx", "vy", "o_sin", "o_cos", "ball_dx", "ball_dy",
                "tr_dx", "tr_dy", "tr_vx", "tr_vy", "opp_dx", "opp_dy", "opp_vx", "opp_vy", "valid"]
SEQ_MIRROR = np.array([-1.0 if c.endswith(("dy", "vy", "o_cos")) else 1.0 for c in SEQ_CHANNELS], dtype=np.float32)


def build_sequences(inp: pd.DataFrame, n_frames: int = 20) -> dict:
    """Pre-pass movement of every player to predict: the last ``n_frames`` frames before the throw.

    Channels per frame: position relative to the player's own last position,
    velocity, body orientation, vector to the landing spot, and the relative
    position and the velocity of the targeted receiver and of the nearest
    opponent (the one who is nearest at the throw, followed back in time).
    ``valid`` is 0 where a track is shorter than ``n_frames``; those frames are
    zero and come first. Returns ``keys`` (one row per player, ``PLAYER_KEYS``)
    and ``x`` with shape (players, n_frames, channels).
    """
    df = add_kinematics(normalize_direction(inp))
    codes = df.groupby(PLAYER_KEYS, sort=False, observed=True).ngroup().to_numpy()
    last_frame = df.groupby(codes)["frame_id"].transform("max").to_numpy()
    back = last_frame - df["frame_id"].to_numpy()
    keep = back < n_frames
    o = np.deg2rad(df["o"].to_numpy(np.float64))
    values = np.column_stack([df["x"], df["y"], df["vx"], df["vy"], np.sin(o), np.cos(o)]).astype(np.float32)
    tracks = np.zeros((codes.max() + 1, n_frames, 6), np.float32)
    valid = np.zeros((codes.max() + 1, n_frames), np.float32)
    tracks[codes[keep], n_frames - 1 - back[keep]] = values[keep]
    valid[codes[keep], n_frames - 1 - back[keep]] = 1.0

    info = df.drop_duplicates(PLAYER_KEYS)                    # same order as the codes
    off = info["player_side"].astype(str).to_numpy() == "Offense"
    target = info["player_role"].astype(str).to_numpy() == "Targeted Receiver"
    predict = info["player_to_predict"].to_numpy(bool)
    end = tracks[:, -1, :2]
    tr, opp = np.full(len(info), -1), np.full(len(info), -1)
    for idx in info.reset_index(drop=True).groupby(PLAY_KEYS, sort=False).indices.values():
        if target[idx].any():
            tr[idx] = idx[target[idx]][0]
        for me, other in [(idx[off[idx]], idx[~off[idx]]), (idx[~off[idx]], idx[off[idx]])]:
            if len(me) and len(other):
                d = np.linalg.norm(end[me][:, None] - end[other][None], axis=2)
                opp[me] = other[d.argmin(axis=1)]

    me = np.flatnonzero(predict)
    own, ok = tracks[me], valid[me]
    ball = info[["ball_land_x", "ball_land_y"]].to_numpy(np.float32)[me]
    parts = [own[:, :, :2] - own[:, -1:, :2], own[:, :, 2:6], ball[:, None] - own[:, :, :2]]
    for who in (tr[me], opp[me]):
        there = (ok * valid[who] * (who >= 0)[:, None])[:, :, None]
        parts += [(tracks[who][:, :, :2] - own[:, :, :2]) * there, tracks[who][:, :, 2:4] * there]
    x = np.concatenate(parts, axis=2) * ok[:, :, None]
    return {"keys": info[PLAYER_KEYS].iloc[me].reset_index(drop=True),
            "x": np.concatenate([x, ok[:, :, None]], axis=2).astype(np.float32)}
