"""Baseline models for post-pass player trajectory prediction.

Every model follows the same small interface::

    model.fit(train_rows)            # rows from data.expand_to_frames / build_training_frame
    x_pred, y_pred = model.predict(rows)

Predictions are made in the normalized frame (offense moving right) and are
clipped to the field. Physics baselines need no training; the fitted
baselines learn a handful of parameters (or a residual model) from data.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, FIELD_X, FIELD_Y, INTERACTION_FEATURES, PLAYER_KEYS, clamp_long_flights, mirror_y

Pred = Tuple[np.ndarray, np.ndarray]


def _clip(x, y) -> Pred:
    return np.clip(np.asarray(x, dtype=np.float64), 0, FIELD_X), np.clip(np.asarray(y, dtype=np.float64), 0, FIELD_Y)


class BaselineModel:
    name = "base"
    trainable = False

    def fit(self, rows: pd.DataFrame) -> "BaselineModel":
        return self

    def predict(self, rows: pd.DataFrame) -> Pred:  # pragma: no cover - abstract
        raise NotImplementedError

    def __repr__(self):
        return f"{self.__class__.__name__}()"


# --------------------------------------------------------------------------- physics baselines
class LastPosition(BaselineModel):
    """B0: the player freezes at the position of the last pre-pass frame."""
    name = "Last position"

    def predict(self, rows):
        return _clip(rows["x"], rows["y"])


class ConstantVelocity(BaselineModel):
    """B1: the player keeps the speed and direction measured at the pass."""
    name = "Constant velocity"

    def predict(self, rows):
        return _clip(rows["x"] + rows["cv_dx"], rows["y"] + rows["cv_dy"])


class ConstantAcceleration(BaselineModel):
    """B2: constant acceleration, using the acceleration vector estimated from
    the change in velocity over the last frames (capped at ``max_speed``)."""
    name = "Constant acceleration"

    def __init__(self, max_speed: float = 11.0):
        self.max_speed = max_speed

    def predict(self, rows):
        t = rows["t"].to_numpy()
        vx0, vy0 = rows["vx"].to_numpy(), rows["vy"].to_numpy()
        ax, ay = rows["ax_est"].to_numpy(), rows["ay_est"].to_numpy()
        dx = vx0 * t + 0.5 * ax * t ** 2
        dy = vy0 * t + 0.5 * ay * t ** 2
        # do not allow the implied average speed to exceed a human limit
        avg = np.hypot(dx, dy) / np.maximum(t, 1e-6)
        scale = np.minimum(1.0, self.max_speed / np.maximum(avg, 1e-6))
        return _clip(rows["x"] + dx * scale, rows["y"] + dy * scale)


class DampedVelocity(BaselineModel):
    """B3: velocity decays exponentially, v(t) = v0 * exp(-k t).

    Displacement = v0 * (1 - exp(-k t)) / k. The single parameter ``k`` is
    fitted on the training rows by grid search.
    """
    name = "Damped velocity"
    trainable = True

    def __init__(self, k: Optional[float] = None, grid=np.linspace(0.0, 1.5, 61)):
        self.k = k
        self.grid = grid

    @staticmethod
    def _factor(t, k):
        return t if k < 1e-9 else (1 - np.exp(-k * t)) / k

    def fit(self, rows):
        t = rows["t"].to_numpy()
        ex = (rows["x_true"] - rows["x"]).to_numpy()
        ey = (rows["y_true"] - rows["y"]).to_numpy()
        vx, vy = rows["vx"].to_numpy(), rows["vy"].to_numpy()
        best = min(self.grid, key=lambda k: np.mean((ex - vx * self._factor(t, k)) ** 2 + (ey - vy * self._factor(t, k)) ** 2))
        self.k = float(best)
        return self

    def predict(self, rows):
        f = self._factor(rows["t"].to_numpy(), self.k)
        return _clip(rows["x"] + rows["vx"] * f, rows["y"] + rows["vy"] * f)

    def __repr__(self):
        return f"DampedVelocity(k={self.k})"


class StraightToBall(BaselineModel):
    """B4: every player runs in a straight line and reaches the ball landing
    spot exactly when the ball arrives."""
    name = "Straight to ball"

    def predict(self, rows):
        return _clip(rows["x"] + rows["ball_dx_lin"], rows["y"] + rows["ball_dy_lin"])


class RolePhysicsBlend(BaselineModel):
    """B5: per-role blend of damped velocity and straight-to-ball motion.

    For each player role r and flight-progress bin b a weight w[r, b] is
    fitted by least squares:  disp = (1 - w) * damped + w * to_ball.
    Captures, e.g., that targeted receivers bend towards the ball while other
    route runners mostly keep running.
    """
    name = "Role-aware physics blend"
    trainable = True

    def __init__(self, n_bins: int = 5):
        self.n_bins = n_bins
        self.damped = DampedVelocity()
        self.w = {}

    def _parts(self, rows):
        f = DampedVelocity._factor(rows["t"].to_numpy(), self.damped.k)
        dvx, dvy = rows["vx"].to_numpy() * f, rows["vy"].to_numpy() * f
        bx, by = rows["ball_dx_lin"].to_numpy(), rows["ball_dy_lin"].to_numpy()
        bins = np.minimum((rows["t_frac"].to_numpy() * self.n_bins).astype(int), self.n_bins - 1)
        return dvx, dvy, bx, by, bins

    def fit(self, rows):
        self.damped.fit(rows)
        dvx, dvy, bx, by, bins = self._parts(rows)
        ex = rows["x_true"].to_numpy() - rows["x"].to_numpy()
        ey = rows["y_true"].to_numpy() - rows["y"].to_numpy()
        role = rows["role_id"].to_numpy()
        for r in np.unique(role):
            for b in range(self.n_bins):
                m = (role == r) & (bins == b)
                if m.sum() < 50:
                    self.w[(r, b)] = 0.0
                    continue
                # minimise |e - d - w (bl - d)|^2  ->  closed form
                ux, uy = bx[m] - dvx[m], by[m] - dvy[m]
                rx, ry = ex[m] - dvx[m], ey[m] - dvy[m]
                w = (ux @ rx + uy @ ry) / max(ux @ ux + uy @ uy, 1e-9)
                self.w[(r, b)] = float(np.clip(w, 0.0, 1.0))
        return self

    def predict(self, rows):
        dvx, dvy, bx, by, bins = self._parts(rows)
        role = rows["role_id"].to_numpy()
        w = np.array([self.w.get((r, b), 0.0) for r, b in zip(role, bins)])
        return _clip(rows["x"] + (1 - w) * dvx + w * bx, rows["y"] + (1 - w) * dvy + w * by)


# --------------------------------------------------------------------------- learned residual baselines
class _ResidualModel(BaselineModel):
    """Learns the correction on top of constant velocity:
    x = x0 + vx t + f_x(features),  y = y0 + vy t + f_y(features)."""
    trainable = True
    features = FEATURES

    def _make(self):  # pragma: no cover - abstract
        raise NotImplementedError

    def _X(self, rows):
        return rows[self.features].astype(np.float32).fillna(0.0).to_numpy()

    def fit(self, rows):
        X = self._X(rows)
        rx = (rows["x_true"] - rows["x"] - rows["cv_dx"]).to_numpy()
        ry = (rows["y_true"] - rows["y"] - rows["cv_dy"]).to_numpy()
        self.mx, self.my = self._make().fit(X, rx), self._make().fit(X, ry)
        return self

    def predict(self, rows):
        X = self._X(rows)
        return _clip(rows["x"] + rows["cv_dx"] + self.mx.predict(X), rows["y"] + rows["cv_dy"] + self.my.predict(X))


class RidgeResidual(_ResidualModel):
    """B6: linear (ridge) regression on the residual. Each feature is also
    multiplied by t so the correction can grow with time."""
    name = "Ridge residual"

    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha

    def _X(self, rows):
        X = super()._X(rows)
        t = rows["t"].to_numpy(np.float32)[:, None]
        return np.hstack([X, X * t])

    def _make(self):
        return make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))


class GBDTResidual(_ResidualModel):
    """B7: histogram gradient boosting on the residual (scikit-learn)."""
    name = "GBDT residual"

    def __init__(self, max_iter: int = 300, learning_rate: float = 0.1, max_leaf_nodes: int = 63,
                 random_state: int = 42):
        self.params = dict(max_iter=max_iter, learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes,
                           min_samples_leaf=40, l2_regularization=1.0, random_state=random_state,
                           early_stopping=False)

    def _make(self):
        return HistGradientBoostingRegressor(**self.params)


ALL_BASELINES = [LastPosition, ConstantVelocity, ConstantAcceleration, DampedVelocity, StraightToBall,
                 RolePhysicsBlend, RidgeResidual, GBDTResidual]


# --------------------------------------------------------------------------- Assignment 2 models
class GBDTPlus(GBDTResidual):
    """The Assignment 1 GBDT with two optional additions.

    * ``interactions``: use the features about the other players (the rows must
      be built with ``interactions=True``).
    * ``mirror``: train on every play and its mirror image, and average the
      predictions of the original and the mirrored view.

    With both switched off this is exactly the B7 baseline, which makes the
    ablation in Assignment 2 a fair comparison.
    """
    name = "GBDT+"

    def __init__(self, interactions: bool = True, mirror: bool = True, **params):
        super().__init__(**params)
        self.mirror = mirror
        self.features = FEATURES + (INTERACTION_FEATURES if interactions else [])

    def fit(self, rows):
        if self.mirror:
            cols = self.features + ["x_true", "y_true"]
            rows = pd.concat([rows[cols], mirror_y(rows[cols])], ignore_index=True)
        return super().fit(rows)

    def predict(self, rows):
        px, py = super().predict(rows)
        if self.mirror:
            mx, my = super().predict(mirror_y(rows[self.features]))
            px, py = (px + mx) / 2, (py + FIELD_Y - my) / 2
        return px, py


class LGBMVelocity(BaselineModel):
    """LightGBM that corrects the average velocity instead of the position.

        x(t) = x0 + t * (vx + g_x(features)),   y(t) = y0 + t * (vy + g_y(features))

    The target is the constant-velocity residual divided by t, and every row is
    weighted by t^2, so the squared error being minimised is still the squared
    position error. The division makes frames of short and long flights
    comparable for the trees. Interaction features and mirroring as in GBDTPlus.
    ``max_frames`` clamps very long flights (None switches it off).
    """
    name = "LightGBM velocity"
    trainable = True
    features = FEATURES + INTERACTION_FEATURES

    def __init__(self, n_estimators: int = 800, max_frames: Optional[int] = 40, random_state: int = 42, **params):
        self.n_estimators = n_estimators
        self.max_frames = max_frames
        self.params = {**dict(objective="l2", learning_rate=0.05, num_leaves=63, min_data_in_leaf=2000, lambda_l2=1.0,
                              feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, seed=random_state,
                              deterministic=True, force_row_wise=True, verbosity=-1), **params}

    def _X(self, rows):
        return rows[self.features].to_numpy(np.float32)

    def fit(self, rows):
        import lightgbm as lgb
        rows = rows[self.features + ["x_true", "y_true"]]
        if self.max_frames:
            rows = clamp_long_flights(rows[rows["frame_id"] <= self.max_frames], self.max_frames)
        rows = pd.concat([rows, mirror_y(rows)], ignore_index=True)
        X, t = self._X(rows), rows["t"].to_numpy(np.float64)
        self.models = []
        for c in "xy":
            target = (rows[f"{c}_true"] - rows[c] - rows[f"cv_d{c}"]).to_numpy(np.float64) / t
            self.models.append(lgb.train(self.params, lgb.Dataset(X, target, weight=t ** 2), self.n_estimators))
        return self

    def predict(self, rows, num_iteration: Optional[int] = None):
        rows = rows[self.features]
        if self.max_frames:
            rows = clamp_long_flights(rows, self.max_frames)
        X, Xm, t = self._X(rows), self._X(mirror_y(rows)), rows["t"].to_numpy(np.float64)
        gx, gy = (m.predict(X, num_iteration=num_iteration) for m in self.models)
        mx, my = (m.predict(Xm, num_iteration=num_iteration) for m in self.models)
        return _clip(rows["x"] + rows["cv_dx"] + t * (gx + mx) / 2, rows["y"] + rows["cv_dy"] + t * (gy - my) / 2)


# --------------------------------------------------------------------------- path smoothing
def smooth_paths(rows: pd.DataFrame, x_pred, y_pred, lam: float) -> Pred:
    """Smooth the predicted path of every player over time.

    With r the predicted deviation from constant velocity, we solve

        min_z  sum_t (z_t - r_t)^2 + lam * sum_t (z_{t+1} - 2 z_t + z_{t-1})^2

    (a Whittaker smoother). The penalty is on the second difference, i.e. on
    sudden changes of velocity. The two frames before the first prediction are
    fixed to z = 0, so the path leaves the last known position with the last
    known velocity. ``rows`` must hold complete paths (frames 1..n).
    """
    order = np.lexsort([rows["frame_id"].to_numpy()] + [rows[k].to_numpy() for k in PLAYER_KEYS[::-1]])
    keys = rows[PLAYER_KEYS].to_numpy()[order]
    starts = np.flatnonzero(np.r_[True, (keys[1:] != keys[:-1]).any(axis=1)])
    lengths = np.diff(np.r_[starts, len(order)])
    base = np.column_stack([rows["x"] + rows["cv_dx"], rows["y"] + rows["cv_dy"]]).astype(np.float64)
    r = (np.column_stack([x_pred, y_pred]) - base)[order]
    z = np.empty_like(r)
    for n in np.unique(lengths):
        idx = starts[lengths == n][:, None] + np.arange(n)
        D2 = np.diff(np.eye(n + 2), n=2, axis=0)[:, 2:]      # columns of the two fixed frames dropped (z = 0)
        S = np.linalg.inv(np.eye(n) + lam * D2.T @ D2)
        z[idx] = np.einsum("ij,pjc->pic", S, r[idx])
    out = np.empty_like(z)
    out[order] = z
    return _clip(base[:, 0] + out[:, 0], base[:, 1] + out[:, 1])
