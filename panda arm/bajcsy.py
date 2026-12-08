"""Bajcsy et al. (CoRL 2017): learn the objective's weights online from physical corrections.

The robot knows the features (path length and the task feature phi) and plans with weights theta_hat. Each
time the human pushes it one cell, it

1. takes its current plan xi_R from where the push started (the trajectory it was tracking),
2. deforms it by the push, xi_H = xi_R + mu A^-1 U_H (their Eq. 7): the push moves the current waypoint by
   one cell and the deformation fades smoothly to zero at the goal, with A the norm of the trajectory's
   finite-difference accelerations (as in their experiments),
3. updates theta_hat <- theta_hat + alpha (Phi(xi_H) - Phi(xi_R)) (their Eq. 13), and
4. replans with the new weights (their TrajOpt step; here an exact shortest path on the grid).

Their theta weights a reward to maximise; here they weight a cost to minimise, so the update has the
opposite sign: w <- w + alpha (Phi(xi_R) - Phi(xi_H)). A push away from the laptop lowers the laptop
feature of xi_H, raising the laptop weight. Weights are reset every episode (in-task learning), clipped so
the length weight stays >= `min_length_weight` and the task weight >= 0.

Deformed trajectories are continuous, so phi is interpolated multilinearly between grid points.

With several candidate features (WhichGrid), theta has one weight per feature. `mode='all'` is the 2017 update
above, which changes every weight at once. `mode='one'` follows Bajcsy, Losey, O'Malley & Dragan (HRI 2018),
"Learning from Physical Human Corrections, One Feature at a Time": it updates only the task feature whose
total changed most, |Phi_k(xi_H) - Phi_k(xi_R)|. This is a simplification: their method picks the feature that
best explains the correction under the observation model, and the length weight is left unchanged here.
"""
from __future__ import annotations

import itertools
from functools import lru_cache
from typing import Optional, Sequence

import numpy as np

from armgrid import DELTAS, ArmAction, ArmGrid, ArmObs, State


@lru_cache(maxsize=None)
def deformation_weights(n: int) -> np.ndarray:
    """A^-1 U for a unit push at the first of n waypoints, scaled so the first waypoint moves by exactly 1.

    The last waypoint (the goal) is fixed. A = K^T K, with K the finite-difference acceleration operator over
    the n - 1 free waypoints, padded with the fixed goal (and a copy of it) at the end.
    """
    m = n - 1
    if m <= 0:
        return np.zeros(max(n, 0))
    K = np.zeros((m, m))
    for i in range(m):
        for j, c in zip(range(i, i + 3), (1.0, -2.0, 1.0)):
            if j < m:
                K[i, j] = c
    A = K.T @ K
    u = np.zeros(m)
    u[0] = 1.0
    w = np.linalg.solve(A, u)
    w = np.clip(w / w[0], 0.0, None)
    return np.append(w, 0.0)


class BajcsyAgent:
    name = 'bajcsy'

    def __init__(self, env: ArmGrid, alpha: float = 0.3, theta0: Optional[Sequence[float]] = None,
                 min_length_weight: float = 0.1, mode: str = 'all'):
        if mode not in ('all', 'one'):
            raise ValueError(mode)
        self.env = env
        self.alpha = alpha
        k = len(env.feature_names)
        # (length weight, one weight per task feature): the robot's initial guess ignores every task feature
        self.theta0 = np.array((1.0,) + (0.0,) * k if theta0 is None else theta0, dtype=float)
        self.min_length_weight = min_length_weight
        self.mode = mode
        self.reset()

    def reset(self) -> None:
        self.theta = self.theta0.copy()
        self.updates = 0
        self._ctg_key: Optional[tuple] = None
        self.last_choice = ''

    # --- planning -------------------------------------------------------------------------------------------
    def cost(self, s: State) -> float:
        return self.theta[0] + float(np.dot(self.theta[1:], self.env.feature_vector(s)))

    def cost_to_go(self) -> dict:
        key = tuple(np.round(self.theta, 12))
        if key != self._ctg_key:
            self._ctg = self.env.cost_to_go(self.cost)
            self._ctg_key = key
        return self._ctg

    def plan(self, s: State) -> list[State]:
        return self.env.plan(s, self.cost, self.cost_to_go())

    def act(self, obs: ArmObs) -> ArmAction:
        best = self.env.best_actions(obs.pos, self.cost_to_go(), self.cost)
        return best[0]

    # --- learning from a correction -------------------------------------------------------------------------
    def features(self, xi: np.ndarray) -> np.ndarray:
        # Phi(xi) = (path length, sum of each task feature over the waypoints)
        length = float(np.abs(np.diff(xi, axis=0)).sum())
        task = sum(self.interpolated_features(p) for p in xi)
        return np.concatenate([[length], task])

    def interpolated_features(self, p: np.ndarray) -> np.ndarray:
        lo = np.floor(p).astype(int)
        frac = p - lo
        total = np.zeros(len(self.theta) - 1)
        for corner in itertools.product((0, 1), repeat=len(p)):
            wt = float(np.prod([f if c else 1 - f for c, f in zip(corner, frac)]))
            if wt > 0:
                total += wt * np.array(self.env.feature_vector(tuple(int(v) for v in lo + np.array(corner))))
        return total

    def deform(self, xi_r: np.ndarray, push: np.ndarray) -> np.ndarray:
        return xi_r + np.outer(deformation_weights(len(xi_r)), push)

    def update(self, origin: State, action: ArmAction) -> tuple[np.ndarray, np.ndarray]:
        xi_r = np.array(self.plan(origin), dtype=float)
        xi_h = self.deform(xi_r, np.array(DELTAS[ArmAction(action)], dtype=float))
        phi_r, phi_h = self.features(xi_r), self.features(xi_h)
        step = self.alpha * (phi_r - phi_h)
        if self.mode == 'one':
            k = 1 + int(np.argmax(np.abs(step[1:])))
            step = np.where(np.arange(len(step)) == k, step, 0.0)
        self.theta = self.theta + step
        self.theta[0] = max(self.theta[0], self.min_length_weight)
        self.theta[1:] = np.maximum(self.theta[1:], 0.0)
        self.updates += 1
        return xi_r, xi_h

    def observe_correction(self, origin: State, direction: ArmAction, distance: int, dest: State) -> None:
        # one update per pushed cell: Bajcsy's robot updates at every timestep the human applies a force
        s = origin
        while s != dest:
            self.update(s, direction)
            s = self.env.move(s, direction)
        self.last_choice = 'theta=(' + ','.join(f'{t:.2f}' for t in self.theta) + ')'
