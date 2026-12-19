"""Rigid registration of one LiDAR sweep to another (point-to-plane ICP).

Needed on nuScenes, whose ego poses have no height (z is 0 throughout) and only approximate
roll and pitch: a sweep from 10 m away on a slope sits tens of centimetres off, which near the
horizon puts ground returns on pixels whose true depth is much farther. Registering each
neighbouring sweep to the current one before accumulating removes this.

Point-to-plane ICP with Cauchy-weighted residuals and a small damping term, so directions the
scene does not constrain (along a straight corridor, for example) stay where the poses put them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CAUCHY_SCALE = 0.1  # metres
MAX_DISTANCES = (1.0, 0.5, 0.3, 0.2)  # correspondence gates, coarse to fine
ITERS_PER_GATE = 5
DAMPING = 1e-2  # relative to the normal matrix's mean diagonal


@dataclass
class Registration:
    transform: np.ndarray  # (4, 4) applied to the source points
    inliers: int
    rms: float  # point-to-plane residual of inliers, metres


def estimate_normals(points: np.ndarray, k: int = 10):
    """(N, 3) unit normals and (N,) planarity in [0, 1] from k nearest neighbours."""
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    _, idx = tree.query(points, k=k)
    nb = points[idx] - points[idx].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb) / k
    evals, evecs = np.linalg.eigh(cov)  # ascending
    normals = evecs[:, :, 0]
    planarity = (evals[:, 1] - evals[:, 0]) / np.maximum(evals[:, 2], 1e-12)
    return normals, planarity, tree


def _rotation(omega: np.ndarray) -> np.ndarray:
    theta = np.linalg.norm(omega)
    if theta < 1e-12:
        return np.eye(3)
    k = omega / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * K @ K


def icp_point_to_plane(source: np.ndarray, target: np.ndarray, min_planarity: float = 0.3) -> Registration:
    """Transform taking source points onto the target's surfaces (both already roughly aligned)."""
    normals, planarity, tree = estimate_normals(target)
    T = np.eye(4)
    inliers, rms = 0, float("nan")
    for gate in MAX_DISTANCES:
        for _ in range(ITERS_PER_GATE):
            p = source @ T[:3, :3].T + T[:3, 3]
            dist, j = tree.query(p, distance_upper_bound=gate)
            ok = np.isfinite(dist)
            ok[ok] &= planarity[j[ok]] >= min_planarity
            if ok.sum() < 100:
                return Registration(T, int(ok.sum()), rms)
            p, q, n = p[ok], target[j[ok]], normals[j[ok]]
            r = np.einsum("ij,ij->i", p - q, n)
            w = 1.0 / (1.0 + (r / CAUCHY_SCALE) ** 2)
            A = np.hstack([np.cross(p, n), n])
            H = (A * w[:, None]).T @ A
            H += DAMPING * np.trace(H) / 6 * np.eye(6)
            x = np.linalg.solve(H, -(A * w[:, None]).T @ r)
            step = np.eye(4)
            step[:3, :3] = _rotation(x[:3])
            step[:3, 3] = x[3:]
            T = step @ T
            inliers, rms = int(ok.sum()), float(np.sqrt(np.average(r**2, weights=w)))
            if np.linalg.norm(x) < 1e-6:
                break
    return Registration(T, inliers, rms)
