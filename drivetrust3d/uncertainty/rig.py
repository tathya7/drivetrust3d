"""Camera level: orientation error of each view against the true rig, from one moment's images.

Within one moment a driving stack knows its cameras' relative poses from calibration, so it never
needs the backbone's poses there. Comparing the two is still the cheapest pose check there is: a
view the backbone places facing the wrong way is one it misread, and over time (ego-motion,
mapping without odometry) the poses are what the stack would use.

The predicted frame is arbitrary (for VGGT, the first camera's), so the clip is first rotated onto
the true rig. That rotation is fitted robustly: each view proposes the rotation that makes it
exact, the proposal that most views agree with (within INLIER_DEG) wins, and it is refined over
those views. A minority of misread views then cannot inflate the others' errors.

The backbones place the principal point at the centre of their input, while real cameras have it
elsewhere (Waymo's side cameras, about 200 px above the centre of their 886 px tall images). A
perfect model that assumes a centred principal point still tilts its camera by atan(offset /
focal) to see the same pixels; principal_point_rotation removes that tilt (2-3 degrees on
nuScenes, 5.5 on Waymo's side cameras) so it is not counted as an error.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

INLIER_DEG = 10.0  # views within this of a proposed alignment count as agreeing with it


def rotation_angle(R: np.ndarray) -> np.ndarray:
    """Angle in degrees of rotation matrices (..., 3, 3)."""
    cos = (np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def nearest_rotation(M: np.ndarray) -> np.ndarray:
    """The rotation closest to M in Frobenius norm (projection onto SO(3))."""
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation taking direction a to direction b."""
    a = np.asarray(a, dtype=np.float64) / np.linalg.norm(a)
    b = np.asarray(b, dtype=np.float64) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -1.0 + 1e-12:  # opposite: half-turn about any axis perpendicular to a
        axis = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + c)


def principal_point_rotation(K_pred: np.ndarray, K_true: np.ndarray) -> np.ndarray:
    """cam_true_from_cam_pred for a model that is right except for where it puts the principal point.

    Both intrinsics are for the backbone's input. The pixel the model treats as its optical axis
    (its principal point) looks along K_true^-1 [u, v, 1] in the true camera.
    """
    c = np.array([K_pred[0, 2], K_pred[1, 2], 1.0])
    return rotation_between([0.0, 0.0, 1.0], np.linalg.solve(K_true, c))


def view_rotation_errors(R_pred: np.ndarray, R_true: np.ndarray,
                         inlier_deg: float = INLIER_DEG) -> np.ndarray:
    """Per view, degrees between its predicted and true orientation after aligning the clip.

    R_pred: (S, 3, 3) world_from_cam rotations in the backbone's frame (after any
    principal_point_rotation). R_true: (S, 3, 3) world_from_cam rotations in any common frame.
    Views of one moment only: across moments the rig moves, and that motion is what is unknown.
    If no two views agree, all of them are used for the alignment.
    """
    R_pred, R_true = np.asarray(R_pred, dtype=np.float64), np.asarray(R_true, dtype=np.float64)

    def errors(A):
        return rotation_angle(np.swapaxes(A @ R_pred, -1, -2) @ R_true)

    best_key, inliers = None, None
    for k in range(len(R_pred)):
        err = errors(R_true[k] @ R_pred[k].T)
        key = (int((err < inlier_deg).sum()), -float(np.median(err)))
        if best_key is None or key > best_key:
            best_key, inliers = key, err < inlier_deg
    if inliers.sum() < 2:
        inliers = np.ones(len(R_pred), dtype=bool)
    A = nearest_rotation(np.einsum("nij,nkj->ik", R_true[inliers], R_pred[inliers]))
    return errors(A)


def rig_rotation_errors(cam_from_world_pred: np.ndarray, cam_to_world_true: np.ndarray,
                        K_pred: Sequence[np.ndarray], K_true: Sequence[np.ndarray],
                        steps: Sequence[int]) -> np.ndarray:
    """view_rotation_errors per moment of a clip, with the principal-point tilt removed.

    cam_from_world_pred: (S, 4, 4) as the backbones return it. cam_to_world_true: (S, 4, 4) from
    the dataset (ego pose times extrinsics). K_pred, K_true: intrinsics for the backbone's input.
    """
    R_pred = np.linalg.inv(np.asarray(cam_from_world_pred, dtype=np.float64))[:, :3, :3]
    R_true = np.asarray(cam_to_world_true, dtype=np.float64)[:, :3, :3]
    tilt = np.stack([principal_point_rotation(kp, kt) for kp, kt in zip(K_pred, K_true)])
    R_pred = R_pred @ np.swapaxes(tilt, -1, -2)  # world_from_true-like camera: undo the tilt
    steps = np.asarray(steps)
    out = np.empty(len(steps))
    for s in np.unique(steps):
        m = steps == s
        out[m] = view_rotation_errors(R_pred[m], R_true[m])
    return out
