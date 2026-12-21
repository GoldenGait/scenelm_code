"""Pose-aware similarity alignment of overlapping depth windows."""

from typing import Tuple

import numpy as np


def _frobenius_mean_rotation(rotations: np.ndarray) -> np.ndarray:
    """Closed-form Frobenius-best mean of a stack of rotation matrices.

    Given ``rotations`` of shape (N, 3, 3), returns the rotation R minimising
    ``sum_i ||R - R_i||_F^2`` on SO(3). The det-flip guard keeps the result a
    proper rotation when the SVD lands in the reflection half-space.
    """
    M = rotations.sum(axis=0)
    U, _, Vt = np.linalg.svd(M)
    S = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        S[2, 2] = -1.0
    return U @ S @ Vt


def estimate_world_similarity(
    T_w2c_src: list[np.ndarray],
    T_w2c_dst: list[np.ndarray],
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Estimate Sim(3) ``p_dst = s * R @ p_src + t`` from full camera poses.

    Each overlap frame contributes *both* a camera center (3 numbers) and a
    camera orientation (9 numbers) to the fit. We exploit the orientations to
    constrain R independently of centers, because camera-center-only Umeyama
    fails on near-collinear motion: forward-walking video puts every center on
    a line, leaving rotation about that line unobservable. With orientations,
    each overlap frame *alone* gives a full estimate of R via
    ``R = R_w2c_dst[i].T @ R_w2c_src[i]`` (derivable from
    :func:`apply_similarity_to_w2c`). We Frobenius-average those R estimates,
    then solve scale and t in closed form from camera centers with R held
    fixed.

    Args:
        T_w2c_src: list of (3,4) or (4,4) world->camera matrices in source world.
        T_w2c_dst: same overlap frames in destination world.

    Returns:
        (scale, R (3x3), t (3,)) such that ``p_dst = scale * R @ p_src + t``.
    """
    if len(T_w2c_src) != len(T_w2c_dst):
        raise ValueError(f"Pose-list length mismatch: {len(T_w2c_src)} vs {len(T_w2c_dst)}.")
    n = len(T_w2c_src)
    if n < 2:
        raise ValueError("Need at least 2 overlap frames for Sim(3) estimation.")

    R_w2c_src = np.stack([np.asarray(T)[:3, :3] for T in T_w2c_src])
    R_w2c_dst = np.stack([np.asarray(T)[:3, :3] for T in T_w2c_dst])
    R_estimates = np.einsum("nij,njk->nik", R_w2c_dst.transpose(0, 2, 1), R_w2c_src)
    R = _frobenius_mean_rotation(R_estimates)

    centers_src = np.stack([camera_center(np.asarray(T)) for T in T_w2c_src])
    centers_dst = np.stack([camera_center(np.asarray(T)) for T in T_w2c_dst])
    rotated_src = centers_src @ R.T  # equivalent to (R @ centers_src.T).T

    mu_y = rotated_src.mean(axis=0)
    mu_z = centers_dst.mean(axis=0)
    y_c = rotated_src - mu_y
    z_c = centers_dst - mu_z
    denom = float((y_c * y_c).sum())
    if denom < 1e-12:
        scale = 1.0
    else:
        scale = float((y_c * z_c).sum() / denom)
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0
    t = mu_z - scale * mu_y
    return scale, R, t


def apply_similarity_to_w2c(
    T_w2c: np.ndarray,
    scale: float,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Apply a Sim(3) world-to-world transform to a world->camera matrix.

    Given ``p_dst = scale * R @ p_src + t`` (the world mapping), returns a new
    T_w2c that maps ``p_dst`` directly into the same camera frame, with depths
    scaled by ``scale``.

    Camera center in dst world:  c_dst = scale * R @ c_src + t
    Camera rotation in dst world: R_c2w_dst = R @ R_c2w_src
    """
    T_c2w_src = np.linalg.inv(T_w2c)
    R_c2w_src = T_c2w_src[:3, :3]
    c_src = T_c2w_src[:3, 3]

    R_c2w_dst = R @ R_c2w_src
    c_dst = scale * (R @ c_src) + t

    T_c2w_dst = np.eye(4)
    T_c2w_dst[:3, :3] = R_c2w_dst
    T_c2w_dst[:3, 3] = c_dst
    return np.linalg.inv(T_c2w_dst)


def camera_center(T_w2c: np.ndarray) -> np.ndarray:
    """Return camera center (translation of T_c2w) in world coords."""
    T_c2w = np.linalg.inv(T_w2c)
    return T_c2w[:3, 3]
