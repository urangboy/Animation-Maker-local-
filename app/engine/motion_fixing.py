"""Animation fixing tools: Trim, Smooth, In-Place / Root Motion, Loop blend, and Foot Grounding."""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def _quat_wxyz_to_mat(q_wxyz: np.ndarray) -> np.ndarray:
    """Converts (..., 4) wxyz quaternions to (..., 3, 3) rotation matrices."""
    q_xyzw = q_wxyz[..., [1, 2, 3, 0]].astype(np.float64)
    shape = q_xyzw.shape[:-1]
    mats = Rotation.from_quat(q_xyzw.reshape(-1, 4)).as_matrix()
    return mats.reshape(shape + (3, 3))


def compute_bvh_fk(
    rotations_wxyz: np.ndarray,
    root_positions: np.ndarray,
    bvh_parents: list[int],
    bvh_offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes global positions (N, J, 3) and global rotation matrices (N, J, 3, 3)
    for the 22-joint BVH skeleton.
    """
    n_frames, n_joints, _ = rotations_wxyz.shape
    local_mats = _quat_wxyz_to_mat(rotations_wxyz)

    global_pos = np.zeros((n_frames, n_joints, 3), dtype=np.float64)
    global_rot = np.zeros((n_frames, n_joints, 3, 3), dtype=np.float64)

    global_pos[:, 0, :] = root_positions.astype(np.float64)
    global_rot[:, 0, :, :] = local_mats[:, 0, :, :]

    for j in range(1, n_joints):
        p = bvh_parents[j]
        offset = bvh_offsets[j].astype(np.float64)
        global_pos[:, j, :] = global_pos[:, p, :] + np.einsum("fij,j->fi", global_rot[:, p, :, :], offset)
        global_rot[:, j, :, :] = np.matmul(global_rot[:, p, :, :], local_mats[:, j, :, :])

    return global_pos, global_rot


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _smooth_gaussian_1d(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.05 or arr.shape[0] < 3:
        return arr.copy()
    radius = max(1, int(np.ceil(2.5 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()

    padded = np.pad(arr, [(radius, radius)] + [(0, 0)] * (arr.ndim - 1), mode="edge")
    out = np.zeros_like(arr, dtype=np.float64)
    for k_idx, w in enumerate(kernel):
        out += w * padded[k_idx : k_idx + arr.shape[0]]
    return out


def _slerp_pair(q0_xyzw: np.ndarray, q1_xyzw: np.ndarray, alpha: float) -> np.ndarray:
    if np.dot(q0_xyzw, q1_xyzw) < 0.0:
        q1_xyzw = -q1_xyzw
    slerp = Slerp([0.0, 1.0], Rotation.from_quat(np.vstack([q0_xyzw, q1_xyzw])))
    return slerp([float(np.clip(alpha, 0.0, 1.0))]).as_quat()[0]


def apply_motion_fixes(
    motion: Dict[str, Any],
    loop: bool = False,
    in_place: bool = False,
    foot_grounding: bool = True,
    trim_start: int = 0,
    trim_end: Optional[int] = None,
    smooth: float = 0.0,
) -> Dict[str, Any]:
    """
    Applies non-destructive animation fixing tools to a generated MoMask motion clip.
    Returns a new dictionary containing fixed rotations_wxyz, root_positions, joints_global, etc.
    """
    rots = np.asarray(motion["rotations_wxyz"], dtype=np.float64).copy()
    root_pos = np.asarray(motion["root_positions"], dtype=np.float64).copy()
    bvh_names = list(motion["bvh_names"])
    bvh_parents = [int(p) for p in motion["bvh_parents"]]
    bvh_offsets = np.asarray(motion["bvh_offsets"], dtype=np.float64)
    fps = float(motion.get("fps", 20.0))

    total_frames = rots.shape[0]
    t_start = max(0, min(int(trim_start), max(0, total_frames - 4)))
    t_end = total_frames if trim_end is None else max(t_start + 4, min(int(trim_end), total_frames))

    # 1. Trim frames
    rots = rots[t_start:t_end]
    root_pos = root_pos[t_start:t_end]
    n_frames, n_joints, _ = rots.shape

    # Normalize quaternion hemisphere continuity across time for every joint
    for j in range(n_joints):
        for f in range(1, n_frames):
            if np.dot(rots[f - 1, j], rots[f, j]) < 0.0:
                rots[f, j] = -rots[f, j]

    # 2. Temporal Smoothing
    smooth = float(np.clip(smooth, 0.0, 1.0))
    if smooth > 0.01 and n_frames >= 3:
        sigma = smooth * 2.2
        root_pos = _smooth_gaussian_1d(root_pos, sigma)
        for j in range(n_joints):
            smoothed_q = _smooth_gaussian_1d(rots[:, j, :], sigma)
            norms = np.linalg.norm(smoothed_q, axis=-1, keepdims=True)
            rots[:, j, :] = np.where(norms > 1e-8, smoothed_q / norms, rots[:, j, :])

    # 3. Center initial XZ at origin; apply In-Place vs Root Motion
    root_pos[:, 0] -= root_pos[0, 0]
    root_pos[:, 2] -= root_pos[0, 2]
    if in_place:
        root_pos[:, 0] = 0.0
        root_pos[:, 2] = 0.0

    # 4. Seamless Loop blend (meet cleanly at midpoint seam so frame[0] == frame[-1])
    if loop and n_frames >= 8:
        blend_len = min(max(4, n_frames // 5), 14)
        # Seam hip Y smoothly
        y_seam = 0.5 * (root_pos[0, 1] + root_pos[-1, 1])
        for k in range(blend_len):
            # Weight goes 1.0 at edge -> 0.0 inside interior
            w = float(_smoothstep(np.array(1.0 - k / float(blend_len))))
            root_pos[k, 1] = (1.0 - w) * root_pos[k, 1] + w * y_seam
            root_pos[n_frames - 1 - k, 1] = (1.0 - w) * root_pos[n_frames - 1 - k, 1] + w * y_seam

        # Seam rotations via SLERP to exact midpoint quaternion
        for j in range(n_joints):
            q_first_xyzw = rots[0, j, [1, 2, 3, 0]]
            q_last_xyzw = rots[-1, j, [1, 2, 3, 0]]
            q_seam_xyzw = _slerp_pair(q_last_xyzw, q_first_xyzw, 0.5)
            for k in range(blend_len):
                w = float(_smoothstep(np.array(1.0 - k / float(blend_len))))
                q_head = _slerp_pair(rots[k, j, [1, 2, 3, 0]], q_seam_xyzw, w)
                q_tail = _slerp_pair(rots[n_frames - 1 - k, j, [1, 2, 3, 0]], q_seam_xyzw, w)
                rots[k, j, :] = q_head[[3, 0, 1, 2]]
                rots[n_frames - 1 - k, j, :] = q_tail[[3, 0, 1, 2]]

    # 5. Foot Grounding on the source 22-joint skeleton
    global_pos, _ = compute_bvh_fk(rots, root_pos, bvh_parents, bvh_offsets)
    if foot_grounding:
        foot_indices = [i for i, n in enumerate(bvh_names) if n in ("LeftFoot", "LeftToe", "RightFoot", "RightToe")]
        if foot_indices:
            min_foot_y = global_pos[:, foot_indices, 1].min(axis=1)
            # Small anatomical sole thickness (~3.5 cm) so toe joint doesn't sink into grid
            sole_clearance = 0.035
            # Baseline stance height (10th percentile of lowest foot points)
            stance_floor = float(np.percentile(min_foot_y, 10))
            delta_y = np.zeros(n_frames, dtype=np.float64)

            # Pull stance frames gently onto floor if floating, and clamp any sinking below floor
            global_shift = sole_clearance - stance_floor
            # Only apply full global pull when stance is floating; avoid pulling jump poses down
            for f in range(n_frames):
                if min_foot_y[f] < sole_clearance:
                    delta_y[f] = sole_clearance - min_foot_y[f]
                elif global_shift < 0 and (min_foot_y[f] - stance_floor) < 0.14:
                    # Smooth falloff near stance
                    weight = 1.0 - (min_foot_y[f] - stance_floor) / 0.14
                    delta_y[f] = global_shift * weight

            delta_y = _smooth_gaussian_1d(delta_y, 1.2)
            # Strictly prevent sinking after smoothing
            post_min = min_foot_y + delta_y
            sink_fix = np.maximum(0.0, sole_clearance - post_min)
            root_pos[:, 1] += delta_y + sink_fix
            global_pos, _ = compute_bvh_fk(rots, root_pos, bvh_parents, bvh_offsets)

    # Renormalize all quaternions
    norms = np.linalg.norm(rots, axis=-1, keepdims=True)
    rots = np.where(norms > 1e-8, rots / norms, np.array([1.0, 0.0, 0.0, 0.0]))

    return {
        "prompt": motion.get("prompt", ""),
        "seed": int(motion.get("seed", 0)),
        "variation_index": int(motion.get("variation_index", 0)),
        "fps": fps,
        "frame_count": int(n_frames),
        "duration": float(n_frames / fps),
        "bvh_names": bvh_names,
        "bvh_parents": bvh_parents,
        "bvh_offsets": bvh_offsets.astype(np.float32),
        "rotations_wxyz": rots.astype(np.float32),
        "root_positions": root_pos.astype(np.float32),
        "joints_global": global_pos.astype(np.float32),
        "settings": {
            "loop": bool(loop),
            "in_place": bool(in_place),
            "foot_grounding": bool(foot_grounding),
            "trim_start": int(t_start),
            "trim_end": int(t_end),
            "smooth": float(smooth),
        },
    }
