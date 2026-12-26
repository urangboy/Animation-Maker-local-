"""Mesh2Motion-style pure-local Humanoid Auto-Rigger for unrigged GLB characters."""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pygltflib

CANONICAL_22_BONES = [
    ("Hips", -1),
    ("Spine", 0),
    ("Spine1", 1),
    ("Spine2", 2),
    ("Neck", 3),
    ("Head", 4),
    ("LeftShoulder", 3),
    ("LeftArm", 6),
    ("LeftForeArm", 7),
    ("LeftHand", 8),
    ("RightShoulder", 3),
    ("RightArm", 10),
    ("RightForeArm", 11),
    ("RightHand", 12),
    ("LeftUpLeg", 0),
    ("LeftLeg", 14),
    ("LeftFoot", 15),
    ("LeftToe", 16),
    ("RightUpLeg", 0),
    ("RightLeg", 18),
    ("RightFoot", 19),
    ("RightToe", 20),
]


def _quat_xyzw_to_mat4(q: List[float]) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(4, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    m = np.eye(4, dtype=np.float64)
    m[0, 0] = 1 - 2 * (y * y + z * z)
    m[0, 1] = 2 * (x * y - z * w)
    m[0, 2] = 2 * (x * z + y * w)
    m[1, 0] = 2 * (x * y + z * w)
    m[1, 1] = 1 - 2 * (x * x + z * z)
    m[1, 2] = 2 * (y * z - x * w)
    m[2, 0] = 2 * (x * z - y * w)
    m[2, 1] = 2 * (y * z + x * w)
    m[2, 2] = 1 - 2 * (x * x + y * y)
    return m


def _node_local_matrix(node: pygltflib.Node) -> np.ndarray:
    if node.matrix is not None and len(node.matrix) == 16:
        return np.array(node.matrix, dtype=np.float64).reshape(4, 4).T
    t = np.array(node.translation if node.translation is not None else [0.0, 0.0, 0.0], dtype=np.float64)
    r = _quat_xyzw_to_mat4(node.rotation if node.rotation is not None else [0.0, 0.0, 0.0, 1.0])
    s = np.array(node.scale if node.scale is not None else [1.0, 1.0, 1.0], dtype=np.float64)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = r[:3, :3] * s[None, :]
    mat[:3, 3] = t
    return mat


def compute_node_world_matrices(gltf: pygltflib.GLTF2) -> Tuple[List[int], List[np.ndarray]]:
    n_nodes = len(gltf.nodes)
    parents = [-1] * n_nodes
    for idx, node in enumerate(gltf.nodes):
        for ch in node.children or []:
            if 0 <= ch < n_nodes:
                parents[ch] = idx

    worlds: List[Optional[np.ndarray]] = [None] * n_nodes

    def _resolve(i: int) -> np.ndarray:
        if worlds[i] is not None:
            return worlds[i]  # type: ignore[return-value]
        local = _node_local_matrix(gltf.nodes[i])
        p = parents[i]
        world = _resolve(p) @ local if p >= 0 else local
        worlds[i] = world
        return world

    for i in range(n_nodes):
        _resolve(i)

    return parents, [w if w is not None else np.eye(4, dtype=np.float64) for w in worlds]


_COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def read_accessor_array(gltf: pygltflib.GLTF2, blob: bytes, accessor_idx: int) -> np.ndarray:
    acc = gltf.accessors[accessor_idx]
    n_comp = _TYPE_COUNT[acc.type]
    dtype = np.dtype(_COMPONENT_DTYPE[acc.componentType])
    if acc.bufferView is None:
        shape = (acc.count, n_comp) if n_comp > 1 else (acc.count,)
        return np.zeros(shape, dtype=dtype)

    bv = gltf.bufferViews[acc.bufferView]
    bv_offset = bv.byteOffset or 0
    acc_offset = acc.byteOffset or 0
    start = bv_offset + acc_offset
    elem_bytes = dtype.itemsize * n_comp
    stride = bv.byteStride or elem_bytes

    if stride == elem_bytes:
        arr = np.frombuffer(blob, dtype=dtype, count=acc.count * n_comp, offset=start)
        if n_comp > 1:
            arr = arr.reshape(acc.count, n_comp)
        return arr.copy()

    out = np.zeros((acc.count, n_comp), dtype=dtype)
    for row in range(acc.count):
        off = start + row * stride
        out[row] = np.frombuffer(blob, dtype=dtype, count=n_comp, offset=off)
    return out if n_comp > 1 else out.reshape(-1)


def _count_x_clusters(xs: np.ndarray, gap_thresh: float) -> int:
    if len(xs) < 4:
        return 0
    s = np.sort(xs)
    diffs = np.diff(s)
    return int(1 + np.sum(diffs > gap_thresh))


def _check_humanoid_geometry(all_verts: np.ndarray) -> Tuple[bool, str]:
    if len(all_verts) < 12:
        return False, "This model has too few vertices to auto-rig."

    mins = all_verts.min(axis=0)
    maxs = all_verts.max(axis=0)
    ext = maxs - mins
    width, height, depth = float(ext[0]), float(ext[1]), float(ext[2])

    if height < 1e-4:
        return False, "This model appears flat or empty (zero height)."

    # Quadrupeds / animals are normally longer front-to-back than tall
    if depth > height * 1.05:
        return (
            False,
            "This model looks like a 4-legged creature or horizontal object (deeper than tall). "
            "Anim Maker auto-rig works only for upright 2-legged humanoid characters.",
        )

    # Extremely wide non-humanoid (e.g. wide-winged bird/airplane without human torso proportions)
    if width > height * 2.2:
        return (
            False,
            "This model looks much wider than a humanoid character (like wings or a wide prop). "
            "Anim Maker auto-rig works only for 2-legged humanoid characters.",
        )

    # Check lower leg region (15% - 35% height) for 4-legged cluster count in XZ
    y_lo = mins[1] + 0.14 * height
    y_hi = mins[1] + 0.34 * height
    leg_verts = all_verts[(all_verts[:, 1] >= y_lo) & (all_verts[:, 1] <= y_hi)]
    if len(leg_verts) >= 16:
        # Check separate clusters along Z as well as X (quadrupeds split front legs vs back legs in Z)
        z_clusters = _count_x_clusters(leg_verts[:, 2], gap_thresh=0.14 * height)
        x_clusters = _count_x_clusters(leg_verts[:, 0], gap_thresh=0.05 * height)
        if z_clusters >= 2 and x_clusters >= 2 and depth > height * 0.55:
            return (
                False,
                "This model appears to have 4 legs (front and back leg pairs detected). "
                "Anim Maker works only for 2-legged humanoid characters.",
            )

    return True, ""


def _slice_verts(verts: np.ndarray, y_center: float, half_band: float) -> np.ndarray:
    m = (verts[:, 1] >= y_center - half_band) & (verts[:, 1] <= y_center + half_band)
    return verts[m]


def _estimate_humanoid_landmarks(all_verts: np.ndarray) -> Dict[str, np.ndarray]:
    """Computes world-space positions for the 22 canonical humanoid bones from vertex geometry."""
    mins = all_verts.min(axis=0)
    maxs = all_verts.max(axis=0)
    min_y = float(mins[1])
    height = float(maxs[1] - mins[1])

    # Horizontal symmetry center from torso band
    torso_verts = _slice_verts(all_verts, min_y + 0.62 * height, 0.08 * height)
    if len(torso_verts) < 8:
        torso_verts = all_verts
    cx = float(np.median(torso_verts[:, 0]))
    cz = float(np.median(torso_verts[:, 2]))

    # Detect forward direction (+Z vs -Z) from feet vs ankles
    foot_verts = _slice_verts(all_verts, min_y + 0.03 * height, 0.03 * height)
    ankle_verts = _slice_verts(all_verts, min_y + 0.10 * height, 0.03 * height)
    fwd_sign = 1.0
    if len(foot_verts) >= 6 and len(ankle_verts) >= 6:
        z_diff = float(np.mean(foot_verts[:, 2]) - np.mean(ankle_verts[:, 2]))
        if z_diff < -0.008 * height:
            fwd_sign = -1.0

    # Find crotch height: scan up from 0.25*H to 0.60*H looking for where center gap closes
    v_crotch = 0.47
    for v in np.linspace(0.28, 0.58, 31):
        sl = _slice_verts(all_verts, min_y + v * height, 0.015 * height)
        if len(sl) < 6:
            continue
        near_center = sl[np.abs(sl[:, 0] - cx) < 0.025 * height]
        left_side = sl[sl[:, 0] > cx + 0.02 * height]
        right_side = sl[sl[:, 0] < cx - 0.02 * height]
        if len(near_center) > 0 and len(left_side) > 0 and len(right_side) > 0:
            v_crotch = float(v)
            break

    v_hips = min(0.56, v_crotch + 0.05)

    # Find shoulder height & arm reach
    # Scan upper body [0.68..0.88] for maximum horizontal span (T-pose) or shoulder widening
    v_shoulder = 0.81
    best_span = 0.0
    shoulder_cx = cx
    torso_half_w = 0.11 * height
    for v in np.linspace(0.68, 0.87, 20):
        sl = _slice_verts(all_verts, min_y + v * height, 0.018 * height)
        if len(sl) < 6:
            continue
        span = float(sl[:, 0].max() - sl[:, 0].min())
        if span > best_span:
            best_span = span
            v_shoulder = float(v)

    # Estimate torso half-width at mid-chest (just below armpits)
    chest_sl = _slice_verts(all_verts, min_y + (v_shoulder - 0.06) * height, 0.025 * height)
    if len(chest_sl) >= 8:
        inner = chest_sl[np.abs(chest_sl[:, 0] - cx) < 0.18 * height]
        if len(inner) >= 6:
            torso_half_w = max(0.08 * height, float(np.percentile(np.abs(inner[:, 0] - cx), 90)))

    # Neck height: narrowest slice between shoulder and head top
    v_neck = min(0.90, v_shoulder + 0.05)
    min_neck_w = 1e9
    for v in np.linspace(min(0.89, v_shoulder + 0.02), 0.91, 10):
        sl = _slice_verts(all_verts, min_y + v * height, 0.015 * height)
        if len(sl) < 4:
            continue
        w = float(sl[:, 0].max() - sl[:, 0].min())
        if w < min_neck_w and w < 0.25 * height:
            min_neck_w = w
            v_neck = float(v)

    v_head = min(0.95, v_neck + 0.045)

    def _slice_center(v_val: float, x_filter_sign: int = 0) -> np.ndarray:
        sl = _slice_verts(all_verts, min_y + v_val * height, 0.025 * height)
        if x_filter_sign > 0:
            sl = sl[sl[:, 0] > cx + 0.01 * height]
        elif x_filter_sign < 0:
            sl = sl[sl[:, 0] < cx - 0.01 * height]
        if len(sl) < 3:
            return np.array([cx, min_y + v_val * height, cz], dtype=np.float64)
        return np.array(
            [float(np.median(sl[:, 0])), min_y + v_val * height, float(np.median(sl[:, 2]))],
            dtype=np.float64,
        )

    hips = np.array([cx, min_y + v_hips * height, cz], dtype=np.float64)
    spine = _slice_center(v_hips + 0.25 * (v_shoulder - v_hips))
    spine1 = _slice_center(v_hips + 0.58 * (v_shoulder - v_hips))
    spine2 = _slice_center(v_hips + 0.85 * (v_shoulder - v_hips))
    neck = _slice_center(v_neck)
    head = _slice_center(v_head)

    # Legs (Left = +X, Right = -X)
    def _build_leg(side_sign: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        thigh_c = _slice_center(v_crotch - 0.03, side_sign)
        knee_c = _slice_center(0.055 + 0.5 * (v_hips - 0.055), side_sign)
        ankle_c = _slice_center(0.055, side_sign)
        # Ensure clean X separation
        default_x = cx + side_sign * 0.065 * height
        if side_sign * (thigh_c[0] - cx) < 0.025 * height:
            thigh_c[0] = default_x
        if side_sign * (knee_c[0] - cx) < 0.025 * height:
            knee_c[0] = thigh_c[0]
        if side_sign * (ankle_c[0] - cx) < 0.025 * height:
            ankle_c[0] = thigh_c[0]
        thigh_pos = np.array([thigh_c[0], min_y + (v_hips - 0.035) * height, thigh_c[2]], dtype=np.float64)
        knee_pos = np.array([knee_c[0], knee_c[1], knee_c[2] + fwd_sign * 0.008 * height], dtype=np.float64)
        ankle_pos = np.array([ankle_c[0], min_y + 0.055 * height, ankle_c[2]], dtype=np.float64)
        toe_pos = np.array(
            [ankle_c[0], min_y + 0.015 * height, ankle_c[2] + fwd_sign * 0.08 * height],
            dtype=np.float64,
        )
        return thigh_pos, knee_pos, ankle_pos, toe_pos

    l_upleg, l_leg, l_foot, l_toe = _build_leg(+1)
    r_upleg, r_leg, r_foot, r_toe = _build_leg(-1)

    # Arms (supports T-pose and A-pose automatically by tracing outer arm vertices)
    def _build_arm(side_sign: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        arm_y_min = min_y + (v_crotch + 0.04) * height
        shoulder_x = cx + side_sign * max(0.095 * height, torso_half_w * 0.85)
        arm_start_x = cx + side_sign * max(0.115 * height, torso_half_w * 1.05)

        side_arm = all_verts[
            (all_verts[:, 1] >= arm_y_min)
            & (all_verts[:, 1] <= min_y + (v_shoulder + 0.07) * height)
            & (side_sign * (all_verts[:, 0] - cx) > abs(arm_start_x - cx))
        ]

        shoulder_pos = np.array([cx + side_sign * 0.045 * height, min_y + (v_shoulder - 0.01) * height, spine2[2]], dtype=np.float64)
        if len(side_arm) >= 12:
            max_reach = float(np.percentile(side_sign * (side_arm[:, 0] - cx), 98))
            span_len = max(0.15 * height, max_reach - abs(arm_start_x - cx))

            def _arm_band(frac: float) -> np.ndarray:
                target_abs_x = abs(arm_start_x - cx) + frac * span_len
                band = side_arm[np.abs(side_sign * (side_arm[:, 0] - cx) - target_abs_x) < 0.035 * height]
                if len(band) >= 3:
                    return np.median(band, axis=0)
                return np.array(
                    [cx + side_sign * target_abs_x, min_y + v_shoulder * height, spine2[2]],
                    dtype=np.float64,
                )

            arm_pos = _arm_band(0.02)
            arm_pos[0] = arm_start_x
            forearm_pos = _arm_band(0.46)
            hand_pos = _arm_band(0.84)
        else:
            # Fallback if arms are close to torso
            arm_pos = np.array([arm_start_x, min_y + v_shoulder * height, spine2[2]], dtype=np.float64)
            forearm_pos = np.array([arm_start_x + side_sign * 0.14 * height, min_y + (v_shoulder - 0.06) * height, spine2[2]], dtype=np.float64)
            hand_pos = np.array([arm_start_x + side_sign * 0.27 * height, min_y + (v_shoulder - 0.12) * height, spine2[2]], dtype=np.float64)

        shoulder_pos = np.array(
            [
                cx + side_sign * 0.055 * height,
                0.5 * (spine2[1] + arm_pos[1]),
                0.5 * (spine2[2] + arm_pos[2]),
            ],
            dtype=np.float64,
        )
        return shoulder_pos, forearm_pos_fix(arm_pos), forearm_pos, hand_pos

    def forearm_pos_fix(p: np.ndarray) -> np.ndarray:
        return p

    l_sh, l_arm, l_fa, l_hand = _build_arm(+1)
    r_sh, r_arm, r_fa, r_hand = _build_arm(-1)

    return {
        "Hips": hips,
        "Spine": spine,
        "Spine1": spine1,
        "Spine2": spine2,
        "Neck": neck,
        "Head": head,
        "LeftShoulder": l_sh,
        "LeftArm": l_arm,
        "LeftForeArm": l_fa,
        "LeftHand": l_hand,
        "RightShoulder": r_sh,
        "RightArm": r_arm,
        "RightForeArm": r_fa,
        "RightHand": r_hand,
        "LeftUpLeg": l_upleg,
        "LeftLeg": l_leg,
        "LeftFoot": l_foot,
        "LeftToe": l_toe,
        "RightUpLeg": r_upleg,
        "RightLeg": r_leg,
        "RightFoot": r_foot,
        "RightToe": r_toe,
    }


def _point_to_segments_dist(points: np.ndarray, seg_starts: np.ndarray, seg_ends: np.ndarray) -> np.ndarray:
    """
    Computes Euclidean distance from N points (N, 3) to B bone segments (B, 3) -> (N, B).
    """
    v = seg_ends - seg_starts  # (B, 3)
    len_sq = np.sum(v * v, axis=-1)  # (B,)
    # Broadcast: (N, 1, 3) - (1, B, 3)
    w = points[:, None, :] - seg_starts[None, :, :]
    t = np.sum(w * v[None, :, :], axis=-1) / np.maximum(len_sq[None, :], 1e-10)
    t = np.clip(t, 0.0, 1.0)
    proj = seg_starts[None, :, :] + t[:, :, None] * v[None, :, :]
    diff = points[:, None, :] - proj
    return np.sqrt(np.sum(diff * diff, axis=-1))


def _compute_mesh_skin_weights(
    verts_world: np.ndarray,
    indices: Optional[np.ndarray],
    bone_positions: List[np.ndarray],
    bone_names: List[str],
    bone_parents: List[int],
    height: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mesh2Motion-inspired skinning weight solver:
    segment distance + anatomical guards (leg split, torso/arm isolation, head isolation)
    + seam-aware Laplacian boundary smoothing + normalization.
    """
    n_verts = len(verts_world)
    n_bones = len(bone_names)
    name_to_idx = {n: i for i, n in enumerate(bone_names)}

    # Build child list to get bone segment tails
    children: List[List[int]] = [[] for _ in range(n_bones)]
    for i, p in enumerate(bone_parents):
        if p >= 0:
            children[p].append(i)

    seg_starts = np.array(bone_positions, dtype=np.float64)
    seg_ends = np.zeros_like(seg_starts)
    for i in range(n_bones):
        if children[i]:
            # Prefer primary chain child (avoid shoulders pointing purely up)
            if bone_names[i] == "Hips":
                seg_ends[i] = bone_positions[name_to_idx["Spine"]]
            elif bone_names[i] == "Spine2":
                seg_ends[i] = bone_positions[name_to_idx["Neck"]]
            else:
                seg_ends[i] = np.mean([bone_positions[c] for c in children[i]], axis=0)
        else:
            p = bone_parents[i]
            if p >= 0:
                direction = bone_positions[i] - bone_positions[p]
                norm = np.linalg.norm(direction)
                seg_ends[i] = bone_positions[i] + (direction / max(norm, 1e-6)) * (0.06 * height)
            else:
                seg_ends[i] = bone_positions[i]

    dists = _point_to_segments_dist(verts_world, seg_starts, seg_ends)  # (N, 22)

    # Anatomical region guards (prevent cross-leg, arm-torso, or head-shoulder bleed)
    hips_pos = bone_positions[name_to_idx["Hips"]]
    cx = float(hips_pos[0])
    crotch_y = float(hips_pos[1]) - 0.045 * height
    neck_y = float(bone_positions[name_to_idx["Neck"]][1])
    l_sh_x = float(bone_positions[name_to_idx["LeftArm"]][0])
    r_sh_x = float(bone_positions[name_to_idx["RightArm"]][0])
    arm_y_floor = float(hips_pos[1]) + 0.02 * height

    left_leg_bones = [name_to_idx[n] for n in ("LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToe")]
    right_leg_bones = [name_to_idx[n] for n in ("RightUpLeg", "RightLeg", "RightFoot", "RightToe")]
    left_arm_bones = [name_to_idx[n] for n in ("LeftArm", "LeftForeArm", "LeftHand")]
    right_arm_bones = [name_to_idx[n] for n in ("RightArm", "RightForeArm", "RightHand")]
    torso_bones = [name_to_idx[n] for n in ("Hips", "Spine", "Spine1", "Spine2")]

    # Guard masks (modify dists IN PLACE via np.ix_)
    below_crotch = verts_world[:, 1] < crotch_y
    on_left = verts_world[:, 0] >= cx
    on_right = verts_world[:, 0] < cx

    m_l = np.where(below_crotch & on_left)[0]
    if len(m_l):
        dists[np.ix_(m_l, right_leg_bones)] += 10.0 * height
    m_r = np.where(below_crotch & on_right)[0]
    if len(m_r):
        dists[np.ix_(m_r, left_leg_bones)] += 10.0 * height

    # Lower legs shouldn't bind to Hips
    m_thigh = np.where(verts_world[:, 1] < crotch_y - 0.08 * height)[0]
    if len(m_thigh):
        dists[m_thigh, name_to_idx["Hips"]] += 10.0 * height

    # Inside torso cylinder -> discourage LeftArm/RightArm grabbing ribcage vertices
    in_torso_x = (verts_world[:, 0] > r_sh_x + 0.01 * height) & (verts_world[:, 0] < l_sh_x - 0.01 * height)
    m_torso = np.where(in_torso_x)[0]
    if len(m_torso):
        dists[np.ix_(m_torso, left_arm_bones + right_arm_bones)] += 5.0 * height

    # Above neck -> strongly prefer Neck/Head
    m_head = np.where((verts_world[:, 1] > neck_y + 0.01 * height) & in_torso_x)[0]
    if len(m_head):
        dists[np.ix_(m_head, torso_bones + left_arm_bones + right_arm_bones)] += 5.0 * height

    # Outer arms -> discourage torso bones grabbing hands/forearms
    in_left_arm = (verts_world[:, 0] > l_sh_x + 0.02 * height) & (verts_world[:, 1] > arm_y_floor)
    in_right_arm = (verts_world[:, 0] < r_sh_x - 0.02 * height) & (verts_world[:, 1] > arm_y_floor)
    m_arms = np.where(in_left_arm | in_right_arm)[0]
    if len(m_arms):
        dists[np.ix_(m_arms, torso_bones)] += 5.0 * height

    # Convert distances to soft weights across all 22 bones
    sigma = max(0.035 * height, 1e-4)
    min_d = dists.min(axis=1, keepdims=True)
    full_weights = np.exp(-((dists - min_d) ** 2) / (2.0 * sigma * sigma))
    full_weights /= np.maximum(full_weights.sum(axis=1, keepdims=True), 1e-12)

    # Seam-aware Laplacian smoothing over mesh topology so joints bend smoothly
    if indices is not None and len(indices) >= 3:
        tris = indices.reshape(-1, 3)
        # Collapse duplicate seam vertices by rounded position
        pos_keys = np.round(verts_world * 10000.0).astype(np.int64)
        _, inverse_map = np.unique(pos_keys, axis=0, return_inverse=True)
        n_unique = int(inverse_map.max()) + 1

        # Average weights per unique spatial vertex
        unique_w = np.zeros((n_unique, n_bones), dtype=np.float64)
        unique_counts = np.zeros((n_unique, 1), dtype=np.float64)
        np.add.at(unique_w, inverse_map, full_weights)
        np.add.at(unique_counts, inverse_map, 1.0)
        unique_w /= np.maximum(unique_counts, 1.0)

        # Build unique adjacency
        adj: List[set[int]] = [set() for _ in range(n_unique)]
        u_tris = inverse_map[tris]
        for a, b, c in u_tris:
            if a != b:
                adj[a].add(int(b))
                adj[b].add(int(a))
            if b != c:
                adj[b].add(int(c))
                adj[c].add(int(b))
            if a != c:
                adj[a].add(int(c))
                adj[c].add(int(a))

        for _ in range(3):
            next_w = unique_w.copy()
            for u_idx, nbrs in enumerate(adj):
                if nbrs:
                    nbr_avg = unique_w[list(nbrs)].mean(axis=0)
                    next_w[u_idx] = 0.55 * unique_w[u_idx] + 0.45 * nbr_avg
            unique_w = next_w

        full_weights = unique_w[inverse_map]

    # Top-4 bone influences per vertex, strictly normalized to 1.0
    top4_idx = np.argpartition(-full_weights, kth=3, axis=1)[:, :4]
    top4_w = np.take_along_axis(full_weights, top4_idx, axis=1)
    # Sort descending per vertex
    order = np.argsort(-top4_w, axis=1)
    top4_idx = np.take_along_axis(top4_idx, order, axis=1).astype(np.uint16)
    top4_w = np.take_along_axis(top4_w, order, axis=1).astype(np.float32)

    # Zero negligible micro-weights (< 0.01) and renormalize
    top4_w[top4_w < 0.01] = 0.0
    sums = top4_w.sum(axis=1, keepdims=True)
    bad = sums[:, 0] <= 1e-6
    top4_w[bad, 0] = 1.0
    sums[bad] = 1.0
    top4_w /= sums

    return top4_idx, top4_w


def _append_to_blob(blob: bytearray, data_bytes: bytes) -> Tuple[int, int]:
    while len(blob) % 4 != 0:
        blob.append(0)
    offset = len(blob)
    blob.extend(data_bytes)
    return offset, len(data_bytes)


def autorig_humanoid_glb(input_glb_path: Path, output_glb_path: Path) -> Dict[str, Any]:
    """
    Auto-rigs an unrigged humanoid GLB character locally using Mesh2Motion-style
    anatomical landmark detection + smooth seam-aware skinning weights.
    """
    gltf = pygltflib.GLTF2().load_binary(str(input_glb_path))
    if not gltf.meshes:
        raise ValueError("This file contains no 3D mesh geometry to rig.")

    orig_blob = bytes(gltf.binary_blob() or b"")
    _, node_worlds = compute_node_world_matrices(gltf)

    # Gather all mesh primitives & world-space vertex positions
    mesh_node_map: Dict[int, int] = {}
    for node_idx, node in enumerate(gltf.nodes):
        if node.mesh is not None:
            mesh_node_map[node.mesh] = node_idx

    world_vert_chunks: List[np.ndarray] = []
    prim_records: List[Tuple[int, pygltflib.Primitive, np.ndarray, Optional[np.ndarray], np.ndarray]] = []

    for mesh_idx, mesh in enumerate(gltf.meshes):
        node_idx = mesh_node_map.get(mesh_idx, -1)
        m_world = node_worlds[node_idx] if node_idx >= 0 else np.eye(4, dtype=np.float64)
        for prim in mesh.primitives:
            pos_acc = getattr(prim.attributes, "POSITION", None)
            if pos_acc is None:
                continue
            local_v = read_accessor_array(gltf, orig_blob, pos_acc).astype(np.float64)
            hom = np.concatenate([local_v, np.ones((len(local_v), 1), dtype=np.float64)], axis=1)
            world_v = (hom @ m_world.T)[:, :3]
            world_vert_chunks.append(world_v)

            idx_arr = None
            if prim.indices is not None:
                idx_arr = read_accessor_array(gltf, orig_blob, prim.indices).astype(np.int64)
            prim_records.append((mesh_idx, prim, world_v, idx_arr, m_world))

    if not world_vert_chunks:
        raise ValueError("Could not read any vertex positions from this 3D file.")

    all_verts = np.vstack(world_vert_chunks)
    is_humanoid, reason = _check_humanoid_geometry(all_verts)
    if not is_humanoid:
        raise ValueError(reason)

    height = float(all_verts[:, 1].max() - all_verts[:, 1].min())
    landmarks = _estimate_humanoid_landmarks(all_verts)

    bone_names = [b[0] for b in CANONICAL_22_BONES]
    bone_parents = [b[1] for b in CANONICAL_22_BONES]
    bone_positions = [landmarks[name] for name in bone_names]

    # Build clean skeleton nodes inside glTF (identity rotations in rest pose)
    bone_node_indices: List[int] = []
    base_idx = len(gltf.nodes)
    for i, (b_name, parent_b) in enumerate(CANONICAL_22_BONES):
        if parent_b < 0:
            local_t = bone_positions[i].tolist()
        else:
            local_t = (bone_positions[i] - bone_positions[parent_b]).tolist()
        b_node = pygltflib.Node(
            name=b_name,
            translation=[float(x) for x in local_t],
            rotation=[0.0, 0.0, 0.0, 1.0],
            children=[],
        )
        gltf.nodes.append(b_node)
        bone_node_indices.append(base_idx + i)

    for i, (_, parent_b) in enumerate(CANONICAL_22_BONES):
        if parent_b >= 0:
            parent_node = gltf.nodes[bone_node_indices[parent_b]]
            if parent_node.children is None:
                parent_node.children = []
            parent_node.children.append(bone_node_indices[i])

    # Add an Armature root node at scene root
    hips_node_idx = bone_node_indices[0]
    armature_node_idx = len(gltf.nodes)
    gltf.nodes.append(
        pygltflib.Node(
            name="Armature",
            translation=[0.0, 0.0, 0.0],
            rotation=[0.0, 0.0, 0.0, 1.0],
            scale=[1.0, 1.0, 1.0],
            children=[hips_node_idx],
        )
    )

    scene_idx = gltf.scene if gltf.scene is not None else 0
    if not gltf.scenes:
        gltf.scenes = [pygltflib.Scene(nodes=[])]
        gltf.scene = 0
        scene_idx = 0
    if gltf.scenes[scene_idx].nodes is None:
        gltf.scenes[scene_idx].nodes = []
    gltf.scenes[scene_idx].nodes.append(armature_node_idx)

    # Append new JOINTS_0, WEIGHTS_0, and inverseBindMatrices to binary blob
    blob = bytearray(orig_blob)

    for mesh_idx, prim, world_v, idx_arr, _ in prim_records:
        joints_u16, weights_f32 = _compute_mesh_skin_weights(
            world_v, idx_arr, bone_positions, bone_names, bone_parents, height
        )

        # JOINTS_0
        j_off, j_len = _append_to_blob(blob, joints_u16.tobytes())
        j_bv = len(gltf.bufferViews)
        gltf.bufferViews.append(
            pygltflib.BufferView(buffer=0, byteOffset=j_off, byteLength=j_len, target=34962)
        )
        j_acc = len(gltf.accessors)
        gltf.accessors.append(
            pygltflib.Accessor(
                bufferView=j_bv,
                componentType=5123,  # UNSIGNED_SHORT
                count=len(joints_u16),
                type="VEC4",
            )
        )
        prim.attributes.JOINTS_0 = j_acc

        # WEIGHTS_0
        w_off, w_len = _append_to_blob(blob, weights_f32.tobytes())
        w_bv = len(gltf.bufferViews)
        gltf.bufferViews.append(
            pygltflib.BufferView(buffer=0, byteOffset=w_off, byteLength=w_len, target=34962)
        )
        w_acc = len(gltf.accessors)
        gltf.accessors.append(
            pygltflib.Accessor(
                bufferView=w_bv,
                componentType=5126,  # FLOAT
                count=len(weights_f32),
                type="VEC4",
            )
        )
        prim.attributes.WEIGHTS_0 = w_acc

    # Build Skin(s) — one per mesh node transform so IBM = inv(M_joint_world) @ M_mesh_world
    gltf.skins = []
    # Ensure every mesh node gets a skin (or create node if missing)
    for mesh_idx in range(len(gltf.meshes)):
        node_idx = mesh_node_map.get(mesh_idx)
        m_mesh = node_worlds[node_idx] if node_idx is not None else np.eye(4, dtype=np.float64)

        ibms = np.zeros((len(bone_names), 4, 4), dtype=np.float32)
        for j_i, pos in enumerate(bone_positions):
            m_joint = np.eye(4, dtype=np.float64)
            m_joint[:3, 3] = pos
            ibm_row = np.linalg.inv(m_joint) @ m_mesh
            # glTF MAT4 is column-major
            ibms[j_i] = ibm_row.T.astype(np.float32)

        ibm_off, ibm_len = _append_to_blob(blob, ibms.tobytes())
        ibm_bv = len(gltf.bufferViews)
        gltf.bufferViews.append(
            pygltflib.BufferView(buffer=0, byteOffset=ibm_off, byteLength=ibm_len)
        )
        ibm_acc = len(gltf.accessors)
        gltf.accessors.append(
            pygltflib.Accessor(
                bufferView=ibm_bv,
                componentType=5126,
                count=len(bone_names),
                type="MAT4",
            )
        )
        skin_idx = len(gltf.skins)
        gltf.skins.append(
            pygltflib.Skin(
                name="HumanoidSkin",
                joints=bone_node_indices,
                skeleton=hips_node_idx,
                inverseBindMatrices=ibm_acc,
            )
        )
        if node_idx is not None:
            gltf.nodes[node_idx].skin = skin_idx

    if not gltf.buffers:
        gltf.buffers = [pygltflib.Buffer(byteLength=len(blob))]
    else:
        gltf.buffers[0].byteLength = len(blob)
        gltf.buffers[0].uri = None

    gltf.set_binary_blob(bytes(blob))
    output_glb_path.parent.mkdir(parents=True, exist_ok=True)
    gltf.save_binary(str(output_glb_path))

    return {
        "bones_added": len(bone_names),
        "bone_names": bone_names,
        "height_meters": round(height, 3),
        "vertices_rigged": int(len(all_verts)),
        "landmarks": {k: [round(float(x), 4) for x in v] for k, v in landmarks.items()},
    }
