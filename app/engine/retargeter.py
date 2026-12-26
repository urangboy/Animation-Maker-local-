"""Bone Auto-Mapper, 3D Swing-Twist Retargeter, and Uncompressed Godot-ready GLB / BVH Exporter."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pygltflib
from scipy.spatial.transform import Rotation

from app.config import EXPORT_LICENCE_NOTE
from app.engine.autorigger import (
    _append_to_blob,
    _node_local_matrix,
    compute_node_world_matrices,
    read_accessor_array,
)
from app.engine.library_manager import get_saved_bone_mapping
from app.engine.motion_fixing import _smooth_gaussian_1d, compute_bvh_fk

CANONICAL_SLOTS = [
    "Hips",
    "Spine",
    "Spine1",
    "Spine2",
    "Neck",
    "Head",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "LeftUpLeg",
    "LeftLeg",
    "LeftFoot",
    "LeftToe",
    "RightUpLeg",
    "RightLeg",
    "RightFoot",
    "RightToe",
]

ESSENTIAL_SLOTS = [
    "Hips",
    "Spine",
    "Head",
    "LeftArm",
    "LeftForeArm",
    "RightArm",
    "RightForeArm",
    "LeftUpLeg",
    "LeftLeg",
    "LeftFoot",
    "RightUpLeg",
    "RightLeg",
    "RightFoot",
]

SLOT_LABELS = {
    "Hips": "Hips / Pelvis (Center)",
    "Spine": "Lower Spine",
    "Spine1": "Middle Spine",
    "Spine2": "Upper Chest",
    "Neck": "Neck",
    "Head": "Head",
    "LeftShoulder": "Left Shoulder / Clavicle",
    "LeftArm": "Left Upper Arm",
    "LeftForeArm": "Left Forearm / Elbow",
    "LeftHand": "Left Hand / Wrist",
    "RightShoulder": "Right Shoulder / Clavicle",
    "RightArm": "Right Upper Arm",
    "RightForeArm": "Right Forearm / Elbow",
    "RightHand": "Right Hand / Wrist",
    "LeftUpLeg": "Left Thigh / Hip",
    "LeftLeg": "Left Shin / Knee",
    "LeftFoot": "Left Foot / Ankle",
    "LeftToe": "Left Toes",
    "RightUpLeg": "Right Thigh / Hip",
    "RightLeg": "Right Shin / Knee",
    "RightFoot": "Right Foot / Ankle",
    "RightToe": "Right Toes",
}

_REJECTED_TOKENS = {
    "twist", "roll", "helper", "ik", "fk", "pole", "target", "ctrl", "control",
    "attach", "prop", "weapon", "socket", "camera", "ground", "marker", "tag",
    "adj", "corrective", "wrinkle", "reference", "eye", "eyelid", "pupil",
    "jaw", "tongue", "teeth", "nose", "brow", "cheek", "lip", "chin", "ear",
    "horn", "breast", "belly", "cloth", "hair", "skirt", "cape", "coat",
    "thumb", "index", "middle", "ring", "pinky", "leaf", "end",
}

_ANIMAL_TOKENS = {
    "tail", "wing", "pinion", "feather", "snout", "muzzle", "paw", "hoof",
    "hind", "quadruped", "antler", "fin", "tentacle",
}


def _tokenize_bone(name: str) -> Tuple[List[str], Optional[str]]:
    raw = name.strip()
    # Strip known prefixes like mixamorig:, mixamorig, DEF-, ORG-, MCH-, Bip01_
    cleaned = re.sub(r"^mixamorig\d*[:_]?", "", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"^(DEF|ORG|MCH|JNT|BN|BONE)[-_.]", "", cleaned, flags=re.IGNORECASE)

    # Split CamelCase & delimiters
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", cleaned)
    spaced = re.sub(r"([A-Za-z])(\d+)", r"\1 \2", spaced)
    tokens = [t.lower() for t in re.split(r"[^a-zA-Z0-9]+", spaced) if t]

    side: Optional[str] = None
    filtered: List[str] = []
    for tok in tokens:
        if tok in ("left", "lt", "l") and side is None:
            side = "L"
            if tok == "left":
                continue
        elif tok in ("right", "rt", "r") and side is None:
            side = "R"
            if tok == "right":
                continue
        filtered.append(tok)

    # Detect trailing .L / _L / L in original name if not found
    if side is None:
        if re.search(r"(^|[._\-])(l|left)([._\-]?\d*)$", raw, flags=re.IGNORECASE):
            side = "L"
        elif re.search(r"(^|[._\-])(r|right)([._\-]?\d*)$", raw, flags=re.IGNORECASE):
            side = "R"

    return filtered, side


def _normalize_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


_DIRECT_ALIASES: Dict[str, str] = {
    # Exact / Mixamo
    "hips": "Hips",
    "pelvis": "Hips",
    "mixamorighips": "Hips",
    "spine": "Spine",
    "spine01": "Spine",
    "spine1": "Spine1",
    "spine02": "Spine1",
    "spine2": "Spine2",
    "spine03": "Spine2",
    "chest": "Spine2",
    "upperchest": "Spine2",
    "neck": "Neck",
    "neck01": "Neck",
    "head": "Head",
    # Left Arm
    "leftshoulder": "LeftShoulder",
    "claviclel": "LeftShoulder",
    "lclavicle": "LeftShoulder",
    "leftarm": "LeftArm",
    "upperarml": "LeftArm",
    "lupperarm": "LeftArm",
    "leftforearm": "LeftForeArm",
    "lowerarml": "LeftForeArm",
    "llowerarm": "LeftForeArm",
    "lforearm": "LeftForeArm",
    "lefthand": "LeftHand",
    "handl": "LeftHand",
    "lhand": "LeftHand",
    # Right Arm
    "rightshoulder": "RightShoulder",
    "clavicler": "RightShoulder",
    "rclavicle": "RightShoulder",
    "rightarm": "RightArm",
    "upperarmr": "RightArm",
    "rupperarm": "RightArm",
    "rightforearm": "RightForeArm",
    "lowerarmr": "RightForeArm",
    "rlowerarm": "RightForeArm",
    "rforearm": "RightForeArm",
    "righthand": "RightHand",
    "handr": "RightHand",
    "rhand": "RightHand",
    # Left Leg
    "leftupleg": "LeftUpLeg",
    "thighl": "LeftUpLeg",
    "lthigh": "LeftUpLeg",
    "leftthigh": "LeftUpLeg",
    "leftupperleg": "LeftUpLeg",
    "leftleg": "LeftLeg",
    "calfl": "LeftLeg",
    "lcalf": "LeftLeg",
    "leftshin": "LeftLeg",
    "leftlowerleg": "LeftLeg",
    "leftfoot": "LeftFoot",
    "footl": "LeftFoot",
    "lfoot": "LeftFoot",
    "lefttoe": "LeftToe",
    "lefttoebase": "LeftToe",
    "balll": "LeftToe",
    "toel": "LeftToe",
    # Right Leg
    "rightupleg": "RightUpLeg",
    "thighr": "RightUpLeg",
    "rthigh": "RightUpLeg",
    "rightthigh": "RightUpLeg",
    "rightupperleg": "RightUpLeg",
    "rightleg": "RightLeg",
    "calfr": "RightLeg",
    "rcalf": "RightLeg",
    "rightshin": "RightLeg",
    "rightlowerleg": "RightLeg",
    "rightfoot": "RightFoot",
    "footr": "RightFoot",
    "rfoot": "RightFoot",
    "righttoe": "RightToe",
    "righttoebase": "RightToe",
    "ballr": "RightToe",
    "toer": "RightToe",
}


def _match_token_slot(tokens: List[str], side: Optional[str]) -> Optional[str]:
    tset = set(tokens)
    if tset & _REJECTED_TOKENS:
        return None

    prefix = "Left" if side == "L" else ("Right" if side == "R" else "")

    if "pelvis" in tset or "hips" in tset or ("hip" in tset and side is None):
        return "Hips"
    if "head" in tset or "skull" in tset:
        return "Head"
    if "neck" in tset:
        return "Neck"

    # Arms (with side required)
    if prefix:
        if "clavicle" in tset or "collar" in tset or "shoulder" in tset:
            return f"{prefix}Shoulder"
        if "hand" in tset or "wrist" in tset:
            return f"{prefix}Hand"
        if "forearm" in tset or ("fore" in tset and "arm" in tset) or ("lower" in tset and "arm" in tset) or "elbow" in tset:
            return f"{prefix}ForeArm"
        if "upper" in tset and "arm" in tset or "upperarm" in tset or "humerus" in tset or "arm" in tset:
            return f"{prefix}Arm"

        # Legs
        if "toe" in tset or "toes" in tset or "ball" in tset:
            return f"{prefix}Toe"
        if "foot" in tset or "feet" in tset or "ankle" in tset:
            return f"{prefix}Foot"
        if "thigh" in tset or "femur" in tset or ("upper" in tset and "leg" in tset) or ("up" in tset and "leg" in tset):
            return f"{prefix}UpLeg"
        if "calf" in tset or "shin" in tset or "knee" in tset or "tibia" in tset or ("lower" in tset and "leg" in tset) or "leg" in tset:
            return f"{prefix}Leg"

    if "chest" in tset:
        return "Spine2"
    if "spine" in tset or "torso" in tset or "waist" in tset:
        return "Spine"

    return None


def inspect_character_glb(glb_path: Path) -> Dict[str, Any]:
    """Inspects a character GLB, builds bone metadata, checks humanoid validity, and auto-maps bones."""
    gltf = pygltflib.GLTF2().load_binary(str(glb_path))
    if not gltf.meshes:
        raise ValueError("This file does not contain any 3D mesh.")

    blob = bytes(gltf.binary_blob() or b"")
    parents, node_worlds = compute_node_world_matrices(gltf)

    # Compute mesh vertex bounds in character world space
    min_y = 1e9
    max_y = -1e9
    mesh_node_map: Dict[int, int] = {}
    for n_idx, n in enumerate(gltf.nodes):
        if n.mesh is not None:
            mesh_node_map[n.mesh] = n_idx
    for m_idx, mesh in enumerate(gltf.meshes):
        n_idx = mesh_node_map.get(m_idx, -1)
        m_world = node_worlds[n_idx] if n_idx >= 0 else np.eye(4, dtype=np.float64)
        for prim in mesh.primitives:
            pos_acc = getattr(prim.attributes, "POSITION", None)
            if pos_acc is None:
                continue
            v = read_accessor_array(gltf, blob, pos_acc).astype(np.float64)
            hom = np.concatenate([v, np.ones((len(v), 1))], axis=1)
            wv = (hom @ m_world.T)[:, :3]
            if len(wv) > 0:
                min_y = min(min_y, float(wv[:, 1].min()))
                max_y = max(max_y, float(wv[:, 1].max()))

    if min_y > max_y:
        min_y, max_y = 0.0, 1.7

    if not gltf.skins or not gltf.skins[0].joints:
        return {
            "has_skeleton": False,
            "is_humanoid": True,
            "warning": "This model has no skeleton",
            "bone_count": 0,
            "target_bones": [],
            "mapping": {},
            "unmapped_essential": ESSENTIAL_SLOTS,
            "height_meters": round(max_y - min_y, 3),
            "mesh_min_y": min_y,
        }

    # Gather unique joint node indices across skins, preferring primary skeleton (skins[0] / nodes with children)
    joint_indices: List[int] = []
    seen_j = set()
    for skin in gltf.skins:
        for j_idx in skin.joints:
            if j_idx not in seen_j:
                seen_j.add(j_idx)
                joint_indices.append(j_idx)

    # Deduplicate same-named bone stubs (common in multi-mesh FBX -> GLTF exports)
    skin0_set = set(gltf.skins[0].joints) if gltf.skins else set()
    best_by_name: Dict[str, int] = {}
    for j_idx in joint_indices:
        nm = gltf.nodes[j_idx].name or f"Bone_{j_idx}"
        score = (2 if (gltf.nodes[j_idx].children) else 0) + (1 if j_idx in skin0_set else 0)
        prev = best_by_name.get(nm)
        if prev is None:
            best_by_name[nm] = j_idx
        else:
            prev_score = (2 if (gltf.nodes[prev].children) else 0) + (1 if prev in skin0_set else 0)
            if score > prev_score:
                best_by_name[nm] = j_idx

    primary_joint_indices = list(best_by_name.values())
    joint_names: List[str] = [gltf.nodes[j].name or f"Bone_{j}" for j in primary_joint_indices]

    # Non-humanoid detection (4-legged animal / bird / tail+wings)
    animal_hits = []
    leg_root_candidates = []
    for j_idx, nm in zip(primary_joint_indices, joint_names):
        toks, side = _tokenize_bone(nm)
        if set(toks) & _ANIMAL_TOKENS:
            animal_hits.append(nm)
        if any(k in toks for k in ("thigh", "upleg", "hind", "femur", "leg")) and "lower" not in toks:
            leg_root_candidates.append(nm)

    is_humanoid = True
    warning = None
    if len(animal_hits) >= 2:
        is_humanoid = False
        warning = (
            f"This model looks like a 4-legged creature or winged animal (detected bones like {', '.join(animal_hits[:3])}). "
            "Anim Maker works only for 2-legged humanoid characters."
        )
    elif len([x for x in leg_root_candidates if any(w in x.lower() for w in ("front", "back", "hind", "rear"))]) >= 2:
        is_humanoid = False
        warning = (
            "This model appears to have front and back legs (4-legged rig). "
            "Anim Maker works only for 2-legged humanoid characters."
        )

    # Check saved user mapping first
    saved_map = get_saved_bone_mapping(joint_names)
    mapping: Dict[str, str] = {}
    if saved_map:
        valid_set = set(joint_names)
        for slot, b_name in saved_map.items():
            if slot in CANONICAL_SLOTS and b_name in valid_set:
                mapping[slot] = b_name

    # Auto-map remaining unmapped slots
    used_targets = set(mapping.values())

    # Pass 1: Direct normalized alias match (handles Mixamo, Mesh2Motion, Unity, etc.)
    for nm in joint_names:
        if nm in used_targets:
            continue
        cleaned = re.sub(r"^mixamorig\d*[:_]?", "", nm, flags=re.IGNORECASE)
        key = _normalize_key(cleaned)
        slot = _DIRECT_ALIASES.get(key) or _DIRECT_ALIASES.get(_normalize_key(nm))
        if slot and slot not in mapping:
            mapping[slot] = nm
            used_targets.add(nm)

    # Pass 2: Rigify DEF- exact map
    rigify_table = {
        "DEF-spine": "Hips",
        "DEF-spine.001": "Spine",
        "DEF-spine.002": "Spine1",
        "DEF-spine.003": "Spine2",
        "DEF-spine.004": "Neck",
        "DEF-spine.006": "Head",
        "DEF-shoulder.L": "LeftShoulder",
        "DEF-upper_arm.L": "LeftArm",
        "DEF-forearm.L": "LeftForeArm",
        "DEF-hand.L": "LeftHand",
        "DEF-shoulder.R": "RightShoulder",
        "DEF-upper_arm.R": "RightArm",
        "DEF-forearm.R": "RightForeArm",
        "DEF-hand.R": "RightHand",
        "DEF-thigh.L": "LeftUpLeg",
        "DEF-shin.L": "LeftLeg",
        "DEF-foot.L": "LeftFoot",
        "DEF-toe.L": "LeftToe",
        "DEF-thigh.R": "RightUpLeg",
        "DEF-shin.R": "RightLeg",
        "DEF-foot.R": "RightFoot",
        "DEF-toe.R": "RightToe",
    }
    for nm in joint_names:
        if nm in used_targets:
            continue
        slot = rigify_table.get(nm)
        if slot and slot not in mapping:
            mapping[slot] = nm
            used_targets.add(nm)

    # Pass 3: Tokenized slot matching + spine chain ordering
    spine_candidates: List[Tuple[float, str]] = []
    for j_idx, nm in zip(primary_joint_indices, joint_names):
        if nm in used_targets:
            continue
        toks, side = _tokenize_bone(nm)
        slot = _match_token_slot(toks, side)
        if slot == "Spine":
            # Collect spine candidates sorted bottom-to-top by world Y
            y_pos = float(node_worlds[j_idx][1, 3])
            spine_candidates.append((y_pos, nm))
        elif slot and slot not in mapping:
            mapping[slot] = nm
            used_targets.add(nm)

    if spine_candidates:
        spine_candidates.sort(key=lambda x: x[0])
        for slot_name, (_, nm) in zip(["Spine", "Spine1", "Spine2"], spine_candidates):
            if slot_name not in mapping and nm not in used_targets:
                mapping[slot_name] = nm
                used_targets.add(nm)

    unmapped_essential = [s for s in ESSENTIAL_SLOTS if s not in mapping]

    return {
        "has_skeleton": True,
        "is_humanoid": is_humanoid,
        "warning": warning,
        "bone_count": len(joint_names),
        "target_bones": joint_names,
        "mapping": mapping,
        "unmapped_essential": unmapped_essential,
        "slot_labels": SLOT_LABELS,
        "essential_slots": ESSENTIAL_SLOTS,
        "all_slots": CANONICAL_SLOTS,
        "height_meters": round(max_y - min_y, 3),
        "mesh_min_y": min_y,
    }


def _vec_norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-8, v / np.maximum(n, 1e-8), 0.0)


def _rotation_between_vectors(u: np.ndarray, v: np.ndarray, fallback_axis: np.ndarray) -> np.ndarray:
    """Returns 3x3 rotation matrix R such that R @ u = v (unit vectors)."""
    u = u / max(np.linalg.norm(u), 1e-8)
    v = v / max(np.linalg.norm(v), 1e-8)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 0.999999:
        return np.eye(3, dtype=np.float64)
    if dot < -0.999999:
        axis = np.cross(u, fallback_axis)
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(u, np.array([1.0, 0.0, 0.0]))
            if np.linalg.norm(axis) < 1e-6:
                axis = np.cross(u, np.array([0.0, 1.0, 0.0]))
        axis = axis / np.linalg.norm(axis)
        return Rotation.from_rotvec(axis * np.pi).as_matrix()

    c = np.cross(u, v)
    k = np.array(
        [
            [0.0, -c[2], c[1]],
            [c[2], 0.0, -c[0]],
            [-c[1], c[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + k + (k @ k) / (1.0 + dot)


def _rot_mat_from_matrix(m: np.ndarray) -> np.ndarray:
    """Extracts pure orthonormal SO(3) rotation from upper-left 3x3 of affine matrix."""
    upper = m[:3, :3].copy()
    for c in range(3):
        n = np.linalg.norm(upper[:, c])
        if n > 1e-8:
            upper[:, c] /= n
    # Polar orthogonalization via SVD
    u, _, vt = np.linalg.svd(upper)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def _compute_canonical_axes(
    pos_map: Dict[str, np.ndarray],
    fwd_vec: np.ndarray,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Computes rest-pose world (swing, twist) axes for each canonical slot using
    actual bone-to-child directions so both T-pose and A-pose characters match accurately.
    """
    axes: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    back = -fwd_vec

    def _dir(a: str, b: str, default_v: np.ndarray) -> np.ndarray:
        if a in pos_map and b in pos_map:
            d = pos_map[b] - pos_map[a]
            n = np.linalg.norm(d)
            if n > 1e-4:
                return d / n
        return default_v

    def _ortho_twist(swing: np.ndarray, ref: np.ndarray) -> np.ndarray:
        proj = ref - np.dot(ref, swing) * swing
        n = np.linalg.norm(proj)
        if n > 1e-4:
            return proj / n
        alt = np.array([0.0, 1.0, 0.0]) if abs(swing[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        proj2 = alt - np.dot(alt, swing) * swing
        return proj2 / max(np.linalg.norm(proj2), 1e-8)

    # Hips: swing = forward, twist = up
    axes["Hips"] = (fwd_vec.copy(), up.copy())

    # Spine & Neck & Head: swing = up along chain, twist = forward
    spine_pairs = [("Spine", "Spine1"), ("Spine1", "Spine2"), ("Spine2", "Neck"), ("Neck", "Head")]
    for a, b in spine_pairs:
        sw = _dir(a, b, up)
        axes[a] = (sw, _ortho_twist(sw, fwd_vec))
    # Head
    sw_head = _dir("Neck", "Head", up)
    axes["Head"] = (sw_head, _ortho_twist(sw_head, fwd_vec))

    # Arms (Left = +X, Right = -X)
    for prefix, def_x in [("Left", np.array([1.0, 0.0, 0.0])), ("Right", np.array([-1.0, 0.0, 0.0]))]:
        s_sh = _dir(f"{prefix}Shoulder", f"{prefix}Arm", def_x)
        axes[f"{prefix}Shoulder"] = (s_sh, _ortho_twist(s_sh, back))

        s_arm = _dir(f"{prefix}Arm", f"{prefix}ForeArm", def_x)
        axes[f"{prefix}Arm"] = (s_arm, _ortho_twist(s_arm, back))

        s_fa = _dir(f"{prefix}ForeArm", f"{prefix}Hand", s_arm)
        axes[f"{prefix}ForeArm"] = (s_fa, _ortho_twist(s_fa, back))

        axes[f"{prefix}Hand"] = (s_fa, _ortho_twist(s_fa, back))

    # Legs (point down -Y, twist forward)
    down = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    for prefix in ("Left", "Right"):
        s_th = _dir(f"{prefix}UpLeg", f"{prefix}Leg", down)
        axes[f"{prefix}UpLeg"] = (s_th, _ortho_twist(s_th, fwd_vec))

        s_ca = _dir(f"{prefix}Leg", f"{prefix}Foot", down)
        axes[f"{prefix}Leg"] = (s_ca, _ortho_twist(s_ca, fwd_vec))

        s_ft = _dir(f"{prefix}Foot", f"{prefix}Toe", fwd_vec)
        axes[f"{prefix}Foot"] = (s_ft, _ortho_twist(s_ft, up))
        axes[f"{prefix}Toe"] = (s_ft, _ortho_twist(s_ft, up))

    return axes


def retarget_motion_to_character(
    motion: Dict[str, Any],
    character_glb_path: Path,
    mapping: Dict[str, str],
) -> Dict[str, Any]:
    """
    Retargets a fixed 22-joint MoMask motion clip onto the target character's skeleton
    using 3D Swing-Twist retargeting.
    Returns keyframe tracks ready for Three.js preview AND GLB export.
    """
    gltf = pygltflib.GLTF2().load_binary(str(character_glb_path))
    blob = bytes(gltf.binary_blob() or b"")
    parents, node_worlds = compute_node_world_matrices(gltf)

    # Map bone name -> primary glTF node index (preferring skins[0] and nodes with children)
    name_to_node: Dict[str, int] = {}
    skin0_set = set(gltf.skins[0].joints) if gltf.skins else set()
    joint_list: List[int] = []
    seen_j = set()
    for skin in gltf.skins:
        for j in skin.joints:
            if j not in seen_j:
                seen_j.add(j)
                joint_list.append(j)
    for idx in joint_list:
        nm = gltf.nodes[idx].name
        if not nm:
            continue
        score = (2 if (gltf.nodes[idx].children) else 0) + (1 if idx in skin0_set else 0)
        prev = name_to_node.get(nm)
        if prev is None:
            name_to_node[nm] = idx
        else:
            prev_score = (2 if (gltf.nodes[prev].children) else 0) + (1 if prev in skin0_set else 0)
            if score > prev_score:
                name_to_node[nm] = idx

    # Build slot -> target node idx (only valid mappings)
    slot_to_tar_node: Dict[str, int] = {}
    tar_node_to_slot: Dict[int, str] = {}
    for slot, b_name in mapping.items():
        if b_name and b_name in name_to_node:
            n_idx = name_to_node[b_name]
            slot_to_tar_node[slot] = n_idx
            tar_node_to_slot[n_idx] = slot

    if "Hips" not in slot_to_tar_node:
        raise ValueError("Please map the 'Hips / Pelvis' bone in the bone mapping dropdown first.")

    # Source skeleton setup (22 BVH joints)
    bvh_names: List[str] = list(motion["bvh_names"])
    bvh_parents: List[int] = [int(p) for p in motion["bvh_parents"]]
    bvh_offsets = np.asarray(motion["bvh_offsets"], dtype=np.float64)
    rots_wxyz = np.asarray(motion["rotations_wxyz"], dtype=np.float64)
    root_pos = np.asarray(motion["root_positions"], dtype=np.float64)
    fps = float(motion.get("fps", 20.0))
    n_frames = rots_wxyz.shape[0]
    foot_grounding = bool(motion.get("settings", {}).get("foot_grounding", True))

    src_name_to_idx = {n: i for i, n in enumerate(bvh_names)}
    src_pos_anim, src_rot_anim = compute_bvh_fk(rots_wxyz, root_pos, bvh_parents, bvh_offsets)

    # Source rest positions (identity rotations, Hips at realistic standing height)
    src_rest_rots = np.zeros((1, len(bvh_names), 4), dtype=np.float64)
    src_rest_rots[0, :, 0] = 1.0
    src_rest_pos, _ = compute_bvh_fk(src_rest_rots, np.zeros((1, 3)), bvh_parents, bvh_offsets)
    src_rest_pos = src_rest_pos[0]
    # Shift source rest so lowest foot sits at Y=0
    src_foot_idx = [src_name_to_idx[n] for n in ("LeftFoot", "LeftToe", "RightFoot", "RightToe") if n in src_name_to_idx]
    src_min_foot_y = float(src_rest_pos[src_foot_idx, 1].min()) if src_foot_idx else -0.92
    src_rest_pos[:, 1] -= src_min_foot_y
    src_pos_map = {n: src_rest_pos[i] for i, n in enumerate(bvh_names)}
    src_hip_height = max(0.3, float(src_pos_map["Hips"][1]))

    # Target rest positions & pure rotation matrices
    n_nodes = len(gltf.nodes)
    tar_local_mats = [_node_local_matrix(gltf.nodes[i]) for i in range(n_nodes)]
    tar_rest_rot_local = [_rot_mat_from_matrix(m) for m in tar_local_mats]
    tar_rest_rot_world = [_rot_mat_from_matrix(w) for w in node_worlds]
    tar_rest_pos_world = [w[:3, 3].copy() for w in node_worlds]
    tar_world_scales = [np.linalg.norm(w[:3, :3], axis=0) for w in node_worlds]

    tar_pos_map = {slot: tar_rest_pos_world[n_idx] for slot, n_idx in slot_to_tar_node.items()}

    # Compute target mesh minimum Y in rest pose (for accurate sole clearance!)
    tar_mesh_min_y = 1e9
    mesh_node_map = {n.mesh: i for i, n in enumerate(gltf.nodes) if n.mesh is not None}
    for m_idx, mesh in enumerate(gltf.meshes):
        n_idx = mesh_node_map.get(m_idx, -1)
        mw = node_worlds[n_idx] if n_idx >= 0 else np.eye(4, dtype=np.float64)
        for prim in mesh.primitives:
            pos_acc = getattr(prim.attributes, "POSITION", None)
            if pos_acc is not None:
                v = read_accessor_array(gltf, blob, pos_acc).astype(np.float64)
                hom = np.concatenate([v, np.ones((len(v), 1))], axis=1)
                wv = (hom @ mw.T)[:, :3]
                if len(wv) > 0:
                    tar_mesh_min_y = min(tar_mesh_min_y, float(wv[:, 1].min()))
    if tar_mesh_min_y > 1e8:
        tar_mesh_min_y = 0.0

    # Target hip height & foot sole clearance
    tar_foot_slots = [s for s in ("LeftFoot", "LeftToe", "RightFoot", "RightToe") if s in tar_pos_map]
    tar_foot_rest_y = float(min(tar_pos_map[s][1] for s in tar_foot_slots)) if tar_foot_slots else tar_mesh_min_y
    tar_hip_rest_y = float(tar_pos_map["Hips"][1])
    tar_hip_height = max(0.05, tar_hip_rest_y - tar_mesh_min_y)
    scale_ratio = tar_hip_height / src_hip_height
    tar_sole_clearance = float(np.clip(tar_foot_rest_y - tar_mesh_min_y, 0.015, 0.14 * tar_hip_height))

    # Detect target facing direction (+Z vs -Z)
    tar_fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if "LeftToe" in tar_pos_map and "LeftFoot" in tar_pos_map:
        if tar_pos_map["LeftToe"][2] - tar_pos_map["LeftFoot"][2] < -0.02 * tar_hip_height:
            tar_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    # Canonical world axes for source (+Z fwd) and target
    src_axes = _compute_canonical_axes(src_pos_map, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    tar_axes = _compute_canonical_axes(tar_pos_map, tar_fwd)

    # Precompute local rest swing/twist vectors for each mapped slot
    # Note: source rest rotation is Identity (template.bvh has zero rest rotations)
    src_swing_local: Dict[str, np.ndarray] = {}
    src_twist_local: Dict[str, np.ndarray] = {}
    tar_swing_local: Dict[str, np.ndarray] = {}
    tar_twist_local: Dict[str, np.ndarray] = {}

    for slot, n_idx in slot_to_tar_node.items():
        if slot not in src_name_to_idx:
            continue
        s_sw, s_tw = src_axes[slot]
        t_sw, t_tw = tar_axes[slot]
        src_swing_local[slot] = s_sw
        src_twist_local[slot] = s_tw
        r_tar_rest = tar_rest_rot_world[n_idx]
        tar_swing_local[slot] = r_tar_rest.T @ t_sw
        tar_twist_local[slot] = r_tar_rest.T @ t_tw

    # Topological order of glTF nodes (parent always before child)
    topo_order: List[int] = []
    visited = set()

    def _visit(idx: int) -> None:
        if idx in visited:
            return
        if parents[idx] >= 0:
            _visit(parents[idx])
        visited.add(idx)
        topo_order.append(idx)

    for i in range(n_nodes):
        _visit(i)

    # If target faces -Z, rotate MoMask world motion by 180 deg around Y to match character forward
    facing_rot = np.eye(3, dtype=np.float64)
    if tar_fwd[2] < 0:
        facing_rot = Rotation.from_euler("y", np.pi).as_matrix()

    hips_node = slot_to_tar_node["Hips"]
    hips_parent = parents[hips_node]
    m_hips_parent_inv = np.linalg.inv(node_worlds[hips_parent]) if hips_parent >= 0 else np.eye(4, dtype=np.float64)

    # Allocate output arrays: local rotations (N, M_mapped, 4) xyzw + Hips local translation (N, 3)
    mapped_slots_ordered = [s for s in CANONICAL_SLOTS if s in slot_to_tar_node and s in src_name_to_idx]
    mapped_nodes_ordered = [slot_to_tar_node[s] for s in mapped_slots_ordered]
    mapped_node_pos = {n: i for i, n in enumerate(mapped_nodes_ordered)}

    out_quats_xyzw = np.zeros((n_frames, len(mapped_nodes_ordered), 4), dtype=np.float32)
    hips_world_positions = np.zeros((n_frames, 3), dtype=np.float64)
    # Also track target foot world Y for post-retarget foot grounding
    tar_foot_nodes = [slot_to_tar_node[s] for s in tar_foot_slots]
    tar_foot_world_y = np.zeros(n_frames, dtype=np.float64)

    src_hips_rest_y = float(src_pos_map["Hips"][1])
    src_hips_start_xz = np.array([root_pos[0, 0], 0.0, root_pos[0, 2]], dtype=np.float64)
    tar_hips_rest_xz = np.array([tar_rest_pos_world[hips_node][0], 0.0, tar_rest_pos_world[hips_node][2]], dtype=np.float64)

    for f in range(n_frames):
        world_rot = [np.eye(3, dtype=np.float64)] * n_nodes
        world_pos = [np.zeros(3, dtype=np.float64)] * n_nodes

        # Hips world position
        src_hips_pos = src_pos_anim[f, 0]
        src_hips_delta = src_hips_pos - src_hips_start_xz
        # Scale Y relative to ground (0) and XZ relative to frame 0
        hip_wx = tar_hips_rest_xz[0] + (facing_rot @ src_hips_delta)[0] * scale_ratio
        hip_wz = tar_hips_rest_xz[2] + (facing_rot @ src_hips_delta)[2] * scale_ratio
        hip_wy = tar_mesh_min_y + (src_hips_pos[1]) * scale_ratio
        hips_world_positions[f] = [hip_wx, hip_wy, hip_wz]

        for n_idx in topo_order:
            p = parents[n_idx]
            r_parent = world_rot[p] if p >= 0 else np.eye(3, dtype=np.float64)

            if n_idx == hips_node:
                w_pos = hips_world_positions[f]
            elif p >= 0:
                # Transform local translation into parent's animated frame (respecting cumulative parent scale)
                local_t = tar_local_mats[n_idx][:3, 3]
                w_pos = world_pos[p] + r_parent @ (local_t * tar_world_scales[p])
            else:
                w_pos = tar_local_mats[n_idx][:3, 3].copy()
            world_pos[n_idx] = w_pos

            slot = tar_node_to_slot.get(n_idx)
            if slot and slot in src_swing_local:
                src_j = src_name_to_idx[slot]
                r_src = facing_rot @ src_rot_anim[f, src_j]
                src_sw = r_src @ src_swing_local[slot]
                src_tw = r_src @ src_twist_local[slot]

                r_neutral = r_parent @ tar_rest_rot_local[n_idx]
                cur_sw = r_neutral @ tar_swing_local[slot]
                r_swing = _rotation_between_vectors(cur_sw, src_sw, fallback_axis=r_neutral @ tar_twist_local[slot])
                r_swung = r_swing @ r_neutral

                cur_tw = r_swung @ tar_twist_local[slot]
                cur_tw_perp = cur_tw - np.dot(cur_tw, src_sw) * src_sw
                src_tw_perp = src_tw - np.dot(src_tw, src_sw) * src_sw
                if np.linalg.norm(cur_tw_perp) > 1e-5 and np.linalg.norm(src_tw_perp) > 1e-5:
                    cur_tw_perp /= np.linalg.norm(cur_tw_perp)
                    src_tw_perp /= np.linalg.norm(src_tw_perp)
                    r_twist = _rotation_between_vectors(cur_tw_perp, src_tw_perp, fallback_axis=src_sw)
                else:
                    r_twist = np.eye(3, dtype=np.float64)

                r_final = r_twist @ r_swung
                world_rot[n_idx] = r_final
                r_local = r_parent.T @ r_final
                q_xyzw = Rotation.from_matrix(r_local).as_quat()
                out_quats_xyzw[f, mapped_node_pos[n_idx], :] = q_xyzw.astype(np.float32)
            else:
                world_rot[n_idx] = r_parent @ tar_rest_rot_local[n_idx]

        if tar_foot_nodes:
            tar_foot_world_y[f] = min(world_pos[fn][1] for fn in tar_foot_nodes)

    # Target-aware Foot Grounding pass so character's shoes sit cleanly on Y=0
    if foot_grounding and tar_foot_nodes:
        target_floor = tar_mesh_min_y + tar_sole_clearance
        stance_floor = float(np.percentile(tar_foot_world_y, 10))
        global_shift = target_floor - stance_floor
        delta_y = np.zeros(n_frames, dtype=np.float64)
        band = 0.14 * tar_hip_height
        for f in range(n_frames):
            if tar_foot_world_y[f] < target_floor:
                delta_y[f] = target_floor - tar_foot_world_y[f]
            elif global_shift < 0 and (tar_foot_world_y[f] - stance_floor) < band:
                w = 1.0 - (tar_foot_world_y[f] - stance_floor) / band
                delta_y[f] = global_shift * w
        delta_y = _smooth_gaussian_1d(delta_y, 1.2)
        post_min = tar_foot_world_y + delta_y
        sink_fix = np.maximum(0.0, target_floor - post_min)
        hips_world_positions[:, 1] += delta_y + sink_fix

    # Enforce quaternion hemisphere continuity for clean SLERP in Three.js & Godot
    for m_i in range(len(mapped_nodes_ordered)):
        for f in range(1, n_frames):
            if np.dot(out_quats_xyzw[f - 1, m_i], out_quats_xyzw[f, m_i]) < 0.0:
                out_quats_xyzw[f, m_i] = -out_quats_xyzw[f, m_i]

    # Convert Hips world positions to Hips parent-local translation
    hom_hips = np.concatenate([hips_world_positions, np.ones((n_frames, 1))], axis=1)
    hips_local_positions = (hom_hips @ m_hips_parent_inv.T)[:, :3].astype(np.float32)

    times = (np.arange(n_frames, dtype=np.float32) / float(fps)).astype(np.float32)

    tracks = []
    for idx, (slot, n_idx) in enumerate(zip(mapped_slots_ordered, mapped_nodes_ordered)):
        b_name = gltf.nodes[n_idx].name or slot
        tracks.append(
            {
                "slot": slot,
                "node_index": int(n_idx),
                "bone_name": b_name,
                "quaternions_xyzw": out_quats_xyzw[:, idx, :].tolist(),
            }
        )

    return {
        "fps": fps,
        "frame_count": int(n_frames),
        "duration": float(times[-1]) if len(times) > 1 else float(1.0 / fps),
        "times": times.tolist(),
        "hips_node_index": int(hips_node),
        "hips_bone_name": gltf.nodes[hips_node].name or "Hips",
        "hips_translations": hips_local_positions.tolist(),
        "rotation_tracks": tracks,
    }


def write_licence_sidecar(export_file_path: Path) -> Path:
    sidecar = export_file_path.with_name(export_file_path.stem + "_license.txt")
    sidecar.write_text(EXPORT_LICENCE_NOTE, encoding="utf-8")
    return sidecar


def export_retargeted_glb(
    character_glb_path: Path,
    retargeted: Dict[str, Any],
    clip_name: str,
    loop_enabled: bool,
    output_glb_path: Path,
) -> Dict[str, Any]:
    """
    Exports an uncompressed, Godot-ready GLB containing the character mesh,
    skeleton, and the single retargeted animation clip.
    """
    final_name = (clip_name or "animation").strip()
    if loop_enabled and not final_name.endswith("_loop"):
        final_name = f"{final_name}_loop"

    gltf = pygltflib.GLTF2().load_binary(str(character_glb_path))
    orig_blob = bytes(gltf.binary_blob() or b"")
    blob = bytearray(orig_blob)

    # Clear existing animations and compression extension flags if unused
    gltf.animations = []

    times = np.asarray(retargeted["times"], dtype=np.float32)
    t_off, t_len = _append_to_blob(blob, times.tobytes())
    t_bv = len(gltf.bufferViews)
    gltf.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=t_off, byteLength=t_len))
    t_acc = len(gltf.accessors)
    gltf.accessors.append(
        pygltflib.Accessor(
            bufferView=t_bv,
            componentType=5126,
            count=len(times),
            type="SCALAR",
            min=[float(times.min())],
            max=[float(times.max())],
        )
    )

    samplers: List[pygltflib.AnimationSampler] = []
    channels: List[pygltflib.AnimationChannel] = []

    # 1. Hips translation track
    hips_trans = np.asarray(retargeted["hips_translations"], dtype=np.float32)
    p_off, p_len = _append_to_blob(blob, hips_trans.tobytes())
    p_bv = len(gltf.bufferViews)
    gltf.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=p_off, byteLength=p_len))
    p_acc = len(gltf.accessors)
    gltf.accessors.append(
        pygltflib.Accessor(
            bufferView=p_bv,
            componentType=5126,
            count=len(hips_trans),
            type="VEC3",
        )
    )
    samplers.append(pygltflib.AnimationSampler(input=t_acc, interpolation="LINEAR", output=p_acc))
    channels.append(
        pygltflib.AnimationChannel(
            sampler=len(samplers) - 1,
            target=pygltflib.AnimationChannelTarget(
                node=int(retargeted["hips_node_index"]),
                path="translation",
            ),
        )
    )

    # 2. Bone rotation tracks
    for tr in retargeted["rotation_tracks"]:
        quats = np.asarray(tr["quaternions_xyzw"], dtype=np.float32)
        q_off, q_len = _append_to_blob(blob, quats.tobytes())
        q_bv = len(gltf.bufferViews)
        gltf.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=q_off, byteLength=q_len))
        q_acc = len(gltf.accessors)
        gltf.accessors.append(
            pygltflib.Accessor(
                bufferView=q_bv,
                componentType=5126,
                count=len(quats),
                type="VEC4",
            )
        )
        samplers.append(pygltflib.AnimationSampler(input=t_acc, interpolation="LINEAR", output=q_acc))
        channels.append(
            pygltflib.AnimationChannel(
                sampler=len(samplers) - 1,
                target=pygltflib.AnimationChannelTarget(
                    node=int(tr["node_index"]),
                    path="rotation",
                ),
            )
        )

    gltf.animations.append(
        pygltflib.Animation(
            name=final_name,
            samplers=samplers,
            channels=channels,
        )
    )

    if not gltf.buffers:
        gltf.buffers = [pygltflib.Buffer(byteLength=len(blob))]
    else:
        gltf.buffers[0].byteLength = len(blob)
        gltf.buffers[0].uri = None

    gltf.set_binary_blob(bytes(blob))
    output_glb_path.parent.mkdir(parents=True, exist_ok=True)
    gltf.save_binary(str(output_glb_path))
    sidecar = write_licence_sidecar(output_glb_path)

    return {
        "file_path": str(output_glb_path),
        "file_name": output_glb_path.name,
        "clip_name": final_name,
        "sidecar_path": str(sidecar),
        "size_bytes": output_glb_path.stat().st_size,
    }


def export_motion_bvh(motion: Dict[str, Any], output_bvh_path: Path) -> Dict[str, Any]:
    """Exports the fixed 22-joint motion clip as standard BVH + licence sidecar."""
    from app.engine.momask_engine import _ensure_vendor_path

    _ensure_vendor_path()
    import visualization.BVH_mod as BVH
    from visualization.Quaternions import Quaternions
    from visualization.joints2bvh import Joint2BVHConvertor

    conv = Joint2BVHConvertor()
    anim = conv.template.copy()
    rots = np.asarray(motion["rotations_wxyz"], dtype=np.float64)
    root_pos = np.asarray(motion["root_positions"], dtype=np.float64)
    n_frames = rots.shape[0]
    fps = float(motion.get("fps", 20.0))

    anim.rotations = Quaternions(rots)
    anim.positions = anim.positions[0:1].repeat(n_frames, axis=0)
    anim.positions[:, 0, :] = root_pos

    output_bvh_path.parent.mkdir(parents=True, exist_ok=True)
    BVH.save(
        str(output_bvh_path),
        anim,
        names=motion["bvh_names"],
        frametime=1.0 / fps,
        order="zyx",
        quater=True,
    )
    sidecar = write_licence_sidecar(output_bvh_path)
    return {
        "file_path": str(output_bvh_path),
        "file_name": output_bvh_path.name,
        "sidecar_path": str(sidecar),
        "size_bytes": output_bvh_path.stat().st_size,
    }
