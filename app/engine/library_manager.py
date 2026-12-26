"""Local Animation Library & Saved Bone Mapping persistence (user-generated clips only)."""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from app.config import DATA_DIR, LIBRARY_DIR, ensure_dirs

LIBRARY_INDEX_PATH = LIBRARY_DIR / "index.json"
BONE_MAPPINGS_PATH = DATA_DIR / "bone_mappings.json"


def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def sanitize_clip_name(name: str, fallback: str = "animation") -> str:
    clean = re.sub(r"[^a-zA-Z0-9_\-]+", "_", (name or "").strip().lower()).strip("_")
    return clean[:64] or fallback


def default_clip_name_from_prompt(prompt: str) -> str:
    words = [w for w in re.findall(r"[a-zA-Z0-9]+", (prompt or "").lower()) if w not in {"a", "an", "the", "person", "man", "woman", "is", "with", "on", "in", "to"}]
    if not words:
        return "generated_motion"
    return "_".join(words[:4])


# -------------------- Saved Bone Mappings --------------------

def skeleton_fingerprint(bone_names: List[str]) -> str:
    normalized = sorted(str(b).strip().lower() for b in bone_names)
    return "|".join(normalized)


def get_saved_bone_mapping(bone_names: List[str]) -> Optional[Dict[str, str]]:
    all_maps = _read_json(BONE_MAPPINGS_PATH, {})
    fp = skeleton_fingerprint(bone_names)
    entry = all_maps.get(fp)
    if isinstance(entry, dict) and isinstance(entry.get("mapping"), dict):
        return entry["mapping"]
    return None


def save_bone_mapping(bone_names: List[str], mapping: Dict[str, str]) -> None:
    ensure_dirs()
    all_maps = _read_json(BONE_MAPPINGS_PATH, {})
    fp = skeleton_fingerprint(bone_names)
    all_maps[fp] = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "bone_count": len(bone_names),
        "mapping": {str(k): str(v) for k, v in mapping.items() if v},
    }
    _write_json(BONE_MAPPINGS_PATH, all_maps)


# -------------------- User Animation Library --------------------

def list_library_items(query: str = "") -> List[Dict[str, Any]]:
    ensure_dirs()
    items = _read_json(LIBRARY_INDEX_PATH, [])
    if not isinstance(items, list):
        items = []
    q = (query or "").strip().lower()
    if q:
        items = [
            it for it in items
            if q in it.get("name", "").lower() or q in it.get("prompt", "").lower()
        ]
    # Newest first
    return sorted(items, key=lambda x: x.get("created_at", ""), reverse=True)


def save_animation_to_library(
    motion: Dict[str, Any],
    name: Optional[str] = None,
    settings: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ensure_dirs()
    items = _read_json(LIBRARY_INDEX_PATH, [])
    if not isinstance(items, list):
        items = []

    item_id = uuid.uuid4().hex[:12]
    prompt = str(motion.get("prompt", "Generated motion")).strip()
    clip_name = sanitize_clip_name(name or default_clip_name_from_prompt(prompt))
    npz_path = LIBRARY_DIR / f"{item_id}.npz"

    np.savez_compressed(
        npz_path,
        rotations_wxyz=np.asarray(motion["rotations_wxyz"], dtype=np.float32),
        root_positions=np.asarray(motion["root_positions"], dtype=np.float32),
        joints_global=np.asarray(motion["joints_global"], dtype=np.float32),
        bvh_offsets=np.asarray(motion["bvh_offsets"], dtype=np.float32),
        bvh_parents=np.asarray(motion["bvh_parents"], dtype=np.int32),
        bvh_names=np.asarray(motion["bvh_names"]),
        fps=np.array([float(motion.get("fps", 20.0))], dtype=np.float32),
    )

    record = {
        "id": item_id,
        "name": clip_name,
        "prompt": prompt,
        "seed": int(motion.get("seed", 0)),
        "variation_index": int(motion.get("variation_index", 0)),
        "duration": round(float(motion.get("duration", 0.0)), 2),
        "frame_count": int(motion.get("frame_count", 0)),
        "fps": float(motion.get("fps", 20.0)),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "settings": settings or motion.get("settings", {}),
    }
    items.append(record)
    _write_json(LIBRARY_INDEX_PATH, items)
    return record


def load_library_motion(item_id: str) -> tuple[Dict[str, Any], Dict[str, Any]]:
    items = _read_json(LIBRARY_INDEX_PATH, [])
    record = next((it for it in items if it.get("id") == item_id), None)
    if record is None:
        raise FileNotFoundError("That saved animation could not be found in your library.")

    npz_path = LIBRARY_DIR / f"{item_id}.npz"
    if not npz_path.is_file():
        raise FileNotFoundError("Animation motion data file is missing from your library folder.")

    with np.load(npz_path, allow_pickle=False) as data:
        motion = {
            "prompt": record["prompt"],
            "seed": record["seed"],
            "variation_index": record.get("variation_index", 0),
            "fps": float(data["fps"][0]),
            "frame_count": int(data["rotations_wxyz"].shape[0]),
            "duration": float(data["rotations_wxyz"].shape[0] / float(data["fps"][0])),
            "bvh_names": [str(x) for x in data["bvh_names"].tolist()],
            "bvh_parents": [int(x) for x in data["bvh_parents"].tolist()],
            "bvh_offsets": np.asarray(data["bvh_offsets"], dtype=np.float32),
            "rotations_wxyz": np.asarray(data["rotations_wxyz"], dtype=np.float32),
            "root_positions": np.asarray(data["root_positions"], dtype=np.float32),
            "joints_global": np.asarray(data["joints_global"], dtype=np.float32),
            "settings": record.get("settings", {}),
        }
    return record, motion


def rename_library_item(item_id: str, new_name: str) -> Dict[str, Any]:
    items = _read_json(LIBRARY_INDEX_PATH, [])
    clean = (new_name or "").strip()
    if not clean:
        raise ValueError("Please enter a valid name.")
    updated = None
    for it in items:
        if it.get("id") == item_id:
            it["name"] = clean
            updated = it
            break
    if updated is None:
        raise FileNotFoundError("Animation not found in library.")
    _write_json(LIBRARY_INDEX_PATH, items)
    return updated


def delete_library_item(item_id: str) -> None:
    items = _read_json(LIBRARY_INDEX_PATH, [])
    new_items = [it for it in items if it.get("id") != item_id]
    if len(new_items) == len(items):
        raise FileNotFoundError("Animation not found in library.")
    _write_json(LIBRARY_INDEX_PATH, new_items)
    (LIBRARY_DIR / f"{item_id}.npz").unlink(missing_ok=True)
