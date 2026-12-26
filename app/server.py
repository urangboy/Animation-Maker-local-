"""FastAPI backend server for Anim Maker."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import (
    APP_NAME,
    APP_VERSION,
    EXAMPLE_PROMPTS,
    FRONTEND_DIR,
    LICENCE_WARNING_TEXT,
    OUTPUT_DIR,
    SAMPLES_DIR,
    TOTAL_MODEL_DOWNLOAD_BYTES,
    UPLOADS_DIR,
    ensure_dirs,
)
from app.downloader import get_download_status, start_background_download
from app.engine.autorigger import autorig_humanoid_glb
from app.engine.library_manager import (
    default_clip_name_from_prompt,
    delete_library_item,
    list_library_items,
    load_library_motion,
    rename_library_item,
    sanitize_clip_name,
    save_animation_to_library,
    save_bone_mapping,
)
from app.engine.momask_engine import get_momask_engine
from app.engine.motion_fixing import apply_motion_fixes
from app.engine.retargeter import (
    export_motion_bvh,
    export_retargeted_glb,
    inspect_character_glb,
    retarget_motion_to_character,
)

ensure_dirs()

app = FastAPI(title=APP_NAME, version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory active session state
_CHARACTERS: Dict[str, Dict[str, Any]] = {}
_GENERATIONS: Dict[str, Dict[str, Any]] = {}
_ACTIVE_CHARACTER_ID: Optional[str] = None


class FixingSettings(BaseModel):
    loop: bool = False
    in_place: bool = False
    foot_grounding: bool = True
    trim_start: int = 0
    trim_end: Optional[int] = None
    smooth: float = 0.0


class GenerateRequest(BaseModel):
    prompt: str
    duration_sec: float = Field(default=4.0, ge=2.0, le=10.0)
    seed: int = 10107
    character_id: Optional[str] = None
    fixing: FixingSettings = Field(default_factory=FixingSettings)


class ProcessRequest(BaseModel):
    generation_id: str
    character_id: Optional[str] = None
    variation_index: Optional[int] = None  # None = update all 4 variations
    fixing: FixingSettings = Field(default_factory=FixingSettings)


class SampleRequest(BaseModel):
    sample_name: str = "mannequin_rigged.glb"


class AutoRigRequest(BaseModel):
    character_id: str


class MappingRequest(BaseModel):
    character_id: str
    mapping: Dict[str, str]
    generation_id: Optional[str] = None
    fixing: FixingSettings = Field(default_factory=FixingSettings)


class ExportRequest(BaseModel):
    generation_id: str
    variation_index: int = 0
    character_id: Optional[str] = None
    clip_name: str = "animation"
    format: str = "glb"  # "glb" or "bvh"
    fixing: FixingSettings = Field(default_factory=FixingSettings)
    open_folder: bool = True


class LibrarySaveRequest(BaseModel):
    generation_id: str
    variation_index: int = 0
    name: Optional[str] = None
    fixing: FixingSettings = Field(default_factory=FixingSettings)


class LibraryApplyRequest(BaseModel):
    character_id: Optional[str] = None
    fixing: Optional[FixingSettings] = None


class LibraryRenameRequest(BaseModel):
    name: str


def _register_character(char_id: str, display_name: str, glb_path: Path) -> Dict[str, Any]:
    global _ACTIVE_CHARACTER_ID
    info = inspect_character_glb(glb_path)
    record = {
        "character_id": char_id,
        "name": display_name,
        "glb_path": str(glb_path),
        "glb_url": f"/api/character/file/{char_id}?v={uuid.uuid4().hex[:6]}",
        **info,
    }
    _CHARACTERS[char_id] = record
    _ACTIVE_CHARACTER_ID = char_id
    return record


def _ensure_default_character() -> Optional[Dict[str, Any]]:
    global _ACTIVE_CHARACTER_ID
    if _ACTIVE_CHARACTER_ID and _ACTIVE_CHARACTER_ID in _CHARACTERS:
        return _CHARACTERS[_ACTIVE_CHARACTER_ID]
    default_sample = SAMPLES_DIR / "mannequin_rigged.glb"
    if default_sample.is_file():
        dst = UPLOADS_DIR / "sample_mannequin_rigged.glb"
        shutil.copyfile(default_sample, dst)
        return _register_character("sample_mannequin", "Sample Mannequin (Rigged CC0)", dst)
    return None


def _process_variation_for_character(
    raw_var: Dict[str, Any],
    fixing: FixingSettings,
    char_record: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    fixed = apply_motion_fixes(
        raw_var,
        loop=fixing.loop,
        in_place=fixing.in_place,
        foot_grounding=fixing.foot_grounding,
        trim_start=fixing.trim_start,
        trim_end=fixing.trim_end,
        smooth=fixing.smooth,
    )

    retargeted = None
    retarget_error = None
    if char_record and char_record.get("has_skeleton") and char_record.get("is_humanoid"):
        mapping = char_record.get("mapping") or {}
        if "Hips" in mapping:
            try:
                retargeted = retarget_motion_to_character(
                    fixed, Path(char_record["glb_path"]), mapping
                )
            except Exception as exc:
                retarget_error = str(exc)
        else:
            retarget_error = "Please map the Hips / Pelvis bone so the animation can play on your character."

    return {
        "variation_index": int(raw_var["variation_index"]),
        "seed": int(raw_var["seed"]),
        "raw_frame_count": int(raw_var["frame_count"]),
        "fixed_frame_count": int(fixed["frame_count"]),
        "fps": float(fixed["fps"]),
        "duration": float(fixed["duration"]),
        "settings": fixed["settings"],
        "retargeted": retargeted,
        "retarget_error": retarget_error,
        # Include lightweight 22-joint positions for fallback skeleton preview
        "skeleton_preview": {
            "names": fixed["bvh_names"],
            "parents": fixed["bvh_parents"],
            "joints": fixed["joints_global"].tolist(),
        },
    }


def _open_folder_in_os(folder: Path) -> bool:
    try:
        sys_name = platform.system()
        if sys_name == "Windows":
            os.startfile(str(folder))  # type: ignore[attr-defined]
            return True
        if sys_name == "Darwin":
            subprocess.Popen(["open", str(folder)])
            return True
        # Linux desktop (skip cleanly in headless servers without DISPLAY)
        if os.environ.get("DISPLAY") and shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", str(folder)])
            return True
    except Exception:
        pass
    return False


@app.get("/api/status")
def api_status() -> Dict[str, Any]:
    char = _ensure_default_character()
    return {
        "app_name": APP_NAME,
        "version": APP_VERSION,
        "device_info": get_momask_engine().get_device_info(),
        "download_status": get_download_status(),
        "total_download_mb": round(TOTAL_MODEL_DOWNLOAD_BYTES / (1024 * 1024), 1),
        "licence_warning": LICENCE_WARNING_TEXT,
        "example_prompts": EXAMPLE_PROMPTS,
        "output_dir": str(OUTPUT_DIR),
        "active_character": char,
    }


@app.post("/api/models/download")
def api_models_download() -> Dict[str, Any]:
    return start_background_download()


@app.get("/api/models/status")
def api_models_status() -> Dict[str, Any]:
    return get_download_status()


@app.post("/api/character/use-sample")
def api_character_sample(req: SampleRequest) -> Dict[str, Any]:
    safe_name = Path(req.sample_name).name
    sample_path = SAMPLES_DIR / safe_name
    if not sample_path.is_file():
        raise HTTPException(status_code=404, detail=f"Sample model not found: {safe_name}")
    char_id = f"sample_{sample_path.stem}"
    dst = UPLOADS_DIR / f"{char_id}.glb"
    shutil.copyfile(sample_path, dst)
    return _register_character(char_id, f"Sample: {sample_path.stem.replace('_', ' ').title()}", dst)


@app.post("/api/character/upload")
async def api_character_upload(file: UploadFile = File(...), original_name: Optional[str] = None) -> Dict[str, Any]:
    ensure_dirs()
    upload_name = file.filename or "character.glb"
    display_name = Path(original_name or upload_name).name
    ext = Path(upload_name).suffix.lower()
    if ext not in (".glb", ".gltf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a GLB or FBX 3D character file.",
        )

    char_id = f"char_{uuid.uuid4().hex[:10]}"
    dst = UPLOADS_DIR / f"{char_id}.glb"
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file appears empty.")
    dst.write_bytes(data)

    try:
        return _register_character(char_id, display_name, dst)
    except Exception as exc:
        dst.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Could not read this 3D character: {exc}") from exc


@app.post("/api/character/autorig")
def api_character_autorig(req: AutoRigRequest) -> Dict[str, Any]:
    char = _CHARACTERS.get(req.character_id)
    if not char:
        raise HTTPException(status_code=404, detail="Character not found. Please load a character again.")

    src_path = Path(char["glb_path"])
    new_id = f"{req.character_id}_rigged"
    dst_path = UPLOADS_DIR / f"{new_id}.glb"
    try:
        rig_stats = autorig_humanoid_glb(src_path, dst_path)
        rec = _register_character(new_id, f"{char['name']} (Auto-Rigged)", dst_path)
        rec["autorig_stats"] = rig_stats
        return rec
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "Auto-Rig could not place a skeleton on this mesh. Make sure your character stands upright "
                "with arms slightly out (T-pose or A-pose) and has 2 legs. "
                f"Details: {exc}"
            ),
        ) from exc


@app.post("/api/character/mapping")
def api_character_mapping(req: MappingRequest) -> Dict[str, Any]:
    char = _CHARACTERS.get(req.character_id)
    if not char:
        raise HTTPException(status_code=404, detail="Character not found.")

    valid_bones = set(char.get("target_bones") or [])
    cleaned_map = {k: v for k, v in req.mapping.items() if v and v in valid_bones}
    char["mapping"] = cleaned_map
    char["unmapped_essential"] = [s for s in char.get("essential_slots", []) if s not in cleaned_map]
    save_bone_mapping(char.get("target_bones") or [], cleaned_map)

    updated_variations = None
    if req.generation_id and req.generation_id in _GENERATIONS:
        gen = _GENERATIONS[req.generation_id]
        updated_variations = [
            _process_variation_for_character(v, req.fixing, char) for v in gen["variations"]
        ]

    return {
        "character": char,
        "variations": updated_variations,
    }


@app.get("/api/character/file/{char_id}")
def api_character_file(char_id: str) -> FileResponse:
    char = _CHARACTERS.get(char_id)
    if not char or not Path(char["glb_path"]).is_file():
        raise HTTPException(status_code=404, detail="Character GLB file not found.")
    return FileResponse(
        path=char["glb_path"],
        media_type="model/gltf-binary",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/generate")
def api_generate(req: GenerateRequest) -> Dict[str, Any]:
    char = _CHARACTERS.get(req.character_id) if req.character_id else _ensure_default_character()
    engine = get_momask_engine()
    try:
        res = engine.generate_variations(
            prompt=req.prompt,
            duration_sec=req.duration_sec,
            seed=req.seed,
            num_variations=4,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    gen_id = f"gen_{uuid.uuid4().hex[:10]}"
    _GENERATIONS[gen_id] = {
        "generation_id": gen_id,
        "prompt": res["prompt"],
        "seed": res["seed"],
        "duration": res["duration"],
        "fps": res["fps"],
        "variations": res["variations"],
    }

    processed = [
        _process_variation_for_character(v, req.fixing, char) for v in res["variations"]
    ]

    return {
        "generation_id": gen_id,
        "prompt": res["prompt"],
        "seed": res["seed"],
        "duration": res["duration"],
        "fps": res["fps"],
        "device": res["device"],
        "elapsed_seconds": res["elapsed_seconds"],
        "notice": res["notice"],
        "default_clip_name": default_clip_name_from_prompt(res["prompt"]),
        "variations": processed,
    }


@app.post("/api/process")
def api_process(req: ProcessRequest) -> Dict[str, Any]:
    gen = _GENERATIONS.get(req.generation_id)
    if not gen:
        raise HTTPException(status_code=404, detail="Generated animation session expired. Please generate again.")
    char = _CHARACTERS.get(req.character_id) if req.character_id else _ensure_default_character()

    if req.variation_index is not None:
        idx = int(req.variation_index)
        if not (0 <= idx < len(gen["variations"])):
            raise HTTPException(status_code=400, detail="Invalid variation index.")
        return {
            "generation_id": req.generation_id,
            "variations": [_process_variation_for_character(gen["variations"][idx], req.fixing, char)],
        }

    return {
        "generation_id": req.generation_id,
        "variations": [_process_variation_for_character(v, req.fixing, char) for v in gen["variations"]],
    }


@app.post("/api/export")
def api_export(req: ExportRequest) -> Dict[str, Any]:
    ensure_dirs()
    gen = _GENERATIONS.get(req.generation_id)
    if not gen:
        raise HTTPException(status_code=404, detail="No active animation to export. Please generate an animation first.")
    idx = int(req.variation_index)
    if not (0 <= idx < len(gen["variations"])):
        raise HTTPException(status_code=400, detail="Selected variation not found.")

    raw_var = gen["variations"][idx]
    fixed = apply_motion_fixes(
        raw_var,
        loop=req.fixing.loop,
        in_place=req.fixing.in_place,
        foot_grounding=req.fixing.foot_grounding,
        trim_start=req.fixing.trim_start,
        trim_end=req.fixing.trim_end,
        smooth=req.fixing.smooth,
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = sanitize_clip_name(req.clip_name, default_clip_name_from_prompt(gen["prompt"]))
    fmt = (req.format or "glb").lower().strip()

    if fmt == "bvh":
        out_path = OUTPUT_DIR / f"{base_name}_{stamp}.bvh"
        result = export_motion_bvh(fixed, out_path)
    elif fmt == "glb":
        char = _CHARACTERS.get(req.character_id) if req.character_id else _ensure_default_character()
        if not char or not char.get("has_skeleton"):
            raise HTTPException(
                status_code=400,
                detail="Your character has no skeleton yet. Click 'Auto-Rig' first before exporting GLB.",
            )
        if not char.get("is_humanoid"):
            raise HTTPException(
                status_code=400,
                detail=char.get("warning") or "Only 2-legged humanoid characters can be exported.",
            )
        retargeted = retarget_motion_to_character(fixed, Path(char["glb_path"]), char.get("mapping") or {})
        file_suffix = "_loop" if (req.fixing.loop and not base_name.endswith("_loop")) else ""
        out_path = OUTPUT_DIR / f"{base_name}{file_suffix}_{stamp}.glb"
        result = export_retargeted_glb(
            Path(char["glb_path"]),
            retargeted,
            clip_name=base_name,
            loop_enabled=req.fixing.loop,
            output_glb_path=out_path,
        )
    else:
        raise HTTPException(status_code=400, detail="Unsupported export format. Choose GLB or BVH.")

    opened = _open_folder_in_os(OUTPUT_DIR) if req.open_folder else False
    result["folder_opened"] = opened
    result["output_dir"] = str(OUTPUT_DIR)
    result["download_url"] = f"/api/output/file/{out_path.name}"
    result["licence_notice"] = LICENCE_WARNING_TEXT
    return result


@app.get("/api/output/file/{filename}")
def api_output_file(filename: str) -> FileResponse:
    safe = Path(filename).name
    p = OUTPUT_DIR / safe
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Exported file not found.")
    return FileResponse(path=str(p), filename=safe)


@app.post("/api/open-output-folder")
def api_open_output_folder() -> Dict[str, Any]:
    ensure_dirs()
    opened = _open_folder_in_os(OUTPUT_DIR)
    return {"opened": opened, "output_dir": str(OUTPUT_DIR)}


# -------------------- My Animation Library --------------------

@app.get("/api/library")
def api_library_list(q: str = "") -> Dict[str, Any]:
    return {"items": list_library_items(q)}


@app.post("/api/library/save")
def api_library_save(req: LibrarySaveRequest) -> Dict[str, Any]:
    gen = _GENERATIONS.get(req.generation_id)
    if not gen:
        raise HTTPException(status_code=404, detail="Please generate an animation before saving.")
    idx = int(req.variation_index)
    if not (0 <= idx < len(gen["variations"])):
        raise HTTPException(status_code=400, detail="Invalid variation selected.")

    raw_var = gen["variations"][idx]
    fixed = apply_motion_fixes(
        raw_var,
        loop=req.fixing.loop,
        in_place=req.fixing.in_place,
        foot_grounding=req.fixing.foot_grounding,
        trim_start=req.fixing.trim_start,
        trim_end=req.fixing.trim_end,
        smooth=req.fixing.smooth,
    )
    record = save_animation_to_library(fixed, name=req.name, settings=req.fixing.model_dump())
    return {"item": record}


@app.post("/api/library/{item_id}/apply")
def api_library_apply(item_id: str, req: LibraryApplyRequest) -> Dict[str, Any]:
    try:
        record, motion = load_library_motion(item_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    char = _CHARACTERS.get(req.character_id) if req.character_id else _ensure_default_character()
    saved_settings = record.get("settings") or {}
    fixing = req.fixing or FixingSettings(
        loop=bool(saved_settings.get("loop", False)),
        in_place=bool(saved_settings.get("in_place", False)),
        foot_grounding=bool(saved_settings.get("foot_grounding", True)),
        trim_start=0,
        trim_end=motion["frame_count"],
        smooth=0.0,
    )

    gen_id = f"lib_{uuid.uuid4().hex[:10]}"
    _GENERATIONS[gen_id] = {
        "generation_id": gen_id,
        "prompt": record["prompt"],
        "seed": record["seed"],
        "duration": motion["duration"],
        "fps": motion["fps"],
        "variations": [motion],
    }

    processed = _process_variation_for_character(motion, fixing, char)
    return {
        "generation_id": gen_id,
        "item": record,
        "prompt": record["prompt"],
        "seed": record["seed"],
        "duration": motion["duration"],
        "fps": motion["fps"],
        "default_clip_name": record["name"],
        "variations": [processed],
    }


@app.patch("/api/library/{item_id}")
def api_library_rename(item_id: str, req: LibraryRenameRequest) -> Dict[str, Any]:
    try:
        return {"item": rename_library_item(item_id, req.name)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/library/{item_id}")
def api_library_delete(item_id: str) -> Dict[str, Any]:
    try:
        delete_library_item(item_id)
        return {"deleted": item_id}
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# Serve frontend assets & samples (must be mounted after /api routes)
app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
