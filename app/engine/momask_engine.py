"""MoMask Text-to-Motion inference engine with GPU/CPU auto-fallback and 4-up variation batching."""
from __future__ import annotations

import os
import random
import sys
import threading
import time
from os.path import join as pjoin
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from app.config import CLIP_DIR, MOMASK_T2M_DIR
from app.downloader import are_models_ready

MOMASK_VENDOR_DIR = Path(__file__).resolve().parent / "momask_vendor"


def _ensure_vendor_path() -> None:
    os.environ["ANIM_MAKER_CLIP_DIR"] = str(CLIP_DIR)
    vendor_str = str(MOMASK_VENDOR_DIR)
    if vendor_str not in sys.path:
        sys.path.insert(0, vendor_str)
    # PyTorch 2.16+ moved torch.jit.load to torch.jit._serialization.load
    if not hasattr(torch.jit, "load") and hasattr(torch.jit, "_serialization"):
        torch.jit.load = torch.jit._serialization.load


def _seed_everything(seed: int) -> None:
    seed = int(seed) & 0x7FFFFFFF
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resample_anim_frames(
    rotations_wxyz: np.ndarray,
    root_pos: np.ndarray,
    joints_global: np.ndarray,
    target_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resamples animation arrays cleanly to exact target_frames using SLERP for rotations."""
    src_frames = rotations_wxyz.shape[0]
    if src_frames == target_frames or src_frames < 2:
        return rotations_wxyz, root_pos, joints_global

    src_t = np.linspace(0.0, 1.0, src_frames)
    dst_t = np.linspace(0.0, 1.0, target_frames)

    # Interpolate root positions & global joints linearly
    new_root = np.column_stack([np.interp(dst_t, src_t, root_pos[:, d]) for d in range(3)]).astype(np.float32)

    num_joints = joints_global.shape[1]
    new_joints = np.zeros((target_frames, num_joints, 3), dtype=np.float32)
    for j in range(num_joints):
        for d in range(3):
            new_joints[:, j, d] = np.interp(dst_t, src_t, joints_global[:, j, d])

    # SLERP quaternions (convert wxyz <-> xyzw for scipy)
    new_rots = np.zeros((target_frames, num_joints, 4), dtype=np.float32)
    for j in range(num_joints):
        q_xyzw = rotations_wxyz[:, j, [1, 2, 3, 0]].astype(np.float64)
        # Ensure shortest path hemisphere consistency
        for f in range(1, src_frames):
            if np.dot(q_xyzw[f - 1], q_xyzw[f]) < 0.0:
                q_xyzw[f] = -q_xyzw[f]
        norms = np.linalg.norm(q_xyzw, axis=-1, keepdims=True)
        q_xyzw = np.where(norms > 1e-8, q_xyzw / norms, np.array([0.0, 0.0, 0.0, 1.0]))
        slerp = Slerp(src_t, Rotation.from_quat(q_xyzw))
        interp_xyzw = slerp(dst_t).as_quat()
        new_rots[:, j, :] = interp_xyzw[:, [3, 0, 1, 2]].astype(np.float32)

    return new_rots, new_root, new_joints


class MoMaskEngine:
    """Thread-safe singleton runner for MoMask text-to-motion generation."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._loaded = False
        self._device: torch.device = torch.device("cpu")
        self._device_label: str = "CPU"
        self._vq_model = None
        self._t2m_transformer = None
        self._res_model = None
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None
        self._converter = None

    def get_device_info(self) -> Dict[str, Any]:
        cuda_ok = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
        return {
            "active_device": str(self._device) if self._loaded else ("cuda:0" if cuda_ok else "cpu"),
            "device_label": self._device_label if self._loaded else (f"GPU ({gpu_name})" if cuda_ok else "CPU"),
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
            "models_loaded": self._loaded,
            "models_ready": are_models_ready(),
        }

    def _detect_preferred_device(self, force_cpu: bool = False) -> torch.device:
        if not force_cpu and torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")

    def _switch_to_cpu(self) -> None:
        self._device = torch.device("cpu")
        self._device_label = "CPU (Fallback)"
        if self._vq_model is not None:
            self._vq_model.to(self._device)
        if self._t2m_transformer is not None:
            self._t2m_transformer.to(self._device)
            if hasattr(self._t2m_transformer, "clip_model"):
                self._t2m_transformer.clip_model.float()
        if self._res_model is not None:
            self._res_model.to(self._device)
            if hasattr(self._res_model, "clip_model"):
                self._res_model.clip_model.float()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def load_models(self, force_cpu: bool = False) -> Optional[str]:
        """Loads MoMask models once into memory. Returns an optional notice if fallback happened."""
        with self._lock:
            if self._loaded and (not force_cpu or self._device.type == "cpu"):
                return None

            if not are_models_ready():
                raise RuntimeError(
                    "AI models are not downloaded yet. Please click 'Download AI Models' first."
                )

            _ensure_vendor_path()
            import clip
            from models.mask_transformer.transformer import MaskTransformer, ResidualTransformer
            from models.vq.model import RVQVAE
            from utils.get_opt import get_opt
            from visualization.joints2bvh import Joint2BVHConvertor

            notice: Optional[str] = None
            target_device = self._detect_preferred_device(force_cpu=force_cpu)
            ckpt_root = str(MOMASK_T2M_DIR.parent)

            def _load_on_device(dev: torch.device) -> None:
                model_opt = get_opt(
                    pjoin(MOMASK_T2M_DIR, "t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns", "opt.txt"),
                    device=dev,
                    checkpoints_dir=ckpt_root,
                )
                vq_opt = get_opt(
                    pjoin(MOMASK_T2M_DIR, model_opt.vq_name, "opt.txt"),
                    device=dev,
                    checkpoints_dir=ckpt_root,
                )
                vq_opt.dim_pose = 263

                vq_model = RVQVAE(
                    vq_opt,
                    vq_opt.dim_pose,
                    vq_opt.nb_code,
                    vq_opt.code_dim,
                    vq_opt.output_emb_width,
                    vq_opt.down_t,
                    vq_opt.stride_t,
                    vq_opt.width,
                    vq_opt.depth,
                    vq_opt.dilation_growth_rate,
                    vq_opt.vq_act,
                    vq_opt.vq_norm,
                )
                vq_ckpt = torch.load(
                    pjoin(vq_opt.model_dir, "net_best_fid.tar"),
                    map_location="cpu",
                    weights_only=False,
                )
                vq_model.load_state_dict(vq_ckpt["vq_model" if "vq_model" in vq_ckpt else "net"])
                vq_model.eval()

                # Load ONE shared OpenAI CLIP ViT-B/32 model from models/clip
                clip_model, _ = clip.load("ViT-B/32", device="cpu", jit=False, download_root=str(CLIP_DIR))
                clip_model.float()
                clip_model.eval()
                for p in clip_model.parameters():
                    p.requires_grad = False

                model_opt.num_tokens = vq_opt.nb_code
                model_opt.num_quantizers = vq_opt.num_quantizers
                model_opt.code_dim = vq_opt.code_dim

                t2m_transformer = MaskTransformer(
                    code_dim=model_opt.code_dim,
                    cond_mode="text",
                    latent_dim=model_opt.latent_dim,
                    ff_size=model_opt.ff_size,
                    num_layers=model_opt.n_layers,
                    num_heads=model_opt.n_heads,
                    dropout=model_opt.dropout,
                    clip_dim=512,
                    cond_drop_prob=model_opt.cond_drop_prob,
                    clip_version="ViT-B/32",
                    opt=model_opt,
                    shared_clip_model=clip_model,
                )
                t2m_ckpt = torch.load(
                    pjoin(model_opt.model_dir, "latest.tar"),
                    map_location="cpu",
                    weights_only=False,
                )
                t2m_key = "t2m_transformer" if "t2m_transformer" in t2m_ckpt else "trans"
                missing, unexpected = t2m_transformer.load_state_dict(t2m_ckpt[t2m_key], strict=False)
                assert len(unexpected) == 0
                assert all(k.startswith("clip_model.") for k in missing)
                t2m_transformer.eval()

                res_opt = get_opt(
                    pjoin(MOMASK_T2M_DIR, "tres_nlayer8_ld384_ff1024_rvq6ns_cdp0.2_sw", "opt.txt"),
                    device=dev,
                    checkpoints_dir=ckpt_root,
                )
                res_opt.num_quantizers = vq_opt.num_quantizers
                res_opt.num_tokens = vq_opt.nb_code
                res_model = ResidualTransformer(
                    code_dim=vq_opt.code_dim,
                    cond_mode="text",
                    latent_dim=res_opt.latent_dim,
                    ff_size=res_opt.ff_size,
                    num_layers=res_opt.n_layers,
                    num_heads=res_opt.n_heads,
                    dropout=res_opt.dropout,
                    clip_dim=512,
                    shared_codebook=vq_opt.shared_codebook,
                    cond_drop_prob=res_opt.cond_drop_prob,
                    share_weight=res_opt.share_weight,
                    clip_version="ViT-B/32",
                    opt=res_opt,
                    shared_clip_model=clip_model,
                )
                res_ckpt = torch.load(
                    pjoin(res_opt.model_dir, "net_best_fid.tar"),
                    map_location="cpu",
                    weights_only=False,
                )
                missing_r, unexpected_r = res_model.load_state_dict(res_ckpt["res_transformer"], strict=False)
                assert len(unexpected_r) == 0
                assert all(k.startswith("clip_model.") for k in missing_r)
                res_model.eval()

                vq_model.to(dev)
                t2m_transformer.to(dev)
                res_model.to(dev)

                self._vq_model = vq_model
                self._t2m_transformer = t2m_transformer
                self._res_model = res_model
                self._mean = np.load(pjoin(vq_opt.meta_dir, "mean.npy"))
                self._std = np.load(pjoin(vq_opt.meta_dir, "std.npy"))
                self._converter = Joint2BVHConvertor()
                self._device = dev
                self._device_label = (
                    f"GPU ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else "CPU"
                )
                self._loaded = True

            try:
                _load_on_device(target_device)
            except Exception as exc:
                if target_device.type == "cuda":
                    notice = "GPU memory full — switching to CPU and retrying"
                    if torch.cuda.is_available():
                        try:
                            torch.cuda.empty_cache()
                        except Exception:
                            pass
                    _load_on_device(torch.device("cpu"))
                    self._device_label = "CPU (Fallback)"
                else:
                    raise RuntimeError(f"Could not load AI models: {exc}") from exc

            return notice

    def _run_batch(self, prompt: str, token_len: int, seed: int, num_variations: int) -> np.ndarray:
        _seed_everything(seed)
        captions = [prompt] * num_variations
        token_lens = torch.full((num_variations,), token_len, dtype=torch.long, device=self._device)

        with torch.no_grad():
            mids = self._t2m_transformer.generate(
                captions,
                token_lens,
                timesteps=18,
                cond_scale=4.0,
                temperature=1.0,
                topk_filter_thres=0.9,
                gsample=False,
            )
            mids = self._res_model.generate(
                mids,
                captions,
                token_lens,
                temperature=1.0,
                cond_scale=5.0,
            )
            pred_motions = self._vq_model.forward_decoder(mids)
            pred_np = pred_motions.detach().cpu().numpy()
            return pred_np * self._std + self._mean

    def generate_variations(
        self,
        prompt: str,
        duration_sec: float = 4.0,
        seed: int = 10107,
        num_variations: int = 4,
    ) -> Dict[str, Any]:
        """Generates 4 distinct 22-joint animations for the given prompt, length, and seed."""
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("Please type an action description in simple English first.")

        duration_sec = max(2.0, min(10.0, float(duration_sec)))
        fps = 20.0
        target_frames = max(40, min(200, int(round(duration_sec * fps))))
        # MoMask trained up to 196 frames (49 tokens * 4). If duration > 9.8s, generate 49 tokens and SLERP to 200 frames.
        token_len = max(10, min(49, int(round(target_frames / 4.0))))
        m_length = token_len * 4

        t0 = time.perf_counter()
        notice = self.load_models()

        with self._lock:
            from utils.motion_process import recover_from_ric

            try:
                batch_data = self._run_batch(prompt, token_len, seed, num_variations)
            except Exception as exc:
                err_str = str(exc).lower()
                is_gpu_err = self._device.type == "cuda" and (
                    "out of memory" in err_str
                    or "cuda" in err_str
                    or isinstance(exc, torch.cuda.OutOfMemoryError)
                )
                if is_gpu_err:
                    notice = "GPU memory full — switching to CPU and retrying"
                    self._switch_to_cpu()
                    batch_data = self._run_batch(prompt, token_len, seed, num_variations)
                else:
                    raise RuntimeError(
                        f"Motion generation failed. Try simplifying your text prompt or lowering length. Details: {exc}"
                    ) from exc

            variations: List[Dict[str, Any]] = []
            for idx in range(num_variations):
                joint_data = batch_data[idx, :m_length]
                joints_raw = recover_from_ric(torch.from_numpy(joint_data).float(), 22).numpy()
                anim, joints_ik = self._converter.convert(
                    joints_raw, filename=None, iterations=25, foot_ik=True
                )

                rots_wxyz = np.asarray(anim.rotations.qs, dtype=np.float32)
                root_pos = np.asarray(anim.positions[:, 0, :], dtype=np.float32)
                joints_ik = np.asarray(joints_ik, dtype=np.float32)

                if rots_wxyz.shape[0] != target_frames:
                    rots_wxyz, root_pos, joints_ik = _resample_anim_frames(
                        rots_wxyz, root_pos, joints_ik, target_frames
                    )

                variations.append(
                    {
                        "variation_index": idx,
                        "seed": int(seed),
                        "variation_seed": int(seed) + idx,
                        "prompt": prompt,
                        "fps": fps,
                        "frame_count": int(rots_wxyz.shape[0]),
                        "duration": float(rots_wxyz.shape[0] / fps),
                        "bvh_names": list(anim.names),
                        "bvh_parents": [int(p) for p in anim.parents],
                        "bvh_offsets": np.asarray(anim.offsets, dtype=np.float32),
                        "rotations_wxyz": rots_wxyz,
                        "root_positions": root_pos,
                        "joints_global": joints_ik,
                    }
                )

        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "prompt": prompt,
            "seed": int(seed),
            "duration": float(target_frames / fps),
            "fps": fps,
            "device": self._device_label,
            "elapsed_seconds": elapsed,
            "notice": notice,
            "variations": variations,
        }


_ENGINE: Optional[MoMaskEngine] = None
_ENGINE_LOCK = threading.Lock()


def get_momask_engine() -> MoMaskEngine:
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            _ENGINE = MoMaskEngine()
        return _ENGINE
