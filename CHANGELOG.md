# Changelog

## v1.0.0 — Initial Release (2026-12-26)
- **Local Text-to-Animation Engine**: Integrated MoMask (`EricGuo5513/momask-codes`, MIT) + OpenAI CLIP `ViT-B/32` running 100% locally on NVIDIA CUDA GPUs with automatic CPU fallback and OOM auto-retry.
- **4-Variation Preview Grid**: Every generation produces 4 distinct takes side by side on your loaded character; click any take to select or focus.
- **Character Loading & Auto-Rigging**: Supports GLB and FBX humanoid models, automatic bone matching with persistent custom dropdown overrides, non-humanoid (4-legged/bird) safety warnings, and a local Mesh2Motion-style Humanoid Auto-Rigger.
- **Animation Fixing Tools**: Loop seam blending (auto-adds `_loop` for Godot), In-Place vs Root Motion toggle, Foot Grounding, Start/End Frame Trim sliders, and Temporal Smoothing.
- **Godot-Ready Export & Local Library**: Uncompressed GLB export with embedded character + clip, BVH export, automatic `_license.txt` sidecar notice, and searchable user-only Animation Library.
- **One-Click Windows Setup**: `Install-and-Run.bat` / `setup-and-start.bat`, `Uninstall.bat`, NSIS Windows installer script (`AnimMaker-Setup.exe`), and portable ZIP release builder.
