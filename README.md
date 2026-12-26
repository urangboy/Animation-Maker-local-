# Anim Maker (`v1.0.0`)

**Anim Maker** is a 100% local Windows desktop studio for **real AI text-to-animation generation**. Type what you want your character to do in simple English, preview 4 freshly generated takes side by side on your own 3D humanoid character, polish the motion with simple toggles, and export a Godot-ready `.glb` file — with **no cloud APIs, no subscriptions, no login, and full offline use** after first setup.

> **Licence Warning:** Generated animations are safe for testing and prototypes. Before selling a game with them, check the data licence or replace with library animations.

---

## Screenshots

| 4 Takes Side-by-Side | Focused Skeleton & Loop Tools |
|---|---|
| ![4 Takes Grid](docs/screenshots/01_four_takes_grid.png) | ![Focused Preview](docs/screenshots/02_focused_loop_skeleton.png) |

| Auto-Rigged Character | Hammering Metal & Godot GLB Viewer |
|---|---|
| ![Auto-Rigged](docs/screenshots/03_autorigged_character.png) | ![Exported GLB Viewer](docs/screenshots/06_exported_glb_viewer.png) |

---

## Which AI Engine Is Used?

**MoMask** (`EricGuo5513/momask-codes`, MIT code) worked reliably on Python 3.10–3.12 and PyTorch 2.x (both NVIDIA CUDA GPUs like the RTX 3080 Ti and CPU fallback), so **MoMask** is the active engine (the MotionGPT fallback was not needed).

- Generates 22-joint 3D human motion directly from your English text + seed.
- Automatically uses your **NVIDIA GPU (CUDA)** when available, and automatically switches to **CPU** and retries once if GPU memory fills up.

---

## Features

- **Real Text-to-Animation (4 Takes at Once)**: Type an action (`"a man hammers hot metal"`), pick a length (`2`–`10` seconds) and Seed, and generate 4 distinct variations side by side on your character.
- **Load Your Own Character (`.GLB` or `.FBX`)**: Auto-detects common humanoid bone names (Mixamo, Rigify, Mesh2Motion, Unity, Godot, custom rigs). If a bone doesn't match automatically, pick it from a simple dropdown and Anim Maker remembers it next time.
- **Built-In Local Auto-Rig**: If your uploaded character has no skeleton (`"This model has no skeleton"`), click **Auto-Rig Character** to add a 22-bone humanoid rig locally (Mesh2Motion-style anatomical landmarking & smooth skinning).
- **Simple Animation Fixing Tools**:
  - **Loop**: Smoothly blends end frames into start frames and adds `_loop` to the clip name for Godot.
  - **In-Place vs Root Motion**: Stay at `(0, 0)` for Godot game movement scripts, or keep forward travel.
  - **Foot Grounding**: Keeps feet touching the ground instead of floating or sinking.
  - **Trim Sliders**: Cut unwanted start/end frames.
  - **Smoothness Slider**: Reduce shaking or jitter.
- **Godot-Ready GLB & BVH Export**: One-click **Export GLB** saves an uncompressed `.glb` (character + single animation clip) into `output/` with a date-time filename and a `*_license.txt` note, and opens the folder automatically.
- **My Animation Library**: Save, search, rename, delete, and re-apply your own generated animations onto any character (no third-party animation packs are bundled).

---

## How to Install (One Click — Zero Coding)

### Option A: Windows Installer (`.exe`)
1. Download and double-click **`AnimMaker-Setup-v1.0.0.exe`** (from `installer/dist/` or the Release page).
2. Follow the setup wizard (creates Desktop & Start Menu shortcuts + Windows Add/Remove uninstaller).
3. When prompted, click **Yes** to run first-time setup.

### Option B: Portable ZIP or Repo Folder (One-Click Script)
1. Unzip the release folder anywhere (or clone this repo).
2. Double-click **`Install-and-Run.bat`** (or **`setup-and-start.bat`**).
3. Wait for the one-time setup:
   - Detects your PC & NVIDIA GPU automatically (installs Python 3.11 automatically if missing).
   - Shows the **total download size** before downloading:
     - **With NVIDIA GPU (CUDA)**: ~2.9 GB (~2.4 GB PyTorch CUDA + ~518 MB AI models)
     - **CPU-only PC**: ~770 MB (~250 MB PyTorch CPU + ~518 MB AI models)
   - Downloads the official MoMask & OpenAI CLIP weights with progress & resume support.
   - Offers to create a **Desktop shortcut**.
   - Opens **Anim Maker** automatically!

### How to Start Later (Offline)
Double-click the **Anim Maker** Desktop shortcut or **`Install-and-Run.bat`**. Once the models are downloaded, Anim Maker launches immediately and works **100% offline**.

### How to Uninstall Cleanly
Run **`Uninstall.bat`** (or use Windows **Add or remove programs** if installed via the `.exe` installer). It cleanly removes `.venv`, `models/`, and shortcuts while letting you choose whether to keep your `output/` exports.

---

## How to Use Anim Maker

### 1. Writing Good Prompts
- Write **simple English** describing **one clear action per prompt**:
  - Good: `"a man hammers hot metal"`, `"a person walks forward"`, `"a woman carries a heavy bucket"`
  - Try the 10 one-click example buttons inside the app to learn what works best.
- Change the **Seed** number (or click **New Seed**) anytime to generate 4 brand-new variations.

### 2. Loading Your Character
1. Click **Load GLB / FBX** and pick your 2-legged humanoid model.
2. If your model has a skeleton, Anim Maker matches the bones automatically. Use **Map Bones** if you ever want to adjust a bone manually.
3. If your model says **"This model has no skeleton"**, click **Auto-Rig Character** to rig it locally.

### 3. Exporting for Godot 4
1. Select your favorite take (`Take 1`–`Take 4`).
2. Turn on **Loop** and **In-Place** for game walk/run/idle cycles.
3. Type a **Clip Name** (e.g. `walk_forward` — becomes `walk_forward_loop` automatically when Loop is ON).
4. Click **Export GLB (Godot Ready)** (or **Export BVH**).
5. Your files are saved in the **`output/`** folder with date-time names (`walk_forward_loop_YYYYMMDD_HHMMSS.glb` + `*_license.txt`). See [docs/GODOT_IMPORT_GUIDE.md](docs/GODOT_IMPORT_GUIDE.md) for drag-and-drop Godot steps.

---

## Honest Limits
- **2-legged humanoid characters only**: Not for 4-legged animals, creatures, or birds. Anim Maker shows a clear warning if you load a 4-legged rig or mesh.
- **Precise hand work**: Detailed finger/tool grips (milking, pouring, fine finger placement) may look rough sometimes. That is why 4 takes are generated together — pick the best take or try a new Seed.

---

## Project Structure

```text
Anim Maker/
├── Install-and-Run.bat      # One-click Windows setup & offline launcher
├── setup-and-start.bat      # Alias for Install-and-Run.bat
├── Uninstall.bat            # Clean uninstaller
├── app/                     # FastAPI backend, MoMask AI engine, auto-rigger, retargeter, & WebGL UI
│   ├── samples/             # CC0 sample characters (no bundled animations)
│   └── frontend/            # Dark-theme 3D studio + vendored Three.js (100% offline)
├── models/                  # Downloaded AI weights (gitignored)
├── output/                  # Exported GLB, BVH, and licence sidecar files (gitignored)
├── docs/                    # Screenshots, Godot import guide, model licences
├── installer/               # NSIS .exe script & portable ZIP release builder
├── VERSION                  # Current version (1.0.0)
└── CHANGELOG.md             # Version history
```

---

## Models & Licences

| Component | Licence | Notes |
|---|---|---|
| Anim Maker App & Retargeter | MIT | Source code in `app/` |
| MoMask (`EricGuo5513/momask-codes`) | MIT (code) | Text-to-Motion engine |
| OpenAI CLIP (`ViT-B/32`) | MIT | Text encoder |
| MoMask HumanML3D Weights | Non-commercial research | Trained on HumanML3D/AMASS |
| Sample Models (`app/samples/`) | CC0 1.0 | From Mesh2Motion Assets (meshes only) |
| Three.js (`app/frontend/vendor/`) | MIT | Local offline 3D viewport |

See [docs/MODELS_AND_LICENSES.md](docs/MODELS_AND_LICENSES.md) for full details.

> **Generated animations are safe for testing and prototypes. Before selling a game with them, check the data licence or replace with library animations.**