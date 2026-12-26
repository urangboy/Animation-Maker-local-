# Models & Licences

| Component | Source | Code / Weight Licence | Notes |
|---|---|---|---|
| **MoMask** (Text-to-Motion engine) | [EricGuo5513/momask-codes](https://github.com/EricGuo5513/momask-codes) | **MIT License** (Code) | Pretrained weights downloaded only from authors' official link in `prepare/download_models.sh`. |
| **MoMask HumanML3D Weights** | Official Google Drive release in `momask-codes` | **Non-commercial research** (trained on HumanML3D / AMASS) | Safe for testing and prototypes. Check data licence or replace animations before commercial game sales. |
| **OpenAI CLIP (ViT-B/32)** | [openai/CLIP](https://github.com/openai/CLIP) | **MIT License** | Text prompt encoder used by MoMask. |
| **Auto-Rigging & Retargeting** | Inspired by [Mesh2Motion](https://github.com/Mesh2Motion/mesh2motion-app) | **MIT License** | Pure local geometric humanoid landmarking, skinning, and Swing-Twist retargeting. |
| **Sample Characters** | [Mesh2Motion Assets](https://github.com/Mesh2Motion/mesh2motion-assets) | **CC0 1.0 Public Domain** | `mannequin_rigged.glb` and `humanoid_unrigged.glb` only (no bundled animations). |
| **Three.js + Loaders/Exporters** | [mrdoob/three.js](https://github.com/mrdoob/three.js) | **MIT License** | Vendored locally in `app/frontend/vendor/three/` for 100% offline 3D viewport. |

## Important Motion Data Licence Notice

> **Generated animations are safe for testing and prototypes. Before selling a game with them, check the data licence or replace with library animations.**

This warning is permanently shown inside Anim Maker and written beside every `.glb` and `.bvh` export as `*_license.txt`.
