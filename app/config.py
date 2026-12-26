from pathlib import Path
import os

APP_NAME = "Anim Maker"
APP_VERSION = "1.0.0"

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
MODELS_DIR = Path(os.environ.get("ANIM_MAKER_MODELS_DIR", ROOT_DIR / "models")).resolve()
OUTPUT_DIR = Path(os.environ.get("ANIM_MAKER_OUTPUT_DIR", ROOT_DIR / "output")).resolve()
DATA_DIR = Path(os.environ.get("ANIM_MAKER_DATA_DIR", APP_DIR / "data")).resolve()
LIBRARY_DIR = DATA_DIR / "library"
UPLOADS_DIR = DATA_DIR / "uploads"
SAMPLES_DIR = APP_DIR / "samples"
FRONTEND_DIR = APP_DIR / "frontend"

MOMASK_DIR = MODELS_DIR / "momask"
MOMASK_T2M_DIR = MOMASK_DIR / "t2m"
CLIP_DIR = MODELS_DIR / "clip"

# Official pretrained model sources from EricGuo5513/momask-codes and OpenAI CLIP
MOMASK_GDRIVE_FILE_ID = "1vXS7SHJBgWPt59wupQ5UUzhFObrnGkQ0"
MOMASK_GDRIVE_URL = f"https://drive.google.com/file/d/{MOMASK_GDRIVE_FILE_ID}/view?usp=sharing"
MOMASK_ZIP_SIZE_BYTES = 188_000_000  # ~180 MiB (~188 MB)

CLIP_MODEL_URL = "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt"
CLIP_MODEL_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
CLIP_SIZE_BYTES = 353_976_522  # ~338 MiB (~354 MB)

TOTAL_MODEL_DOWNLOAD_BYTES = MOMASK_ZIP_SIZE_BYTES + CLIP_SIZE_BYTES  # ~542 MB total

REQUIRED_MOMASK_FILES = [
    MOMASK_T2M_DIR / "length_estimator" / "model" / "finest.tar",
    MOMASK_T2M_DIR / "rvq_nq6_dc512_nc512_noshare_qdp0.2" / "model" / "net_best_fid.tar",
    MOMASK_T2M_DIR / "rvq_nq6_dc512_nc512_noshare_qdp0.2" / "meta" / "mean.npy",
    MOMASK_T2M_DIR / "rvq_nq6_dc512_nc512_noshare_qdp0.2" / "meta" / "std.npy",
    MOMASK_T2M_DIR / "t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns" / "model" / "latest.tar",
    MOMASK_T2M_DIR / "tres_nlayer8_ld384_ff1024_rvq6ns_cdp0.2_sw" / "model" / "net_best_fid.tar",
]

CLIP_MODEL_PATH = CLIP_DIR / "ViT-B-32.pt"

LICENCE_WARNING_TEXT = (
    "Generated animations are safe for testing and prototypes. "
    "Before selling a game with them, check the data licence or replace with library animations."
)

EXPORT_LICENCE_NOTE = (
    "ANIM MAKER - MOTION LICENCE NOTICE\n"
    "==================================\n\n"
    f"{LICENCE_WARNING_TEXT}\n\n"
    "Details:\n"
    "- Code engine: MoMask (EricGuo5513/momask-codes), MIT License.\n"
    "- Text encoder: OpenAI CLIP ViT-B/32, MIT License.\n"
    "- Pretrained weights: Trained on HumanML3D / AMASS motion capture data,\n"
    "  whose data licence is non-commercial research.\n"
    "- Your own character mesh & auto-rigged skeleton remain yours to use.\n"
)

EXAMPLE_PROMPTS = [
    "a person walks forward",
    "a person runs",
    "a man hammers hot metal",
    "a man chops wood with an axe",
    "a woman carries a heavy bucket",
    "a person sits down on a chair",
    "a person waves hello",
    "a person dances happily",
    "a person jumps",
    "a person bows",
]


def ensure_dirs() -> None:
    for d in (MODELS_DIR, OUTPUT_DIR, DATA_DIR, LIBRARY_DIR, UPLOADS_DIR, MOMASK_T2M_DIR, CLIP_DIR):
        d.mkdir(parents=True, exist_ok=True)
