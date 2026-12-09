import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(os.environ.get("GRUP1_PROJECT", REPO_ROOT))
NNUNET_ROOT = Path(os.environ.get("GRUP1_NNUNET", PROJECT_ROOT / "nnUNet"))
ATLAS_TRAINING = Path(os.environ.get("GRUP1_ATLAS_TRAINING", PROJECT_ROOT / "data" / "ATLAS" / "Training"))
WAB_RESULTS = Path(os.environ.get("GRUP1_WAB_RESULTS", PROJECT_ROOT / "results" / "ARC_WAB_AQ"))
