"""Repository paths and deployment configuration; importing creates no files."""
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MIX_DIR = Path(os.environ.get("MIX_DIR", str(DATA_DIR / "MIX")))
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", str(PROJECT_ROOT / "results")))
CHECKPOINT_PATH = Path(os.environ.get(
    "CHECKPOINT_PATH", str(PROJECT_ROOT / "checkpoints/encoder_decoder.pth")))
TILED_PYRAMID_TIF = DATA_DIR / "SAT/ref_tiled_pyramid.tif"
ORIGINAL_TIF = DATA_DIR / "SAT/ref_transparent_mosaic_group1.tif"

# Host/Jetson clients use the external listener. In-cluster clients override this.
KAFKA_BROKER = os.environ.get("KAFKA_BROKER", "localhost:9093")


def default_reference_path():
    return TILED_PYRAMID_TIF if TILED_PYRAMID_TIF.is_file() else ORIGINAL_TIF
