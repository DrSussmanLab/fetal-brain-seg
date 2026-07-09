import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import json
import subprocess
import numpy as np

# =========================
# PATHS
# =========================
DATASET_NAME = config.BRAIN_DATASET_NAME
FOLD = 0

GT_FOLDER = os.path.join(config.NNUNET_RAW, DATASET_NAME, f"labelsVal_fold{FOLD}")
PRED_FOLDER = os.path.join(
    config.NNUNET_RESULTS,
    DATASET_NAME,
    f"MyCustomTrainer__nnUNetPlans__3d_fullres/fold_{FOLD}/validation",
)
DJFILE = os.path.join(config.NNUNET_RAW, DATASET_NAME, "dataset.json")
PFILE = os.path.join(config.NNUNET_PREPROCESSED, DATASET_NAME, "nnUNetPlans.json")
SUMMARY_JSON = os.path.join(PRED_FOLDER, "summary.json")

# =========================
# RUN nnUNetv2_evaluate_folder
# =========================
cmd = [
    "nnUNetv2_evaluate_folder",
    GT_FOLDER,
    PRED_FOLDER,
    "-djfile", DJFILE,
    "-pfile", PFILE,
    "-o", SUMMARY_JSON
]

print("Running nnUNetv2_evaluate_folder...")
subprocess.run(cmd, check=True)
print(f"Evaluation finished. Summary saved to {SUMMARY_JSON}")

# =========================
# READ METRICS FROM summary.json
# =========================
with open(SUMMARY_JSON, "r") as f:
    summary = json.load(f)

# summary contains per-class and overall metrics
# Example: summary['results']['Dice'] for Dice, etc.
results = summary.get("results", {})

print("\n===== EVALUATION METRICS =====")
for metric_name, values in results.items():
    if isinstance(values, dict):
        # per-class metrics
        for cls, val in values.items():
            print(f"{metric_name} (class {cls}): {val:.4f}")
    else:
        # overall metrics
        print(f"{metric_name}: {values:.4f}")

# Optional: compute mean and std if needed