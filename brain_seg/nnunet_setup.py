import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import shutil
import json
import glob

"""
Convert custom dataset:
  head_segmentation_v2/
    FMS0078/
      FMS0078.images.nii
      FMS0078.labels_head.nii
  ...
to nnU-Net v2 raw format:

  /path/to/nnUNet_raw/        # this is nnUNet_raw_data_base/nnUNet_raw_data in your env
    DatasetXXX_HeadSeg/
      dataset.json
      imagesTr/
        FMS0078_0000.nii.gz
      labelsTr/
        FMS0078.nii.gz
      imagesTs/
        ... optional ...
"""

# CHANGE THESE
SOURCE_ROOT = config.BRAIN_SEG_DATA_PATH
NNUNET_RAW = config.NNUNET_RAW
TASK_NAME = "BrainSeg"                            # will become Dataset401_HeadSeg for example
TASK_ID = 401                                    # choose an unused integer ID

# file patterns in your source
IMAGE_SUFFIX = ".images.nii"
LABEL_SUFFIX = ".labels.nii"

def main():
    task_folder_name = f"Dataset{TASK_ID:03d}_{TASK_NAME}"
    task_folder = os.path.join(NNUNET_RAW, task_folder_name)

    imagesTr = os.path.join(task_folder, "imagesTr")
    labelsTr = os.path.join(task_folder, "labelsTr")
    imagesTs = os.path.join(task_folder, "imagesTs")  # optional, can stay empty

    os.makedirs(imagesTr, exist_ok=True)
    os.makedirs(labelsTr, exist_ok=True)
    os.makedirs(imagesTs, exist_ok=True)

    # find all cases in your source directory
    # assumes each subfolder is one case: e.g. head_segmentation_v2/FMS0078/
    case_dirs = [d for d in glob.glob(os.path.join(SOURCE_ROOT, "*")) if os.path.isdir(d)]
    case_ids = []

    for case_dir in case_dirs:
        case_id = os.path.basename(case_dir)
        img_src = os.path.join(case_dir, f"{case_id}{IMAGE_SUFFIX}")
        lbl_src = os.path.join(case_dir, f"{case_id}{LABEL_SUFFIX}")

        if not os.path.isfile(img_src):
            print(f"WARNING: image not found for {case_id}: {img_src}")
            continue
        if not os.path.isfile(lbl_src):
            print(f"WARNING: label not found for {case_id}: {lbl_src}")
            continue

        # nnU-Net naming: imagesTr: CASEID_0000.nii.gz, labelsTr: CASEID.nii.gz
        img_dst = os.path.join(imagesTr, f"{case_id}_0000.nii.gz")
        lbl_dst = os.path.join(labelsTr, f"{case_id}.nii.gz")

        # convert to .nii.gz if needed; if you already have .nii.gz, just copy
        # here we just copy and rely on nnU-Net accepting .nii.gz
        shutil.copyfile(img_src, img_dst)
        shutil.copyfile(lbl_src, lbl_dst)

        case_ids.append(case_id)
        print(f"Copied {case_id}:")
        print(f"  image -> {img_dst}")
        print(f"  label -> {lbl_dst}")

    # create a minimal dataset.json required by nnUNetv2
    dataset_json = {
        "name": TASK_NAME,
        "description": "multi structure segmentation dataset converted from custom format",
        "tensorImageSize": "4D",
        "reference": "",
        "licence": "",
        "release": "1.0",
        "channel_names": {
            "0": "MRI"  # or "MRI" etc., adjust to your modality
        },
        "labels": {
            "background": 0,
            "brain": 1,
            'eCSF': 2,
        },
        "numTraining": len(case_ids),
        "file_ending": ".nii.gz"
    }

    dataset_json_path = os.path.join(task_folder, "dataset.json")
    with open(dataset_json_path, "w") as f:
        json.dump(dataset_json, f, indent=4)

    print(f"\nCreated nnU-Net dataset at: {task_folder}")
    print(f"Number of training cases: {len(case_ids)}")
    print(f"dataset.json written to: {dataset_json_path}")


if __name__ == "__main__":
    main()
