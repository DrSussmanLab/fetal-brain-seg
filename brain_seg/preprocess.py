from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Spacingd,
    Orientationd,
    ScaleIntensityRangePercentilesd,
    RandRotate90d,
    RandAdjustContrastd,
    RandShiftIntensityd,
    EnsureTyped,
    RandFlipd,
    RandCropByPosNegLabeld,
    Transposed,
    SpatialPadd,
    Resized,
    CropForegroundd
)
import torch
from monai.transforms import Lambda

from monai.transforms import MapTransform, Compose

class PrintShape(MapTransform):
    def __init__(self, keys, name=""):
        super().__init__(keys)
        self.name = name

    def __call__(self, data):
        for key in self.keys:
            print(f"{self.name} - {key} shape: {data[key].shape}")
        return data

train_transforms = Compose([
    LoadImaged(keys=["image","label"]),
    # PrintShape(keys=["image","label"], name="after LoadImaged"),
    
    EnsureChannelFirstd(keys=["image","label"]),
    # PrintShape(keys=["image","label"], name="after EnsureChannelFirstd"),
    
    Transposed(keys=["image","label"], indices=(0,1,3,2)),
    # PrintShape(keys=["image","label"], name="after Transposed"),
    
    CropForegroundd(keys=["image","label"], source_key="image", 
                    margin=5, allow_smaller=True),
    Resized(keys=["image","label"], 
            spatial_size=(128, 128, 64),
            mode=("bilinear","nearest")),
                # PrintShape(keys=["image"], name="after Resize Scaling"),

    

                                    # PrintShape(keys=["image"], name="after crop foreground Scaling"),
    SpatialPadd(keys=["image", "label"], spatial_size=(128, 128, 64)),
    # PrintShape(keys=["image"], name="after spatial pad Scaling"),


    
    ScaleIntensityRangePercentilesd(
        keys="image",
        lower=0.5,
        upper=99.5,
        b_min=0,
        b_max=1,
        clip=True
    ),
    # PrintShape(keys=["image"], name="after Intensity Scaling"),
    
    
    RandFlipd(keys=["image","label"], spatial_axis=[0], prob=0.5),
    RandFlipd(keys=["image","label"], spatial_axis=[2], prob=0.5),
    RandAdjustContrastd(keys="image", prob=0.3, gamma=(0.9,1.1)),
    RandShiftIntensityd(keys="image", offsets=0.03, prob=0.3),
        EnsureTyped(
        keys=["image"],
        dtype=torch.float32,
        track_meta=True
    ),
    EnsureTyped(
        keys=["label"],
        dtype=torch.int64,      # ← CRITICAL: integer class indices, NOT float
        track_meta=True
    ),
    # PrintShape(keys=["image","label"], name="final output")
])

val_transforms = Compose([

    LoadImaged(keys=["image","label"]),
    EnsureChannelFirstd(keys=["image","label"]),

    Transposed(keys=["image", "label"], indices=(0, 1, 3, 2)),

 Resized(keys=["image","label"], 
            spatial_size=(128, 128, 64),
            mode=("bilinear","nearest")),
                # PrintShape(keys=["image"], name="after Resize Scaling"),

    
    # Optional: nnU-Net style foreground crop
    # CropForegroundd(keys=["image","label"], source_key="image", 
    #                 margin=5, allow_smaller=True),
                                    # PrintShape(keys=["image"], name="after crop foreground Scaling"),
    SpatialPadd(keys=["image", "label"], spatial_size=(128, 128, 64)),
    # PrintShape(keys=["image"], name="after spatial pad Scaling"),
    ScaleIntensityRangePercentilesd(
        keys="image",
        lower=0.5,
        upper=99.5,
        b_min=0,
        b_max=1,
        clip=True
    ),

        EnsureTyped(
        keys=["image"],
        dtype=torch.float32,
        track_meta=True
    ),
    EnsureTyped(
        keys=["label"],
        dtype=torch.int64,     
        track_meta=True
    ),
])
