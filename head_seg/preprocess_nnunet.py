from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    CropForegroundd,
    NormalizeIntensityd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    RandScaleIntensityd,
    RandGaussianNoised,
    EnsureTyped,
    ResizeWithPadOrCropd,
        Transposed,

)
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
# From your plans.json 3d_fullres
TARGET_SPACING = (2.0, 0.78125, 0.78125)
PATCH_SIZE = (40, 224, 224)

def get_train_transforms():
    return Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),

        # Orientationd(keys=["image", "label"], axcodes="RAS"),
            Transposed(keys=["image","label"], indices=(0,2,1,3)),


        Spacingd(
            keys=["image", "label"],
            pixdim=TARGET_SPACING,
            mode=("bilinear", "nearest"),
        ),
        CropForegroundd(keys=["image", "label"], source_key="image", margin=4),
        # RandCropByPosNegLabeld(
        #     keys=["image", "label"],
        #     label_key="label",
        #     spatial_size=PATCH_SIZE,
        #     pos=1.0,
        #     neg=1.0,
        #     num_samples=1,
        #     allow_smaller=True,
        # ),
                ResizeWithPadOrCropd(
            keys=["image", "label"],
            spatial_size=(40, 224, 224),
            method="symmetric",
        ),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        RandFlipd(keys=["image", "label"], spatial_axis=[0], prob=0.5),
        RandFlipd(keys=["image", "label"], spatial_axis=[1], prob=0.5),
        RandFlipd(keys=["image", "label"], spatial_axis=[2], prob=0.5),
        RandRotate90d(
            keys=["image", "label"], prob=0.1, spatial_axes=(0, 1)
        ),
        RandRotate90d(
            keys=["image", "label"], prob=0.1, spatial_axes=(1, 2)
        ),
        RandScaleIntensityd(keys="image", factors=0.1, prob=0.3),
        RandGaussianNoised(keys="image", prob=0.2),
        EnsureTyped(keys=["image", "label"]),
    ])


def get_val_transforms():
    return Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
            Transposed(keys=["image","label"], indices=(0,2,1,3)),
        Spacingd(
            keys=["image", "label"],
            pixdim=TARGET_SPACING,
            mode=("bilinear", "nearest"),
        ),
        CropForegroundd(keys=["image", "label"], source_key="image"),
                        ResizeWithPadOrCropd(
            keys=["image", "label"],
            spatial_size=(40, 224, 224),
            method="symmetric",
        ),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        EnsureTyped(keys=["image", "label"]),
    ])