from monai.networks.nets import (
    UNet,
    # UNetPlusPlus,
    AttentionUnet,
    VNet,
    SegResNet,
    DynUNet,
    SwinUNETR,
    
)
from triatt import AttentionUNetDeepSupervision
num_classes = 3
def get_model(model_name):

    if model_name == "unet":

        return UNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=3,
            channels=(32,64,128,256,512),
            strides=(2,2,2,2),
            num_res_units=2
        )

    elif model_name == "attention_unet":

        return AttentionUnet(
            spatial_dims=3,
            in_channels=1,
            out_channels=3,
            channels=(32,64,128,256,512),
            strides=(2,2,2,2)
        )

    elif model_name == "vnet":

        return VNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=3
        )

    elif model_name == "segresnet":

        return SegResNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=3
        )

    elif model_name == "dynunet":

        return DynUNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=3,
            kernel_size=[[3,3,3]]*5,
            strides=[[1,1,1],[2,2,2],[2,2,2],[2,2,2],[2,2,2]],
            upsample_kernel_size=[[2,2,2]]*4
        )

    elif model_name == "swinunetr":

        return SwinUNETR(
            img_size=(128,128,64),
            in_channels=1,
            out_channels=3,
            feature_size=48
        ),
    elif model_name == 'triattention':

        return AttentionUNetDeepSupervision()

    else:
        raise ValueError("Unknown model")