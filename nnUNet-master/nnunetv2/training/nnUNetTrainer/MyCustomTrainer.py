from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.network_initialization import InitWeights_He
from nnunetv2.training.nnUNetTrainer.architectures.triatt import AttentionUNetDeepSupervision  # import your network
from typing import Union, List, Tuple
import torch.nn as nn

#nnUNetv2_train 401 3d_fullres 0 -tr MyCustomTrainer
    
class MyCustomTrainer(nnUNetTrainer):
    def initialize(self):
        super().initialize()

        # ✅ enforce training length
        self.num_epochs = 100
        # self.num_iterations_per_epoch = 150
        # self.num_val_iterations_per_epoch = 20
        self.initial_lr = 1e-3

    def configure_torch_compile(self):
        self.network_torch_compile = False
    @staticmethod
    def build_network_architecture(
        architecture_class_name: str,
        arch_init_kwargs: dict,
        arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True
    ) -> nn.Module:
        # IGNORE the first 3 args (nnUNet plans params) - just use your network!
        print('num classes from nnunet', num_output_channels)
        print(arch_init_kwargs)
        strides = arch_init_kwargs['strides']
        network = AttentionUNetDeepSupervision(
            in_ch=num_input_channels,
            num_classes=num_output_channels,
            strides=strides
        )
        if enable_deep_supervision:
            # Your network already returns 4 outputs - perfect!
            pass
        network.apply(InitWeights_He())
        return network