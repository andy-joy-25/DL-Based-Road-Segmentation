import torch

from ._deeplab import (
    convert_to_separable_conv,
    set_bn_momentum,
    _SimpleSegmentationModel,
)
from .deeplabv3plus import _load_model
from .spin import spin


class DeepLabV3WithSPIN(_SimpleSegmentationModel):
    """
    Custom DeepLabV3 with SPIN module.
    Combines DeeplabV3 backbone, SPIN module, and classification head.
    """

    def __init__(self, backbone, spin_module, classifier):
        super(DeepLabV3WithSPIN, self).__init__(backbone, classifier)
        self.spin_low_level, self.spin_out = spin_module

    def forward(self, x):
        """
        Forward pass logic.
        Apply DeeplabV3 backbone, SPIN module, and classification head.

        Args:
            x (torch.Tensor): Input image.
        Returns:
            x (torch.Tensor): Predicted logits.
        """
        input_shape = x.shape[-2:]

        # Apply DeeplabV3 backbone
        features = self.backbone(x)

        # Apply SPIN module to both low_level and out features from DeeplabV3
        features["low_level"] = self.spin_low_level(features["low_level"])
        features["out"] = self.spin_out(features["out"])

        # Apply classification head
        x = self.classifier(features)

        # Upsample to original input size
        x = torch.nn.functional.interpolate(
            x, size=input_shape, mode="bilinear", align_corners=False
        )
        return x


def fetch_deeplabv3_with_spin(output_stride=8, num_classes=1, atrous_conv=False):
    """
    Fetch a DeepLabV3 model with SPIN module.

    Args:
        output_stride (int): Output stride for deeplab.
        num_classes (int): Number of classes.
        atrous_conv (bool): If True, use atrous convolutions.
    Returns:
        model (DeepLabV3WithSPIN): Custom DeepLabV3 model with SPIN module.
    """
    # Set up DeeplabV3 model
    deeplabv3 = _load_model(
        "deeplabv3plus",
        "resnet101",
        num_classes,
        output_stride=output_stride,
        pretrained_backbone=True,
    )

    # Set up SPIN module
    spin_low_level = spin(planes=256, ratio=2)
    spin_out = spin(planes=2048, ratio=2)

    # Activate atrous conv if needed
    if atrous_conv:
        convert_to_separable_conv(deeplabv3.classifier)

    # Set momentum
    set_bn_momentum(deeplabv3.backbone, momentum=0.01)

    # Create the final model by combining DeeplabV3 backbone, SPIN, and classification head
    return DeepLabV3WithSPIN(
        deeplabv3.backbone, (spin_low_level, spin_out), deeplabv3.classifier
    )
