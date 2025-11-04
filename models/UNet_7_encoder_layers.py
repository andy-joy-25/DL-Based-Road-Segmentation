#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import torch
import torch.nn as nn


def Consecutive_Conv_Block(C_in, C_out):
    """
    Creates a Consecutive Convolutional Block (used in U-Net's encoder and decoder layers)

    Arguments:
        C_in: (int) Number of channels in the input image
        C_out (int) Number of channels produced by the convolution
    """

    CC_Block = nn.Sequential(
        nn.Conv2d(C_in, C_out, kernel_size=3, padding="same"),
        nn.BatchNorm2d(num_features=C_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(C_out, C_out, kernel_size=3, padding="same"),
        nn.BatchNorm2d(num_features=C_out),
        nn.ReLU(inplace=True),
    )

    return CC_Block


class UNet(nn.Module):

    """
    Models the 7 (encoder) layer U-Net
    """

    def __init__(self, main_C_in=3, num_classes=1):
        """
        Constructor for the UNet class

        Arguments:
            main_C_in: (int) Number of channels in the main input image
            num_classes: (int) Number of final output classes
        """

        super(UNet, self).__init__()

        self.CC_Block1_Encoder = Consecutive_Conv_Block(main_C_in, C_out=64)
        self.CC_Block2_Encoder = Consecutive_Conv_Block(C_in=64, C_out=128)
        self.CC_Block3_Encoder = Consecutive_Conv_Block(C_in=128, C_out=256)
        self.CC_Block4_Encoder = Consecutive_Conv_Block(C_in=256, C_out=512)
        self.CC_Block5_Encoder = Consecutive_Conv_Block(C_in=512, C_out=1024)
        self.CC_Block6_Encoder = Consecutive_Conv_Block(C_in=1024, C_out=2048)
        self.CC_Block7_Encoder = Consecutive_Conv_Block(C_in=2048, C_out=4096)

        self.MaxPool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Dropout = nn.Dropout(inplace=True)

        self.UpConv1 = nn.ConvTranspose2d(
            in_channels=4096, out_channels=2048, kernel_size=2, stride=2
        )
        self.CC_Block1_Decoder = Consecutive_Conv_Block(C_in=4096, C_out=2048)
        self.UpConv2 = nn.ConvTranspose2d(
            in_channels=2048, out_channels=1024, kernel_size=2, stride=2
        )
        self.CC_Block2_Decoder = Consecutive_Conv_Block(C_in=2048, C_out=1024)
        self.UpConv3 = nn.ConvTranspose2d(
            in_channels=1024, out_channels=512, kernel_size=2, stride=2
        )
        self.CC_Block3_Decoder = Consecutive_Conv_Block(C_in=1024, C_out=512)
        self.UpConv4 = nn.ConvTranspose2d(
            in_channels=512, out_channels=256, kernel_size=2, stride=2
        )
        self.CC_Block4_Decoder = Consecutive_Conv_Block(C_in=512, C_out=256)
        self.UpConv5 = nn.ConvTranspose2d(
            in_channels=256, out_channels=128, kernel_size=2, stride=2
        )
        self.CC_Block5_Decoder = Consecutive_Conv_Block(C_in=256, C_out=128)
        self.UpConv6 = nn.ConvTranspose2d(
            in_channels=128, out_channels=64, kernel_size=2, stride=2
        )
        self.CC_Block6_Decoder = Consecutive_Conv_Block(C_in=128, C_out=64)

        self.output = nn.Conv2d(in_channels=64, out_channels=num_classes, kernel_size=1)

    def forward(self, x):
        """
        Instance Method that implements the forward pass through U-Net

        Arguments:
            x = (torch.Tensor) The input image

        Returns:
            out = (torch.Tensor) The predicted logits
        """

        # Encoder Path
        e_x1 = self.CC_Block1_Encoder(x)
        e_x2 = self.Dropout(self.MaxPool(e_x1))
        e_x3 = self.CC_Block2_Encoder(e_x2)
        e_x4 = self.Dropout(self.MaxPool(e_x3))
        e_x5 = self.CC_Block3_Encoder(e_x4)
        e_x6 = self.Dropout(self.MaxPool(e_x5))
        e_x7 = self.CC_Block4_Encoder(e_x6)
        e_x8 = self.Dropout(self.MaxPool(e_x7))
        e_x9 = self.CC_Block5_Encoder(e_x8)
        e_x10 = self.Dropout(self.MaxPool(e_x9))
        e_x11 = self.CC_Block6_Encoder(e_x10)
        e_x12 = self.Dropout(self.MaxPool(e_x11))
        e_x13 = self.CC_Block7_Encoder(e_x12)

        # Decoder Path
        # Concatenation of upconv. output with the corresponding encoder layer output is affected along the channel-axis
        # [in torch.cat, image = (N, C, H, W) and dim = 1 ==> Channel-Axis (C)]
        u_x1 = self.UpConv1(e_x13)
        u_x2 = self.CC_Block1_Decoder(torch.cat((e_x11, u_x1), dim=1))
        u_x3 = self.Dropout(self.UpConv2(u_x2))
        # The Input Aerial Image (x) has a dimension of 400*400 (H*W)
        # Since 400*400 is not exactly divisible by 2, while doing maxpooling, the 25*25 version of the image (e_x9) gets shrinked to a 12*12 version of the image (e_x10)
        # However, while upconvoluting, the 12*12 version of the image (u_x2) gets upconvoluted to a 24*24 version of the image (u_x3)
        # Clearly, concentenation of e_x9 (25*25) with u_x3 (24*24) will result in a dimension mismatch error
        # Hence, we zero pad u_x3 by 1 on only 1 side of its last 2 dimensions (right side of width and bottom side of height)
        # This makes u_x3 25*25 as desired and then we can concatenate it with e_x9 without any error
        pad_tensor = (0, 1, 0, 1)
        u_x3 = nn.functional.pad(u_x3, pad_tensor, "constant", 0)
        u_x4 = self.CC_Block2_Decoder(torch.cat((e_x9, u_x3), dim=1))
        u_x5 = self.Dropout(self.UpConv3(u_x4))
        u_x6 = self.CC_Block3_Decoder(torch.cat((e_x7, u_x5), dim=1))
        u_x7 = self.Dropout(self.UpConv4(u_x6))
        u_x8 = self.CC_Block4_Decoder(torch.cat((e_x5, u_x7), dim=1))
        u_x9 = self.Dropout(self.UpConv5(u_x8))
        u_x10 = self.CC_Block5_Decoder(torch.cat((e_x3, u_x9), dim=1))
        u_x11 = self.Dropout(self.UpConv6(u_x10))
        u_x12 = self.CC_Block6_Decoder(torch.cat((e_x1, u_x11), dim=1))

        # 1*1 Conv for generating the output logits
        out = self.output(u_x12)

        return out
