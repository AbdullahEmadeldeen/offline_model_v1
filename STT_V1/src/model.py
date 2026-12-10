"""Small temporal depthwise-separable acoustic model; no training side effects."""

import torch
from torch import nn


class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size=5, dilation=1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, input_channels, (1, kernel_size),
                      padding=(0, dilation * (kernel_size // 2)),
                      dilation=(1, dilation), groups=input_channels),
            nn.ReLU(),
            nn.Conv2d(input_channels, output_channels, 1),
            nn.ReLU(),
        )

    def forward(self, features):
        return self.layers(features)


class AcousticModel(nn.Module):
    """Input [batch, frames, mel_bins]; output logits [frames, batch, classes].

    Classes include a CTC blank at index 0. All other indices are transcript
    characters (including space), to be defined during dataset preparation.
    Symmetric padding requires future context; this baseline is utterance-based.
    """

    def __init__(self, num_classes, mel_bins=40, channels=(64, 96, 128, 128)):
        super().__init__()
        if num_classes < 2 or mel_bins < 1 or len(channels) != 4 or min(channels) < 1:
            raise ValueError("Require >=2 classes, positive mel_bins, and four positive channel widths")
        self.mel_bins = mel_bins
        self.stem = nn.Sequential(
            nn.Conv2d(mel_bins, channels[0], (1, 5), stride=(1, 2), padding=(0, 2)),
            nn.ReLU(),
        )
        self.blocks = nn.ModuleList([
            DepthwiseSeparableBlock(channels[i], channels[i + 1], dilation=dilation)
            for i, dilation in enumerate((1, 2, 4))
        ])
        self.classifier = nn.Conv2d(channels[-1], num_classes, 1)

    @staticmethod
    def output_lengths(input_lengths):
        return (input_lengths + 1) // 2

    @staticmethod
    def mask_padding(features, lengths):
        mask = torch.arange(features.shape[-1], device=features.device)[None, :] < lengths[:, None]
        return features * mask[:, None, None, :]

    def forward(self, features, input_lengths):
        if features.ndim != 3 or features.shape[-1] != self.mel_bins:
            raise ValueError("Expected [batch, frames, mel_bins] features")
        lengths = torch.as_tensor(input_lengths, device=features.device)
        if lengths.dtype not in (torch.int32, torch.int64):
            raise ValueError("Lengths must be integers")
        if lengths.shape != (features.shape[0],) or torch.any(lengths < 1) or torch.any(lengths > features.shape[1]):
            raise ValueError("Provide one valid frame count per utterance")
        x = self.mask_padding(features.transpose(1, 2).unsqueeze(2), lengths)
        lengths = self.output_lengths(lengths)
        x = self.mask_padding(self.stem(x), lengths)
        for block in self.blocks:
            x = self.mask_padding(block(x), lengths)
        logits = self.classifier(x).squeeze(2).permute(2, 0, 1)
        return logits, lengths
