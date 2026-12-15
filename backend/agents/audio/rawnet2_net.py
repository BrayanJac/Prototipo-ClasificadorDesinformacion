"""RawNet2 (arquitectura mejorada) para deteccion de audio sintetico.

Port fiel al checkpoint ``caa-speech-detection-asvspoof2019/rawnet2``
(``best.pt``) usado en este proyecto. El state dict define:
- ``sinc`` (SincConv), ``front_bn``
- ``blocks`` (6 bloques residuales con FMS)
- ``pre_gru_bn``, ``gru``, ``fc``, ``classifier``

Entrada: waveform (B, T) float32 a 16 kHz, T = 64000.
Salida: logits (B, 2); indice 0 = spoof/sintetico.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SincConv(nn.Module):
    @staticmethod
    def to_mel(hz: Any) -> Any:
        return 2595 * np.log10(1 + hz / 700)

    @staticmethod
    def to_hz(mel: Any) -> Any:
        return 700 * (10 ** (mel / 2595) - 1)

    def __init__(
        self,
        out_channels: int = 128,
        kernel_size: int = 129,
        sample_rate: int = 16000,
        in_channels: int = 1,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = False,
        groups: int = 1,
        min_low_hz: int = 30,
        min_band_hz: int = 50,
    ) -> None:
        super().__init__()
        if in_channels != 1:
            raise ValueError("SincConv only supports one input channel")
        if kernel_size % 2 == 0:
            kernel_size += 1
        if bias:
            raise ValueError("SincConv does not support bias.")
        if groups > 1:
            raise ValueError("SincConv does not support groups.")

        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.sample_rate = sample_rate
        self.min_low_hz = min_low_hz
        self.min_band_hz = min_band_hz

        low_hz = 30
        high_hz = self.sample_rate / 2 - (self.min_low_hz + self.min_band_hz)
        mel = np.linspace(self.to_mel(low_hz), self.to_mel(high_hz), self.out_channels + 1)
        hz = self.to_hz(mel)

        self.low_hz_ = nn.Parameter(torch.Tensor(hz[:-1]).view(-1, 1))
        self.band_hz_ = nn.Parameter(torch.Tensor(np.diff(hz)).view(-1, 1))

        n_lin = torch.linspace(0, (self.kernel_size / 2) - 1, steps=int(self.kernel_size / 2))
        window = 0.54 - 0.46 * torch.cos(2 * math.pi * n_lin / self.kernel_size)
        n = (self.kernel_size - 1) / 2.0
        n_axis = 2 * math.pi * torch.arange(-n, 0).view(1, -1) / self.sample_rate
        self.register_buffer("n_axis", n_axis)
        self.register_buffer("window", window)

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        low = self.min_low_hz + torch.abs(self.low_hz_)
        high = torch.clamp(
            low + self.min_band_hz + torch.abs(self.band_hz_),
            self.min_low_hz,
            self.sample_rate / 2,
        )
        band = (high - low)[:, 0]

        f_times_t_low = torch.matmul(low, self.n_axis)
        f_times_t_high = torch.matmul(high, self.n_axis)
        band_pass_left = (
            (torch.sin(f_times_t_high) - torch.sin(f_times_t_low)) / (self.n_axis / 2)
        ) * self.window
        band_pass_center = 2 * band.view(-1, 1)
        band_pass_right = torch.flip(band_pass_left, dims=[1])
        band_pass = torch.cat([band_pass_left, band_pass_center, band_pass_right], dim=1)
        band_pass = band_pass / (2 * band[:, None])
        filters = band_pass.view(self.out_channels, 1, self.kernel_size).to(waveforms.device)
        return F.conv1d(
            waveforms,
            filters,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            bias=None,
            groups=1,
        )


class FMS(nn.Module):
    def __init__(self, nb_dim: int, do_add: bool = True, do_mul: bool = True) -> None:
        super().__init__()
        self.fc = nn.Linear(nb_dim, nb_dim)
        self.sig = nn.Sigmoid()
        self.do_add = do_add
        self.do_mul = do_mul

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.adaptive_avg_pool1d(x, 1).view(x.size(0), -1)
        y = self.sig(self.fc(y)).view(x.size(0), x.size(1), -1)
        if self.do_mul:
            x = x * y
        if self.do_add:
            x = x + y
        return x


class ResidualBlock(nn.Module):
    def __init__(self, nb_filts: list[int], first: bool = False) -> None:
        super().__init__()
        self.first = first
        if not self.first:
            self.bn1 = nn.BatchNorm1d(num_features=nb_filts[0])
        self.lrelu_keras = nn.LeakyReLU(negative_slope=0.3)
        self.conv1 = nn.Conv1d(nb_filts[0], nb_filts[1], kernel_size=3, padding=1, stride=1)
        self.bn2 = nn.BatchNorm1d(num_features=nb_filts[1])
        self.conv2 = nn.Conv1d(nb_filts[1], nb_filts[1], padding=1, kernel_size=3, stride=1)
        if nb_filts[0] != nb_filts[1]:
            self.shortcut = nn.Conv1d(nb_filts[0], nb_filts[1], padding=0, kernel_size=1, stride=1)
        self.mp = nn.MaxPool1d(3)
        self.fms = FMS(nb_dim=nb_filts[1], do_add=True, do_mul=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = x if self.first else self.lrelu_keras(self.bn1(x))
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.lrelu_keras(out)
        out = self.conv2(out)
        if hasattr(self, "shortcut"):
            identity = self.shortcut(identity)
        out += identity
        out = self.mp(out)
        return self.fms(out)


class RawNet2(nn.Module):
    def __init__(self, d_args: dict[str, Any]) -> None:
        super().__init__()
        self.sinc = SincConv(
            out_channels=d_args["filts"][0],
            kernel_size=d_args["first_conv"],
            in_channels=d_args["in_channels"],
        )
        self.front_bn = nn.BatchNorm1d(num_features=d_args["filts"][0])
        self.blocks = nn.Sequential(
            ResidualBlock(nb_filts=d_args["filts"][1]),
            ResidualBlock(nb_filts=d_args["filts"][2]),
            ResidualBlock(nb_filts=d_args["filts"][3]),
            ResidualBlock(nb_filts=d_args["filts"][4]),
            ResidualBlock(nb_filts=d_args["filts"][4]),
            ResidualBlock(nb_filts=d_args["filts"][4]),
        )
        self.pre_gru_bn = nn.BatchNorm1d(num_features=d_args["filts"][4][1])
        self.gru = nn.GRU(
            input_size=d_args["filts"][4][1],
            hidden_size=d_args["gru_node"],
            num_layers=1,
            batch_first=True,
        )
        self.fc = nn.Linear(in_features=d_args["gru_node"], out_features=d_args["gru_node"])
        self.relu = nn.ReLU()
        self.classifier = nn.Linear(
            in_features=d_args["gru_node"], out_features=d_args["nb_classes"], bias=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nb_samp, len_seq = x.shape
        x = x.view(nb_samp, 1, len_seq)
        x = self.sinc(x)
        x = F.max_pool1d(torch.abs(x), 3)
        x = self.front_bn(x)
        x = F.selu(x)
        x = self.blocks(x)
        x = self.pre_gru_bn(x)
        x = F.selu(x)
        x = x.permute(0, 2, 1)
        self.gru.flatten_parameters()
        x, _ = self.gru(x)
        x = x[:, -1, :]
        x = self.fc(x)
        x = self.relu(x)
        return self.classifier(x)


RAWNET2_CONFIG: dict[str, Any] = {
    "filts": [128, [128, 128], [128, 128], [128, 512], [512, 512]],
    "first_conv": 129,
    "in_channels": 1,
    "gru_node": 1024,
    "nb_classes": 2,
    "nb_samp": 64000,
    "sample_rate": 16000,
}


def load_rawnet2(checkpoint_path: str, device: str = "cpu") -> RawNet2:
    """Carga ``best.pt`` y devuelve el modelo en modo evaluacion."""

    model = RawNet2(RAWNET2_CONFIG)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = dict(ckpt["model_state_dict"])
        state_dict.pop("class_weights", None)
    elif isinstance(ckpt, dict) and "model" in ckpt:
        state_dict = ckpt["model"]
    else:
        state_dict = ckpt
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    model.to(device)
    return model
