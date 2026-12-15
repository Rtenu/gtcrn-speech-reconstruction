"""GTCRN, adapted from the MIT-licensed Xiaobin-Rong/gtcrn architecture.

Original model: https://github.com/Xiaobin-Rong/gtcrn/blob/main/gtcrn.py
This independent, readable adaptation keeps all blocks and their dimensions except
ERB frequency compression and width of the two DPGRNN blocks for 8 kHz/256 FFT.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as functional


class ERB(nn.Module):
    """Fixed projection between linear FFT bins and perceptual ERB bands."""

    def __init__(self, low_bands: int, erb_bands: int, n_fft: int, sample_rate: int):
        super().__init__()
        self.low_bands = low_bands
        freq_bins = n_fft // 2 + 1
        low_hz = low_bands * sample_rate / n_fft
        erb_min = 21.4 * np.log10(1.0 + 0.00437 * low_hz)
        erb_max = 21.4 * np.log10(1.0 + 0.00437 * sample_rate / 2.0)
        points = np.linspace(erb_min, erb_max, erb_bands)
        hz = (np.power(10.0, points / 21.4) - 1.0) / 0.00437
        indices = np.rint(hz / sample_rate * n_fft).astype(np.int32)
        bank = np.zeros((erb_bands, freq_bins), dtype=np.float32)
        for band in range(erb_bands):
            if band == 0:
                left, right = indices[0], indices[1]
                for bin_index in range(left, right):
                    bank[band, bin_index] = (right - bin_index) / max(right - left, 1)
            elif band == erb_bands - 1:
                left, right = indices[-2], indices[-1]
                for bin_index in range(left, right + 1):
                    bank[band, bin_index] = 1.0 - bank[band - 1, bin_index]
            else:
                left, middle, right = indices[band - 1 : band + 2]
                for bin_index in range(left, middle):
                    bank[band, bin_index] = (bin_index - left) / max(middle - left, 1)
                for bin_index in range(middle, right):
                    bank[band, bin_index] = (right - bin_index) / max(right - middle, 1)
        weights = torch.from_numpy(np.abs(bank[:, low_bands:]))
        self.analysis = nn.Linear(freq_bins - low_bands, erb_bands, bias=False)
        self.synthesis = nn.Linear(erb_bands, freq_bins - low_bands, bias=False)
        self.analysis.weight = nn.Parameter(weights, requires_grad=False)
        self.synthesis.weight = nn.Parameter(
            weights.transpose(0, 1).contiguous(), requires_grad=False
        )

    def compress(self, spectrum: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [spectrum[..., : self.low_bands], self.analysis(spectrum[..., self.low_bands :])],
            dim=-1,
        )

    def expand(self, features: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [features[..., : self.low_bands], self.synthesis(features[..., self.low_bands :])],
            dim=-1,
        )


class SFE(nn.Module):
    """Frequency-neighborhood feature extraction without learned parameters."""

    def __init__(self, kernel_size: int = 3):
        super().__init__()
        self.kernel_size = kernel_size
        self.unfold = nn.Unfold((1, kernel_size), padding=(0, (kernel_size - 1) // 2))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, channels, time, frequency = features.shape
        return self.unfold(features).reshape(batch, channels * self.kernel_size, time, frequency)


class TRA(nn.Module):
    """Original temporal recurrent attention (causal unidirectional GRU)."""

    def __init__(self, channels: int):
        super().__init__()
        self.gru = nn.GRU(channels, 2 * channels, batch_first=True)
        self.proj = nn.Linear(2 * channels, channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        energy = features.square().mean(dim=-1).transpose(1, 2)
        weights = torch.sigmoid(self.proj(self.gru(energy)[0]))
        return features * weights.transpose(1, 2).unsqueeze(-1)


class ConvBlock(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        stride: int = 2,
        groups: int = 1,
        transpose: bool = False,
        final: bool = False,
    ):
        super().__init__()
        conv_class = nn.ConvTranspose2d if transpose else nn.Conv2d
        self.conv = conv_class(
            input_channels, output_channels, (1, 5), (1, stride), (0, 2), groups=groups
        )
        self.norm = nn.BatchNorm2d(output_channels)
        self.activation = nn.Tanh() if final else nn.PReLU()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.activation(self.norm(self.conv(features)))


class GTConvBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, transpose: bool = False):
        super().__init__()
        self.padding_past = (3 - 1) * dilation
        conv_class = nn.ConvTranspose2d if transpose else nn.Conv2d
        self.sfe = SFE(3)
        self.mix1 = conv_class(channels // 2 * 3, 16, 1)
        self.bn1 = nn.BatchNorm2d(16)
        self.act1 = nn.PReLU()
        self.depthwise = conv_class(
            16,
            16,
            (3, 3),
            stride=(1, 1),
            padding=(self.padding_past if transpose else 0, 1),
            dilation=(dilation, 1),
            groups=16,
        )
        self.bn2 = nn.BatchNorm2d(16)
        self.act2 = nn.PReLU()
        self.mix2 = conv_class(16, channels // 2, 1)
        self.bn3 = nn.BatchNorm2d(channels // 2)
        self.attention = TRA(channels // 2)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        first, second = torch.chunk(features, 2, dim=1)
        first = self.act1(self.bn1(self.mix1(self.sfe(first))))
        # Preserve causal padding convention of upstream encoder; decoder
        # uses ConvTranspose2d padding to recover exactly the input time axis.
        first = functional.pad(first, (0, 0, self.padding_past, 0))
        first = self.act2(self.bn2(self.depthwise(first)))
        first = self.attention(self.bn3(self.mix2(first)))
        # ShuffleNetV2 channel interleaving, identical ordering to upstream.
        return torch.stack((first, second), dim=2).flatten(1, 2)


class GroupedRNN(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, bidirectional: bool = False):
        super().__init__()
        self.first = nn.GRU(
            input_size // 2, hidden_size // 2, batch_first=True, bidirectional=bidirectional
        )
        self.second = nn.GRU(
            input_size // 2, hidden_size // 2, batch_first=True, bidirectional=bidirectional
        )

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        first, second = torch.chunk(sequence, 2, dim=-1)
        return torch.cat((self.first(first)[0], self.second(second)[0]), dim=-1)


class DPGRNN(nn.Module):
    def __init__(self, channels: int, width: int):
        super().__init__()
        self.channels = channels
        self.width = width
        self.intra = GroupedRNN(channels, channels // 2, bidirectional=True)
        self.intra_fc = nn.Linear(channels, channels)
        self.intra_ln = nn.LayerNorm((width, channels), eps=1e-8)
        self.inter = GroupedRNN(channels, channels)
        self.inter_fc = nn.Linear(channels, channels)
        self.inter_ln = nn.LayerNorm((width, channels), eps=1e-8)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, channels, time, width = features.shape
        spectrum = features.permute(0, 2, 3, 1)
        intra_seq = spectrum.reshape(batch * time, width, channels)
        intra_out = self.intra_fc(self.intra(intra_seq)).reshape(batch, time, width, channels)
        spectrum = spectrum + self.intra_ln(intra_out)
        temporal = spectrum.permute(0, 2, 1, 3)
        inter_seq = temporal.reshape(batch * width, time, channels)
        inter_out = self.inter_fc(self.inter(inter_seq)).reshape(batch, width, time, channels)
        inter_out = inter_out.permute(0, 2, 1, 3)
        return (spectrum + self.inter_ln(inter_out)).permute(0, 3, 1, 2)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                ConvBlock(9, 16),
                ConvBlock(16, 16, groups=2),
                GTConvBlock(16, dilation=1),
                GTConvBlock(16, dilation=2),
                GTConvBlock(16, dilation=5),
            ]
        )

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        skip_features = []
        for layer in self.layers:
            features = layer(features)
            skip_features.append(features)
        return features, skip_features


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                GTConvBlock(16, dilation=5, transpose=True),
                GTConvBlock(16, dilation=2, transpose=True),
                GTConvBlock(16, dilation=1, transpose=True),
                ConvBlock(16, 16, groups=2, transpose=True),
                ConvBlock(16, 2, transpose=True, final=True),
            ]
        )

    def forward(self, features: torch.Tensor, skip_features: list[torch.Tensor]) -> torch.Tensor:
        for layer, skip in zip(self.layers, reversed(skip_features)):
            features = layer(features + skip)
        return features


class GTCRN8k(nn.Module):
    """GTCRN spectrum [B,129,T,2] -> enhanced spectrum [B,129,T,2].

    Original 16k: n_fft=512, 65 low+64 ERB, width=33.
    8k adaptation: n_fft=256, 33 low+32 ERB, width=17.
    All learnable convolution/recurrent/attention blocks remain unchanged.
    """

    def __init__(
        self, n_fft: int = 256, sample_rate: int = 8000, low_bands: int = 33, erb_bands: int = 32
    ):
        super().__init__()
        if (n_fft, sample_rate, low_bands, erb_bands) != (256, 8000, 33, 32):
            raise ValueError("GTCRN8k requires the validated configuration 256/8000/33/32")
        self.n_fft = n_fft
        self.erb = ERB(low_bands, erb_bands, n_fft, sample_rate)
        self.sfe = SFE(3)
        self.encoder = Encoder()
        self.dpgrnn1 = DPGRNN(16, 17)
        self.dpgrnn2 = DPGRNN(16, 17)
        self.decoder = Decoder()

    def forward(self, spectrum: torch.Tensor) -> torch.Tensor:
        if (
            spectrum.ndim != 4
            or spectrum.shape[1] != self.n_fft // 2 + 1
            or spectrum.shape[-1] != 2
        ):
            raise ValueError("Expected input [batch, 129, time, 2]")
        original = spectrum.permute(0, 3, 2, 1)
        real, imaginary = original[:, 0], original[:, 1]
        magnitude = torch.sqrt(real.square() + imaginary.square() + 1e-12)
        features = torch.stack((magnitude, real, imaginary), dim=1)
        features = self.sfe(self.erb.compress(features))
        features, skips = self.encoder(features)
        features = self.dpgrnn2(self.dpgrnn1(features))
        mask = self.erb.expand(self.decoder(features, skips))
        enhanced_real = original[:, 0] * mask[:, 0] - original[:, 1] * mask[:, 1]
        enhanced_imag = original[:, 1] * mask[:, 0] + original[:, 0] * mask[:, 1]
        return torch.stack((enhanced_real, enhanced_imag), dim=-1).permute(0, 2, 1, 3)
