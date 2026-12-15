"""Consistent 8 kHz waveform ↔ complex STFT transformations."""

import torch
from torch import nn


class AudioTransform(nn.Module):
    def __init__(self, sample_rate: int = 8000, n_fft: int = 256, hop_length: int = 128):
        super().__init__()
        if (sample_rate, n_fft, hop_length) != (8000, 256, 128):
            raise ValueError("This GTCRN adaptation was designed for 8000/256/128")
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        # Original GTCRN uses sqrt-Hann; keep window out of state_dict.
        self.register_buffer("window", torch.hann_window(n_fft).sqrt(), persistent=False)

    def stft(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim != 2:
            raise ValueError("Expected waveform of shape [batch, samples]")
        complex_spectrum = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            return_complex=True,
        )
        return torch.view_as_real(complex_spectrum)

    def istft(self, spectrum: torch.Tensor, length: int) -> torch.Tensor:
        return torch.istft(
            torch.view_as_complex(spectrum.contiguous()),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            length=length,
        )
