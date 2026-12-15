"""Author-inspired hybrid spectral and waveform loss for GTCRN."""

import torch
from torch import nn
from torch.nn import functional as functional

from industrial_speech_reconstruction.audio import AudioTransform


class HybridLoss(nn.Module):
    """Scale of components matches upstream loss.py: 30 RI + 70 magnitude + SI-SNR."""

    def __init__(self, audio: AudioTransform):
        super().__init__()
        self.audio = audio

    def forward(self, predicted: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict]:
        predicted_complex = torch.view_as_complex(predicted.contiguous())
        target_complex = torch.view_as_complex(target.contiguous())
        predicted_mag = predicted_complex.abs().clamp_min(1e-6)
        target_mag = target_complex.abs().clamp_min(1e-6)
        magnitude_loss = functional.mse_loss(predicted_mag.pow(0.3), target_mag.pow(0.3))
        predicted_compressed = predicted / predicted_mag.pow(0.7).unsqueeze(-1)
        target_compressed = target / target_mag.pow(0.7).unsqueeze(-1)
        complex_loss = functional.mse_loss(predicted_compressed[..., 0], target_compressed[..., 0])
        complex_loss += functional.mse_loss(predicted_compressed[..., 1], target_compressed[..., 1])
        length = self.audio.hop_length * (predicted.shape[2] - 1)
        estimated = self.audio.istft(predicted, length=length)
        reference = self.audio.istft(target, length=length)
        projection = (
            (estimated * reference).sum(dim=-1, keepdim=True)
            / reference.square().sum(dim=-1, keepdim=True).clamp_min(1e-8)
        ) * reference
        ratio = (projection.square().sum(dim=-1) + 1e-8) / (
            (estimated - projection).square().sum(dim=-1) + 1e-8
        )
        si_snr_loss = -torch.log10(ratio + 1e-8).mean()
        total = 30.0 * complex_loss + 70.0 * magnitude_loss + si_snr_loss
        return total, {
            "loss_magnitude": magnitude_loss.detach(),
            "loss_complex": complex_loss.detach(),
            "loss_si_snr": si_snr_loss.detach(),
        }
