import numpy as np
import torch

from industrial_speech_reconstruction.audio import AudioTransform
from industrial_speech_reconstruction.losses import HybridLoss
from industrial_speech_reconstruction.model import GTCRN8k


def test_forward_and_backpropagation():
    network = GTCRN8k()
    transform = AudioTransform()
    audio = torch.randn(1, 1024) * 0.1
    spectrum = transform.stft(audio)
    reconstructed_spectrum = network(spectrum)
    assert reconstructed_spectrum.shape == spectrum.shape
    loss, parts = HybridLoss(transform)(reconstructed_spectrum, spectrum)
    assert torch.isfinite(loss)
    assert set(parts) == {"loss_magnitude", "loss_complex", "loss_si_snr"}
    loss.backward()
    gradients = [parameter.grad for parameter in network.parameters() if parameter.requires_grad]
    assert any(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients if gradient is not None)


def test_audio_stft_roundtrip():
    transform = AudioTransform()
    audio = torch.randn(2, 1600)
    restored = transform.istft(transform.stft(audio), audio.shape[-1])
    assert restored.shape == audio.shape
    assert torch.allclose(audio, restored, atol=1e-5)


def test_model_rejects_wrong_frequency_bins():
    with np.testing.assert_raises(ValueError):
        GTCRN8k()(torch.randn(1, 257, 10, 2))
