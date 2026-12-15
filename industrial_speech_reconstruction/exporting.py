"""Optional ONNX export of the trained spectral GTCRN module."""

import logging
from pathlib import Path

import torch

from industrial_speech_reconstruction.data_management import ensure_checkpoint
from industrial_speech_reconstruction.inference import load_model

LOGGER = logging.getLogger(__name__)


def export_onnx(cfg, project_root: Path) -> Path:
    checkpoint = project_root / cfg.export.checkpoint
    ensure_checkpoint(checkpoint, project_root)
    model = load_model(checkpoint, torch.device("cpu"))
    destination = project_root / cfg.export.onnx_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    example = torch.randn(1, cfg.audio.n_fft // 2 + 1, cfg.export.frames, 2)
    # Export STFT and inverse STFT separately: the ONNX graph has real+imag
    # spectral inputs/outputs as in the original upstream gtcrn.py.
    torch.onnx.export(
        model,
        example,
        str(destination),
        input_names=["noisy_spectrum"],
        output_names=["enhanced_spectrum"],
        opset_version=cfg.export.opset,
        dynamo=False,
        dynamic_axes={
            "noisy_spectrum": {0: "batch", 2: "frames"},
            "enhanced_spectrum": {0: "batch", 2: "frames"},
        },
    )
    LOGGER.info("ONNX model saved to %s", destination)
    return destination
