"""Offline inference from Lightning checkpoints; no Lightning dependency at runtime."""

import logging
from pathlib import Path

import numpy as np
import soundfile as soundfile
import torch

from industrial_speech_reconstruction.audio import AudioTransform
from industrial_speech_reconstruction.data_management import (
    convert_audio,
    ensure_checkpoint,
    ensure_dataset,
)
from industrial_speech_reconstruction.model import GTCRN8k

LOGGER = logging.getLogger(__name__)


def load_model(checkpoint: Path, device: torch.device) -> GTCRN8k:
    """Load only the model's tensor weights from a Lightning .ckpt file."""
    blob = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = blob.get("state_dict", blob)
    network_state = {
        key.removeprefix("network."): value
        for key, value in state.items()
        if key.startswith("network.")
    }
    if not network_state:
        network_state = {
            key: value
            for key, value in state.items()
            if not key.startswith("audio.") and not key.startswith("loss_fn.")
        }
    model = GTCRN8k()
    model.load_state_dict(network_state, strict=True)
    return model.to(device).eval()


def enhance_audio(model: GTCRN8k, waveform: np.ndarray, device: torch.device) -> np.ndarray:
    transform = AudioTransform().to(device)
    with torch.inference_mode():
        data = torch.from_numpy(np.asarray(waveform, dtype=np.float32)).unsqueeze(0).to(device)
        spectrum = transform.stft(data)
        output = model(spectrum)
        restored = transform.istft(output, length=data.size(-1))
        return restored.squeeze(0).cpu().numpy()


def run_inference(cfg, project_root: Path) -> Path:
    requested = str(cfg.inference.input_audio).strip()
    if requested:
        input_audio = Path(requested).expanduser().resolve()
    else:
        processed_dir = ensure_dataset(cfg, project_root)
        examples = sorted((processed_dir / "test" / "noisy").glob("*.wav"))
        if not examples:
            raise FileNotFoundError("No examples found in test/noisy")
        input_audio = examples[0]
    if not input_audio.is_file():
        raise FileNotFoundError(f"Input WAV not found: {input_audio}")
    checkpoint = project_root / cfg.inference.checkpoint
    ensure_checkpoint(checkpoint, project_root)
    device = torch.device(
        "cuda" if torch.cuda.is_available() and cfg.inference.device != "cpu" else "cpu"
    )
    model = load_model(checkpoint, device)
    waveform, source_rate = soundfile.read(input_audio, dtype="float32")
    waveform = convert_audio(waveform, source_rate, cfg.audio.sample_rate)
    predicted = enhance_audio(model, waveform, device)
    destination = project_root / cfg.inference.output_audio
    destination.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(
        destination, np.clip(predicted, -1.0, 1.0), cfg.audio.sample_rate, subtype="PCM_16"
    )
    LOGGER.info("Enhanced %s -> %s on %s", input_audio, destination, device)
    return destination
