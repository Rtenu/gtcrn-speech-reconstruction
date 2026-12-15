import json
from pathlib import Path

import numpy as np
import soundfile as soundfile

from industrial_speech_reconstruction.data_management import (
    convert_audio,
    preprocess_dataset,
    speaker_split,
)
from industrial_speech_reconstruction.dataset import PairedSpeechDataset


def test_resample_16k_to_8k():
    signal = np.sin(np.arange(16000) * 2 * np.pi * 440 / 16000)
    output = convert_audio(signal, 16000, 8000)
    assert output.shape == (8000,)
    assert np.isfinite(output).all()


def test_speaker_split_disjoint():
    names = [f"p{i:03d}_001" for i in range(10)]
    training, validation = speaker_split(names, seed=42, validation_fraction=0.2)
    assert not (training & validation)
    assert len(training) == 8
    assert len(validation) == 2


def _save_pair(raw: Path, group: str, speaker: str):
    for flavor in ("clean", "noisy"):
        folder_name = (
            f"{flavor}_trainset_28spk_wav" if group == "train" else f"{flavor}_testset_wav"
        )
        dest = raw / folder_name
        dest.mkdir(parents=True, exist_ok=True)
        waveform = np.sin(np.arange(16000) * 2 * np.pi * 440 / 16000).astype("float32") * 0.1
        soundfile.write(dest / f"{speaker}_001.wav", waveform, 16000)


def test_preprocess_and_dataset(tmp_path: Path):
    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    for speaker in ("p100", "p101", "p102"):
        _save_pair(raw, "train", speaker)
    _save_pair(raw, "test", "p200")
    counts = preprocess_dataset(raw, processed, seed=42)
    assert counts == {"train": 2, "val": 1, "test": 1}
    for split in ("train", "val", "test"):
        manifest = json.loads((processed / f"{split}_manifest.json").read_text())
        assert len(manifest) == counts[split]
        example = PairedSpeechDataset(processed, split, 8000, 0.5, False)[0]
        assert example[0].shape == (4000,)
        assert example[1].shape == (4000,)
