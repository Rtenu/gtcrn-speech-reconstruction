"""PyTorch Dataset/DataLoader for already paired VoiceBank-DEMAND recordings."""

import json
import random
from pathlib import Path

import numpy as np
import soundfile as soundfile
import torch
from torch.utils.data import DataLoader, Dataset


class PairedSpeechDataset(Dataset):
    def __init__(
        self,
        processed_dir: Path,
        split: str,
        sample_rate: int,
        segment_seconds: float,
        random_crop: bool,
        max_examples: int = 0,
    ):
        self.processed_dir = processed_dir
        self.sample_rate = sample_rate
        self.segment_samples = int(sample_rate * segment_seconds)
        self.random_crop = random_crop
        self.entries = json.loads(
            (processed_dir / f"{split}_manifest.json").read_text(encoding="utf-8")
        )
        if max_examples > 0:
            self.entries = self.entries[:max_examples]
        if not self.entries:
            raise ValueError(f"Empty {split} dataset")

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        entry = self.entries[index]
        clean, clean_rate = soundfile.read(self.processed_dir / entry["clean"], dtype="float32")
        noisy, noisy_rate = soundfile.read(self.processed_dir / entry["noisy"], dtype="float32")
        if clean_rate != self.sample_rate or noisy_rate != self.sample_rate:
            raise ValueError("Audio is not preprocessed to the configured sample rate")
        if clean.ndim != 1 or noisy.ndim != 1:
            raise ValueError("Expected mono preprocessed WAV files")
        size = min(len(clean), len(noisy))
        clean, noisy = clean[:size], noisy[:size]
        if size > self.segment_samples:
            start = (
                random.randint(0, size - self.segment_samples)
                if self.random_crop
                else (size - self.segment_samples) // 2
            )
            clean = clean[start : start + self.segment_samples]
            noisy = noisy[start : start + self.segment_samples]
        elif size < self.segment_samples:
            pad = self.segment_samples - size
            clean = np.pad(clean, (0, pad))
            noisy = np.pad(noisy, (0, pad))
        return torch.from_numpy(noisy.copy()), torch.from_numpy(clean.copy())


def make_dataloader(
    processed_dir: Path,
    split: str,
    sample_rate: int,
    segment_seconds: float,
    batch_size: int,
    workers: int,
    max_examples: int = 0,
) -> DataLoader:
    dataset = PairedSpeechDataset(
        processed_dir,
        split,
        sample_rate,
        segment_seconds,
        random_crop=(split == "train"),
        max_examples=max_examples,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=split == "train",
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )
