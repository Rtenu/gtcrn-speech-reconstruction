"""Download public VoiceBank-DEMAND archives, DVC integration, and preprocessing."""

import json
import logging
import random
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import soundfile as soundfile
from scipy.signal import resample_poly

LOGGER = logging.getLogger(__name__)
DATASET_SOURCE = "https://datashare.ed.ac.uk/items/6ed35425-bf14-4d2b-93a1-0a4984952757"
ARCHIVES = {
    "clean_trainset_28spk_wav.zip": "https://datashare.ed.ac.uk/bitstreams/245452b6-6235-44b6-a6f9-e7eb19797769/download",
    "noisy_trainset_28spk_wav.zip": "https://datashare.ed.ac.uk/bitstreams/ecb5a102-bb00-46d3-8af5-40c79823b837/download",
    "clean_testset_wav.zip": "https://datashare.ed.ac.uk/bitstreams/dec213d3-bf57-4777-9663-c24bdce92d5e/download",
    "noisy_testset_wav.zip": "https://datashare.ed.ac.uk/bitstreams/13c1bfbf-14a6-41db-9b41-8f7310f01ad5/download",
}
ARCHIVE_DIRS = {
    "clean_trainset_28spk_wav.zip": "clean_trainset_28spk_wav",
    "noisy_trainset_28spk_wav.zip": "noisy_trainset_28spk_wav",
    "clean_testset_wav.zip": "clean_testset_wav",
    "noisy_testset_wav.zip": "noisy_testset_wav",
}


def run_dvc(arguments: list[str], repository: Path, optional: bool = True) -> bool:
    """Use DVC CLI through subprocess (explicitly permitted by the coursework)."""
    if not (repository / ".dvc").is_dir():
        LOGGER.info("DVC not initialized: skipping dvc %s", " ".join(arguments))
        return False
    try:
        subprocess.run(["dvc", *arguments], cwd=repository, check=True)
        return True
    except (OSError, subprocess.CalledProcessError) as error:
        if not optional:
            raise RuntimeError(f"dvc {' '.join(arguments)} failed") from error
        LOGGER.warning("DVC unavailable: %s. Public download fallback will be used.", error)
        return False


def download_file(url: str, destination: Path, timeout: int = 120, retries: int = 3) -> None:
    """Resume interrupted large HTTP downloads when Content-Range is respected."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        LOGGER.info("Archive exists: %s", destination)
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(retries):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"User-Agent": "GTCRN-MLOps/0.1"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = Request(url, headers=headers)
            with urlopen(request, timeout=timeout) as response:
                resume = offset > 0 and response.status == 206
                mode = "ab" if resume else "wb"
                with partial.open(mode) as stream:
                    shutil.copyfileobj(response, stream, length=2**20)
            # Keep the partial bytes if transfer was interrupted; allow HTTP Range resume.
            if not zipfile.is_zipfile(partial):
                raise OSError(f"Transfer did not finish as a valid ZIP: {partial}")
            partial.rename(destination)
            return
        except (OSError, HTTPError, URLError) as error:
            if attempt == retries - 1:
                raise RuntimeError(f"Cannot download {url}: {error}") from error
            LOGGER.warning("Download retry %d/%d: %s", attempt + 1, retries, error)
            time.sleep(2**attempt)


def safe_extract(archive_path: Path, target: Path) -> None:
    """Extract WAV files only, rejecting path traversal and unexpected filenames."""
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            relative = Path(member.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe ZIP member: {member.filename}")
            if relative.suffix.lower() != ".wav":
                continue
            destination = (target / relative).resolve()
            if not destination.is_relative_to(target.resolve()):
                raise ValueError(f"Unsafe path in ZIP: {member.filename}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                with archive.open(member) as source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output)


def download_data(raw_dir: Path, archive_dir: Path) -> None:
    """Download the original 48 kHz paired 28-speaker corpus, without new mixes."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for filename, url in ARCHIVES.items():
        expected = raw_dir / ARCHIVE_DIRS[filename]
        if expected.exists() and any(expected.rglob("*.wav")):
            LOGGER.info("Already extracted: %s", expected)
            continue
        archive_path = archive_dir / filename
        LOGGER.info("Downloading %s from %s", filename, DATASET_SOURCE)
        download_file(url, archive_path)
        if not zipfile.is_zipfile(archive_path):
            archive_path.unlink(missing_ok=True)
            raise RuntimeError(f"Incomplete/invalid ZIP: {archive_path}; repeat download")
        safe_extract(archive_path, raw_dir)
        if not expected.exists():
            raise RuntimeError(f"ZIP did not create the expected directory: {expected}")
        archive_path.unlink(missing_ok=True)


def convert_audio(waveform: np.ndarray, sample_rate: int, target_rate: int) -> np.ndarray:
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    if waveform.ndim != 1:
        raise ValueError("Unsupported audio dimensions")
    if sample_rate != target_rate:
        from math import gcd

        divisor = gcd(sample_rate, target_rate)
        waveform = resample_poly(waveform, target_rate // divisor, sample_rate // divisor)
    return np.asarray(waveform, dtype=np.float32)


def pair_files(clean_folder: Path, noisy_folder: Path) -> list[tuple[Path, Path]]:
    clean_files = {file.stem: file for file in clean_folder.rglob("*.wav")}
    noisy_files = {file.stem: file for file in noisy_folder.rglob("*.wav")}
    if clean_files.keys() != noisy_files.keys():
        missing_clean = sorted(noisy_files.keys() - clean_files.keys())
        missing_noisy = sorted(clean_files.keys() - noisy_files.keys())
        raise ValueError(
            f"Unpaired WAV files: missing clean={missing_clean[:5]}, "
            f"missing noisy={missing_noisy[:5]}"
        )
    if not clean_files:
        raise ValueError(f"No matching WAV pairs in {clean_folder} and {noisy_folder}")
    return [(clean_files[name], noisy_files[name]) for name in sorted(clean_files)]


def prepare_pair(
    clean_path: Path,
    noisy_path: Path,
    target_clean: Path,
    target_noisy: Path,
    sample_rate: int,
    max_alignment_error_ms: int,
) -> None:
    clean, clean_rate = soundfile.read(clean_path, dtype="float32")
    noisy, noisy_rate = soundfile.read(noisy_path, dtype="float32")
    clean = convert_audio(clean, clean_rate, sample_rate)
    noisy = convert_audio(noisy, noisy_rate, sample_rate)
    alignment_error = abs(len(clean) - len(noisy))
    if alignment_error > round(sample_rate * max_alignment_error_ms / 1000):
        raise ValueError(
            f"Pair duration mismatch: {clean_path.name}, difference {alignment_error} samples"
        )
    common_length = min(len(clean), len(noisy))
    if common_length < sample_rate // 4:
        raise ValueError(f"Recording too short: {clean_path.name}")
    target_clean.parent.mkdir(parents=True, exist_ok=True)
    target_noisy.parent.mkdir(parents=True, exist_ok=True)
    # FLOAT WAV preserves floating point amplitude, avoiding a second quantization.
    soundfile.write(target_clean, clean[:common_length], sample_rate, subtype="FLOAT")
    soundfile.write(target_noisy, noisy[:common_length], sample_rate, subtype="FLOAT")


def speaker_split(
    names: list[str], seed: int, validation_fraction: float
) -> tuple[set[str], set[str]]:
    speakers = sorted({name.split("_")[0] for name in names})
    if len(speakers) < 2:
        raise ValueError("Need at least two speakers to split train/validation")
    random.Random(seed).shuffle(speakers)
    count = max(1, round(len(speakers) * validation_fraction))
    return set(speakers[count:]), set(speakers[:count])


def preprocess_dataset(
    raw_dir: Path,
    processed_dir: Path,
    sample_rate: int = 8000,
    seed: int = 42,
    validation_fraction: float = 0.1,
    max_alignment_error_ms: int = 100,
) -> dict[str, int]:
    """Resample existing clean/noisy pairs only; split by speaker, preserve official test set."""
    folders = {
        "train": (raw_dir / "clean_trainset_28spk_wav", raw_dir / "noisy_trainset_28spk_wav"),
        "test": (raw_dir / "clean_testset_wav", raw_dir / "noisy_testset_wav"),
    }
    train_pairs = pair_files(*folders["train"])
    test_pairs = pair_files(*folders["test"])
    training_speakers, val_speakers = speaker_split(
        [clean.stem for clean, _ in train_pairs], seed, validation_fraction
    )
    manifests: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for split_name, pairs in (("train", train_pairs), ("test", test_pairs)):
        for clean_path, noisy_path in pairs:
            speaker = clean_path.stem.split("_")[0]
            selected_split = split_name
            if split_name == "train":
                selected_split = "train" if speaker in training_speakers else "val"
            dest_clean = processed_dir / selected_split / "clean" / clean_path.name
            dest_noisy = processed_dir / selected_split / "noisy" / noisy_path.name
            if not (dest_clean.exists() and dest_noisy.exists()):
                prepare_pair(
                    clean_path,
                    noisy_path,
                    dest_clean,
                    dest_noisy,
                    sample_rate,
                    max_alignment_error_ms,
                )
            manifests[selected_split].append(
                {
                    "id": clean_path.stem,
                    "speaker": speaker,
                    "clean": dest_clean.relative_to(processed_dir).as_posix(),
                    "noisy": dest_noisy.relative_to(processed_dir).as_posix(),
                }
            )
    processed_dir.mkdir(parents=True, exist_ok=True)
    for split_name, entries in manifests.items():
        (processed_dir / f"{split_name}_manifest.json").write_text(
            json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    (processed_dir / "preprocessing.json").write_text(
        json.dumps(
            {
                "sample_rate": sample_rate,
                "seed": seed,
                "validation_fraction": validation_fraction,
                "train_speakers": sorted(training_speakers),
                "validation_speakers": sorted(val_speakers),
                "source": DATASET_SOURCE,
                "no_additional_noise_mixing": True,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {name: len(entries) for name, entries in manifests.items()}


def ensure_dataset(cfg, project_root: Path) -> Path:
    processed = project_root / cfg.data.processed_dir
    if all((processed / f"{name}_manifest.json").exists() for name in ("train", "val", "test")):
        return processed
    run_dvc(["pull", f"{cfg.data.processed_dir}.dvc"], project_root)
    if all((processed / f"{name}_manifest.json").exists() for name in ("train", "val", "test")):
        return processed
    raw = project_root / cfg.data.raw_dir
    run_dvc(["pull", f"{cfg.data.raw_dir}.dvc"], project_root)
    if not all((raw / dirname).exists() for dirname in ARCHIVE_DIRS.values()):
        if not cfg.data.download_if_missing:
            raise FileNotFoundError("Dataset missing, automatic download disabled")
        LOGGER.warning("Original dataset requires several GB of download and disk storage")
        download_data(raw, project_root / cfg.data.archive_dir)
    counts = preprocess_dataset(
        raw,
        processed,
        sample_rate=cfg.audio.sample_rate,
        seed=cfg.data.seed,
        validation_fraction=cfg.data.validation_fraction,
        max_alignment_error_ms=cfg.data.max_alignment_error_ms,
    )
    LOGGER.info("Processed dataset: %s", counts)
    if cfg.data.add_to_dvc:
        run_dvc(["add", cfg.data.raw_dir], project_root)
        run_dvc(["add", cfg.data.processed_dir], project_root)
    return processed


def ensure_checkpoint(checkpoint: Path, project_root: Path) -> Path:
    if not checkpoint.is_file():
        # If checkpoints/ is DVC tracked and remote configured, fetch it.
        run_dvc(["pull", "checkpoints.dvc"], project_root)
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}. Train model first or configure DVC remote."
        )
    return checkpoint
