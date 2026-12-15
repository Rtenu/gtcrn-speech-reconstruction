"""Single CLI entry point controlled by hierarchical Hydra YAML configuration."""

import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig

from industrial_speech_reconstruction.data_management import ensure_dataset

LOGGER = logging.getLogger(__name__)


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    repository = Path(__file__).resolve().parents[1]
    if cfg.action == "prepare":
        dataset = ensure_dataset(cfg, repository)
        LOGGER.info("Dataset ready: %s", dataset)
    elif cfg.action == "train":
        # Import training extras only for training; prediction needs fewer imports.
        from industrial_speech_reconstruction.training import run_training

        run_training(cfg, repository)
    elif cfg.action == "infer":
        from industrial_speech_reconstruction.inference import run_inference

        run_inference(cfg, repository)
    elif cfg.action == "export":
        from industrial_speech_reconstruction.exporting import export_onnx

        export_onnx(cfg, repository)
    else:
        raise ValueError(f"Unknown action {cfg.action!r}; use prepare, train, infer or export")


if __name__ == "__main__":
    main()
