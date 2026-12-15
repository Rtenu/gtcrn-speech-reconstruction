"""PyTorch Lightning training pipeline with periodic/resumable checkpoints."""

import json
import logging
import subprocess
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import lightning as lightning_module
import matplotlib
import numpy as np
import torch
from lightning.pytorch.callbacks import (
    Callback,
    LearningRateMonitor,
    ModelCheckpoint,
    OnExceptionCheckpoint,
)
from lightning.pytorch.loggers import CSVLogger, MLFlowLogger
from omegaconf import OmegaConf

from industrial_speech_reconstruction.audio import AudioTransform
from industrial_speech_reconstruction.data_management import ensure_dataset
from industrial_speech_reconstruction.dataset import make_dataloader
from industrial_speech_reconstruction.losses import HybridLoss
from industrial_speech_reconstruction.metrics import si_snr_db, stoi_score
from industrial_speech_reconstruction.model import GTCRN8k

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

LOGGER = logging.getLogger(__name__)


class SpeechEnhancementModule(lightning_module.LightningModule):
    def __init__(
        self,
        sample_rate: int = 8000,
        n_fft: int = 256,
        hop_length: int = 128,
        learning_rate: float = 0.001,
        scheduler_patience: int = 5,
        scheduler_factor: float = 0.5,
        metric_batches: int = 8,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.network = GTCRN8k(n_fft=n_fft, sample_rate=sample_rate)
        self.audio = AudioTransform(sample_rate, n_fft, hop_length)
        self.loss_fn = HybridLoss(self.audio)
        self.metric_batches = metric_batches

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        spec = self.audio.stft(waveform)
        predicted = self.network(spec)
        return self.audio.istft(predicted, waveform.shape[-1])

    def _shared_step(self, batch: tuple[torch.Tensor, torch.Tensor], prefix: str) -> torch.Tensor:
        noisy, clean = batch
        estimated_spectrum = self.network(self.audio.stft(noisy))
        reference_spectrum = self.audio.stft(clean)
        total, losses = self.loss_fn(estimated_spectrum, reference_spectrum)
        self.log(
            f"{prefix}_loss",
            total,
            on_epoch=True,
            on_step=False,
            prog_bar=True,
            batch_size=noisy.size(0),
        )
        for name, value in losses.items():
            self.log(
                f"{prefix}_{name}", value, on_epoch=True, on_step=False, batch_size=noisy.size(0)
            )
        if prefix == "val" and self.trainer is not None and self.trainer.sanity_checking is False:
            if self.trainer.num_val_batches and self.global_step >= 0:
                # Restrict CPU STOI computation (done only on a few validation batches).
                if self._val_batch_index < self.metric_batches:
                    reconstructed = self.audio.istft(estimated_spectrum, noisy.shape[-1])
                    enhanced = reconstructed.detach().cpu().numpy()
                    reference = clean.detach().cpu().numpy()
                    before = noisy.detach().cpu().numpy()
                    for pred, truth, raw in zip(enhanced, reference, before):
                        try:
                            self._stoi_values.append(
                                stoi_score(truth, pred, self.hparams.sample_rate)
                            )
                            self._snr_improvements.append(
                                si_snr_db(truth, pred) - si_snr_db(truth, raw)
                            )
                        except (ValueError, FloatingPointError) as error:
                            LOGGER.warning("Failed validation metric for an utterance: %s", error)
                self._val_batch_index += 1
        return total

    def on_train_epoch_start(self):
        self._train_losses = []

    def training_step(self, batch, batch_idx):
        total = self._shared_step(batch, "train")
        self._train_losses.append(float(total.detach().cpu()))
        return total

    def on_validation_epoch_start(self):
        self._stoi_values = []
        self._snr_improvements = []
        self._val_batch_index = 0

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, "val")

    def on_validation_epoch_end(self):
        if self._stoi_values:
            self.log("val_stoi", float(np.mean(self._stoi_values)), on_epoch=True, prog_bar=True)
        if self._snr_improvements:
            self.log("val_si_snri", float(np.mean(self._snr_improvements)), on_epoch=True)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.hparams.learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=self.hparams.scheduler_factor,
            patience=self.hparams.scheduler_patience,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"},
        }


class CurveWriter(Callback):
    """Store three plots + epoch-by-epoch JSONL history under plots/."""

    def __init__(self, directory: Path):
        super().__init__()
        self.directory = directory
        self.history: list[dict] = []

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        raw = trainer.callback_metrics
        row = {"epoch": int(trainer.current_epoch) + 1}
        for name in ("train_loss", "val_loss", "val_stoi", "val_si_snri"):
            if name in raw:
                row[name] = float(raw[name].detach().cpu())
        # Lightning may flush validation metrics after callback invocation;
        # make the last two plots robust to this hook ordering.
        if getattr(pl_module, "_train_losses", []):
            row["train_loss"] = float(np.mean(pl_module._train_losses))
        if getattr(pl_module, "_stoi_values", []):
            row["val_stoi"] = float(np.mean(pl_module._stoi_values))
        if getattr(pl_module, "_snr_improvements", []):
            row["val_si_snri"] = float(np.mean(pl_module._snr_improvements))
        self.history.append(row)
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        for filename, names, ylabel in (
            ("01_loss.png", ("train_loss", "val_loss"), "Hybrid Loss"),
            ("02_stoi.png", ("val_stoi",), "STOI"),
            ("03_si_snri.png", ("val_si_snri",), "SI-SNR improvement, dB"),
        ):
            figure, axis = plt.subplots(figsize=(8, 4.5))
            for name in names:
                filtered = [(row["epoch"], row[name]) for row in self.history if name in row]
                if filtered:
                    axis.plot(
                        [value[0] for value in filtered],
                        [value[1] for value in filtered],
                        label=name,
                    )
            axis.set(xlabel="Epoch", ylabel=ylabel, title=filename.replace("_", " "))
            axis.grid(alpha=0.25)
            if axis.lines:
                axis.legend(loc="best")
            else:
                axis.text(
                    0.5,
                    0.5,
                    "Нет данных для построения",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                )
            figure.tight_layout()
            figure.savefig(self.directory / filename, dpi=140)
            plt.close(figure)


def git_commit_id(project_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=project_root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "uncommitted"


def run_training(cfg, project_root: Path) -> None:
    lightning_module.seed_everything(cfg.training.seed, workers=True)
    expected_model = ("gtcrn_8k", 33, 32, 16, 2)
    selected_model = (
        cfg.model.name,
        cfg.model.low_bands,
        cfg.model.high_erb_bands,
        cfg.model.encoder_channels,
        cfg.model.dpgrnn_blocks,
    )
    if selected_model != expected_model:
        raise ValueError(f"GTCRN8k has a fixed architecture; unsupported config {selected_model}")
    processed_dir = ensure_dataset(cfg, project_root)
    dataloaders = {}
    for split in ("train", "val"):
        dataloaders[split] = make_dataloader(
            processed_dir=processed_dir,
            split=split,
            sample_rate=cfg.audio.sample_rate,
            segment_seconds=cfg.training.segment_seconds,
            batch_size=cfg.training.batch_size,
            workers=cfg.training.workers,
            max_examples=cfg.training.max_examples,
        )
    network = SpeechEnhancementModule(
        sample_rate=cfg.audio.sample_rate,
        n_fft=cfg.audio.n_fft,
        hop_length=cfg.audio.hop_length,
        learning_rate=cfg.training.learning_rate,
        scheduler_patience=cfg.training.scheduler_patience,
        scheduler_factor=cfg.training.scheduler_factor,
        metric_batches=cfg.training.metric_batches,
    )
    checkpoint_dir = project_root / cfg.training.checkpoint_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"
    run_dir = project_root / "plots" / run_name
    writer = CurveWriter(run_dir)
    config_values = OmegaConf.to_container(cfg, resolve=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(config_values, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (run_dir / "git_commit.txt").write_text(git_commit_id(project_root), encoding="utf-8")

    if cfg.tracking.enabled:
        logger = MLFlowLogger(
            experiment_name=cfg.tracking.experiment_name,
            tracking_uri=cfg.tracking.uri,
            log_model=False,
        )
        logger.log_hyperparams(
            {
                "model": "GTCRN8k",
                "learning_rate": cfg.training.learning_rate,
                "batch_size": cfg.training.batch_size,
                "segment_seconds": cfg.training.segment_seconds,
                "sample_rate": cfg.audio.sample_rate,
                "seed": cfg.training.seed,
                "git_commit": git_commit_id(project_root),
            }
        )
        logger.experiment.set_tag(logger.run_id, "git_commit", git_commit_id(project_root))
    else:
        logger = CSVLogger(save_dir=str(run_dir), name="local_logs")

    callbacks = [
        ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename="epoch-{epoch:03d}-val-{val_loss:.4f}",
            monitor="val_loss",
            mode="min",
            save_top_k=2,
            every_n_epochs=cfg.training.checkpoint_every_n_epochs,
            save_last=True,
            auto_insert_metric_name=False,
        ),
        OnExceptionCheckpoint(dirpath=str(checkpoint_dir), filename="on_exception"),
        LearningRateMonitor(logging_interval="epoch"),
        writer,
    ]
    trainer = lightning_module.Trainer(
        accelerator="gpu" if torch.cuda.is_available() and cfg.training.device != "cpu" else "cpu",
        devices=1,
        precision=cfg.training.precision,
        max_epochs=cfg.training.epochs,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=cfg.training.log_every_n_steps,
        gradient_clip_val=cfg.training.gradient_clip_val,
        deterministic=cfg.training.deterministic,
        num_sanity_val_steps=0,
        limit_train_batches=cfg.training.limit_train_batches,
        limit_val_batches=cfg.training.limit_val_batches,
    )
    checkpoint_path = checkpoint_dir / "last.ckpt"
    exception_path = checkpoint_dir / "on_exception.ckpt"
    resume_path = None
    if cfg.training.resume:
        if checkpoint_path.is_file():
            resume_path = checkpoint_path
        elif exception_path.is_file():
            resume_path = exception_path
    if resume_path:
        LOGGER.info("Resuming optimizer, scheduler, and weights from %s", resume_path)
    trainer.fit(
        network,
        train_dataloaders=dataloaders["train"],
        val_dataloaders=dataloaders["val"],
        ckpt_path=str(resume_path) if resume_path else None,
    )
    LOGGER.info("Saved checkpoints in %s", checkpoint_dir)
    if cfg.tracking.enabled:
        logger.experiment.log_artifacts(logger.run_id, str(run_dir), artifact_path="plots")
