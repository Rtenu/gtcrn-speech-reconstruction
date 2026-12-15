import torch

from industrial_speech_reconstruction.inference import load_model
from industrial_speech_reconstruction.model import GTCRN8k


def test_load_lightning_style_checkpoint(tmp_path):
    model = GTCRN8k()
    state = {f"network.{key}": value for key, value in model.state_dict().items()}
    destination = tmp_path / "last.ckpt"
    torch.save({"state_dict": state}, destination)
    restored = load_model(destination, torch.device("cpu"))
    assert all(
        torch.equal(value, restored.state_dict()[key]) for key, value in model.state_dict().items()
    )
