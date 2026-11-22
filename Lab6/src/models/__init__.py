import torch

from .onet import ONet
from .pnet import PNet
from .rnet import RNet


STAGES = ((PNet, 12), (RNet, 24), (ONet, 48))
STAGE_NAMES = ("pnet", "rnet", "onet")


def load_models(output, device, count=len(STAGES)):
    models = []
    for (network, _), name in zip(STAGES[:count], STAGE_NAMES):
        path = output / f"{name}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run src/training/{name}/train.py with the same --output.")
        model = network().to(device=device, memory_format=torch.channels_last)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        models.append(model)
    return models
