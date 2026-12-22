"""
The agent's network: a CNN that looks at the screen's pixels (PyTorch).

    2 screens 48x48 ──► conv 6x6, stride 3, 16 filters + ReLU ──► 16 x 15 x 15
                    ──► conv 3x3, stride 2, 32 filters + ReLU ──► 32 x 7 x 7
                    ──► dense 256 + ReLU ──┬──► policy head: 3 scores (stay / left / right)
                                           └──► value head: how many points to expect from here

Why convolutions? A ball in the top-left corner and a ball in the bottom-right corner are the same pattern in
a different place. A filter slides over the whole screen, so what it learns in one place works everywhere.

The contract with the environment (breakout_env.export_onnx and the web page rely on it):
    input   float tensor (batch, 2, 48, 48), pixel values 0..255
    output  (action scores (batch, 3), value (batch,))
"""
import numpy as np
import torch
import torch.nn as nn

from breakout_env import N_ACTIONS, OBS_SHAPE


def init(layer, gain):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class PixelNet(nn.Module):
    def __init__(self):
        super().__init__()
        g = np.sqrt(2)
        frames = OBS_SHAPE[0]
        self.body = nn.Sequential(
            init(nn.Conv2d(frames, 16, 6, stride=3), g), nn.ReLU(),     # 48 -> 15
            init(nn.Conv2d(16, 32, 3, stride=2), g), nn.ReLU(),         # 15 -> 7
            nn.Flatten(),
            init(nn.Linear(32 * 7 * 7, 256), g), nn.ReLU(),
        )
        self.pi = init(nn.Linear(256, N_ACTIONS), 0.01)
        self.v = init(nn.Linear(256, 1), 1.0)

    def forward(self, obs):
        """obs (B, 2, 48, 48), values 0..255 -> action scores (B, 3), value (B,)"""
        h = self.body(obs.float() / 255.0)
        return self.pi(h), self.v(h).squeeze(-1)


def save(model, path, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, **extra}, path)


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = PixelNet()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck
