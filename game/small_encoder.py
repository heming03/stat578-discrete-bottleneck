"""A small CNN backbone for the synthetic factorised world (synth_data.py): 4 convolutions + one linear layer, 128-d features, about 0.2 M parameters.
The spatial layout is kept (a 4 x 4 x 64 map is flattened, not averaged), so that the position of an object can be represented."""
import torch.nn as nn


class SmallEncoder(nn.Module):
    def __init__(self, feat=128):
        super().__init__()

        def block(i, o, s):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.net = nn.Sequential(block(3, 32, 1), block(32, 64, 2), block(64, 64, 2), block(64, 64, 2))        # 32 -> 32 -> 16 -> 8 -> 4
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(64 * 4 * 4, feat), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.fc(self.net(x))


def small_encoder(feat=128):
    return SmallEncoder(feat), feat
