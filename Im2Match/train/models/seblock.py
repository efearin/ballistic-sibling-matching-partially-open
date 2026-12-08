from torch import nn

class SEBlock2D(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEBlock2D, self).__init__()
        midch = channel // reduction if channel>reduction else 1
        self.block = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channel, midch, bias=False),
            nn.ReLU(),
            nn.Linear(midch, channel, bias=False),
            nn.Sigmoid(),
            nn.Unflatten(1, (channel, 1, 1))
        )

    def forward(self, x):
        return x * self.block(x).expand_as(x)
