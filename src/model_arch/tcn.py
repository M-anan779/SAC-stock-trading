from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn
import torch.nn.functional as func

class causalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        # bias=False: this conv is always followed by ChannelLayerNorm in the TCN stack,
        # and LayerNorm's mean subtraction cancels any per-channel bias anyway.
        self.conv = nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, dilation=dilation, bias=False)

    def forward(self, x):
        x = func.pad(x, ((self.padding), 0))                          # pad left only
        return self.conv(x)

# per-channel LayerNorm applied across the channel dim at each timestep
# (input is [B, C, T], permute to [B, T, C], normalize over C, permute back)
class ChannelLayerNorm(nn.Module):
    def __init__(self, features_dim):
        super().__init__()
        self.norm = nn.LayerNorm(features_dim)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.norm(x)
        return x.permute(0, 2, 1)


# Residual TCN block: y = Tanh(LayerNorm(Conv(x))) + x.
# Skip connection gives gradient a direct path to x, preserving the early-layer
# learning signal even when Tanh saturates. features_dim is constant across the
# stack, so no channel projection is needed on the skip.
class TCNBlock(nn.Module):
    def __init__(self, features_dim, kernel_size, dilation):
        super().__init__()
        self.conv = causalConv1d(features_dim, features_dim, kernel_size, dilation)
        self.norm = ChannelLayerNorm(features_dim)
        self.act = nn.Tanh()

    def forward(self, x):
        return self.act(self.norm(self.conv(x))) + x


class TCN(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim):
        super().__init__(observation_space, features_dim)

        in_c = observation_space.shape[1]                                   # number of features in obs

        # TCN architecture
        self.tcn = nn.Sequential(

            # projection layer first (in_c x 1 conv), normalized so the first dilated conv
            # sees consistently-scaled channels regardless of how the projection's learned
            # weights rescale the heterogeneous input features. bias=False since LayerNorm
            # cancels per-channel bias anyway. No residual here — this is a channel-count
            # adapter (in_c -> features_dim), not a depth element.
            nn.Conv1d(in_channels=in_c, out_channels=features_dim, kernel_size=1, bias=False),
            ChannelLayerNorm(features_dim),

            # 3 residual dilated conv blocks with exponential dilations (1, 2, 4).
            # RF = 1 + (k-1) * sum(dilations) = 1 + 4 * (1+2+4) = 29
            TCNBlock(features_dim, kernel_size=5, dilation=1),
            TCNBlock(features_dim, kernel_size=5, dilation=2),
            TCNBlock(features_dim, kernel_size=5, dilation=4),
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)          # [B, T, C] -> [B, C, T]
        x = self.tcn(x)
        return x[:, :, -1]              # last timestep [B, features_dim]

