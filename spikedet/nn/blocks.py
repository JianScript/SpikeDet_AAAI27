import math
import torch
from torch import nn
from .tmlif import TMLIF, affine_bias_last

def autopad(k, p=None, d=1):
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    return (k // 2 if isinstance(k, int) else [x // 2 for x in k]) if p is None else p

class SpikeConv(nn.Module):

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, first_layer=False):
        super().__init__()
        if not first_layer:
            self.neuron = TMLIF()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)

    def forward(self, x):
        if hasattr(self, 'neuron'):
            return self._affine(self.neuron(x))
        else:
            return self._affine(x)

    def _affine(self, x):
        if x.ndim == 4:
            return self.bn(self.conv(x))
        t, b = x.shape[:2]
        y = self.bn(self.conv(x.flatten(0, 1)))
        offset = self.bn.bias + (0 - self.bn.running_mean) * (self.bn.weight / torch.sqrt(self.bn.running_var + self.bn.eps))
        return affine_bias_last(y.reshape(t, b, *y.shape[1:]), offset)

class SpikeConvWithoutBN(nn.Module):

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, first_layer=False):
        super().__init__()
        self.neuron = TMLIF()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=True)

    def forward(self, x):
        x = self.neuron(x)
        if x.ndim == 4:
            return self.conv(x)
        t, b = x.shape[:2]
        y = self.conv(x.flatten(0, 1))
        return affine_bias_last(y.reshape(t, b, *y.shape[1:]), self.conv.bias)

class SpikeDWConv(SpikeConv):

    def __init__(self, c1, c2, k=1, s=1, d=1):
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d)

class SpikeBottleneck(nn.Module):

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = SpikeConv(c1, c_, k[0], 1)
        self.cv2 = SpikeConv(c_, c2, k[1], 1)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        if self.add:
            return x + self.cv2(self.cv1(x))
        else:
            return self.cv2(self.cv1(x))

class SpikeC2f(nn.Module):

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = SpikeConv(c1, 2 * self.c, 1, 1)
        self.cv2 = SpikeConv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList((SpikeBottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, x.ndim - 3))
        y.extend((m(y[-1]) for m in self.m))
        return self.cv2(torch.cat(y, x.ndim - 3))

    def forward_split(self, x):
        y = self.cv1(x).split((self.c, self.c), x.ndim - 3)
        y = [y[0], y[1]]
        y.extend((m(y[-1]) for m in self.m))
        return self.cv2(torch.cat(y, x.ndim - 3))

class SpikeC3(nn.Module):

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = SpikeConv(c1, c_, 1, 1)
        self.cv2 = SpikeConv(c1, c_, 1, 1)
        self.cv3 = SpikeConv(2 * c_, c2, 1)
        self.m = nn.Sequential(*(SpikeBottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), x.ndim - 3))

class SpikeC3k2(SpikeC2f):

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList((SpikeC3k(self.c, self.c, 2, shortcut, g) if c3k else SpikeBottleneck(self.c, self.c, shortcut, g) for _ in range(n)))

class SpikeC3k(SpikeC3):

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = nn.Sequential(*(SpikeBottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))

class DSSABlock(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=1.2, qv_only=False, area=1):
        super().__init__()
        from .dssa import DSSA
        self.dssa = DSSA(dim, num_heads=num_heads)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(SpikeConv(dim, mlp_hidden_dim, 1), SpikeConv(mlp_hidden_dim, dim, 1))
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = x + self.dssa(x)
        x = x + self.mlp(x)
        return x

class SpikeStage(nn.Module):

    def __init__(self, c1, c2, n=1, a2=True, qv_only=False, area=1, residual=False, mlp_ratio=2.0, e=0.5, g=1, shortcut=True):
        super().__init__()
        c_ = int(c2 * e)
        assert c_ % 32 == 0, 'Dimension of ABlock be a multiple of 32.'
        num_heads = c_ // 32
        self.cv1 = SpikeConv(c1, c_, 1, 1)
        self.cv2 = SpikeConv((1 + n) * c_, c2, 1)
        init_values = 0.01
        self.gamma = nn.Parameter(init_values * torch.ones(c2), requires_grad=True) if a2 and residual else None
        self.m = nn.ModuleList((nn.Sequential(*(DSSABlock(c_, num_heads, mlp_ratio, qv_only, area) for _ in range(2))) if a2 else SpikeC3k2(c_, c_, 2, shortcut, g) for _ in range(n)))

    def forward(self, x):
        y = [self.cv1(x)]
        y.extend((m(y[-1]) for m in self.m))
        if self.gamma is not None:
            return x + self.gamma.view(*([1] * (x.ndim - 3)), -1, 1, 1) * self.cv2(torch.cat(y, x.ndim - 3))
        return self.cv2(torch.cat(y, x.ndim - 3))
