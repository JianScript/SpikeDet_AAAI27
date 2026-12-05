import torch
from torch import nn
from .tmlif import TMLIF, decode, affine_bias_last


class GlobalMixer(nn.Module):
    def __init__(self, head_dim):
        super().__init__()
        self.scale = head_dim ** -0.5
        self.pool_neuron = TMLIF()
        self.fc1 = nn.Linear(head_dim, head_dim // 16)
        self.bn = nn.BatchNorm1d(head_dim // 16)
        self.neuron = TMLIF()
        self.fc2 = nn.Linear(head_dim // 16, head_dim)

    def forward(self, q):
        x = self.pool_neuron(q.sum((-2, -1)) * self.scale)
        if q.ndim == 5:
            b, h, d = x.shape
            x = self.fc2(self.neuron(self.bn(self.fc1(x.reshape(-1, d)))))
            return x.reshape(b, h, d, 1, 1)
        t, b, h, d = x.shape
        y = self.fc1(x)
        y = self.bn(y.reshape(-1, y.shape[-1])).reshape_as(y)
        offset = self.bn.bias + (self.fc1.bias - self.bn.running_mean) * self.bn.weight / (self.bn.running_var + self.bn.eps).sqrt()
        y = self.neuron(affine_bias_last(y, offset))
        y = affine_bias_last(self.fc2(y), self.fc2.bias)
        return y.reshape(t, b, h, d, 1, 1)


class LocalAmplifier(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 7, padding=3, groups=channels, bias=False)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        if x.ndim == 4:
            return self.bn(self.conv(x))
        t, b = x.shape[:2]
        y = self.bn(self.conv(x.flatten(0, 1)))
        offset = self.bn.bias + (0 - self.bn.running_mean) * (self.bn.weight / torch.sqrt(self.bn.running_var + self.bn.eps))
        return affine_bias_last(y.reshape(t, b, *y.shape[1:]), offset)


class DSSA(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        from .blocks import SpikeConv
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.input_neuron = TMLIF()
        self.query = SpikeConv(dim, dim, first_layer=True)
        self.value = SpikeConv(dim, dim, first_layer=True)
        self.query_neuron = TMLIF()
        self.value_neuron = TMLIF()
        self.global_mixer = GlobalMixer(self.head_dim)
        self.local_amplifier = LocalAmplifier(dim)
        self.value_position = SpikeConv(dim, dim, k=7, p=3, g=dim, first_layer=True)
        self.attention_neuron = TMLIF()
        self.proj = SpikeConv(dim, dim)

    def forward(self, x):
        leading = x.shape[:-3]
        channels, height, width = x.shape[-3:]
        shape = (*leading, self.num_heads, self.head_dim, height, width)
        x = self.input_neuron(x)
        q = self.query_neuron(self.query(x))
        local = self.local_amplifier(q).reshape(shape)
        v = self.value_neuron(self.value(x))
        position = self.value_position(v)
        attention = self.attention_neuron(self.global_mixer(q.reshape(shape)) + local)
        if x.ndim == 5:
            attention = decode(attention).unsqueeze(0)
        result = attention * v.reshape(shape) * (self.head_dim ** -0.5)
        return self.proj(result.reshape(*leading, channels, height, width) + position)
