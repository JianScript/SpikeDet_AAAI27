import torch
from torch import nn


class IntegerActivation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, maximum):
        ctx.save_for_backward(x)
        ctx.maximum = maximum
        return x.clamp(0, maximum).round()

    @staticmethod
    def backward(ctx, gradient):
        x, = ctx.saved_tensors
        return gradient * ((x >= 0) & (x <= ctx.maximum)), None


def decode(x):
    result = torch.zeros_like(x[0])
    for t in range(len(x)):
        result = result + x[t] * 2 ** (len(x) - t - 1)
    return result


def affine_bias_last(y, offset):
    if offset is None:
        return y
    shape = [1] * y.ndim
    shape[2 if y.ndim == 5 else -1] = -1
    return torch.cat((y[:-1] - offset.reshape(shape), y[-1:]), dim=0)


class TMLIF(nn.Module):
    def __init__(self, steps=8):
        super().__init__()
        self.steps = steps
        self.inference_mode = 'temporal'

    def forward(self, x):
        maximum = 2 ** self.steps - 1
        if self.training or self.inference_mode == 'integer':
            return IntegerActivation.apply(x, maximum)
        charge = decode(x)
        membrane = charge + 0.5
        tie_even = ((charge - charge.floor()) == 0.5) & ((charge.floor() % 2) == 0) & (charge < maximum)
        spikes = []
        for t in range(self.steps):
            weight = 2 ** (self.steps - t - 1)
            spike = membrane >= weight
            if t == self.steps - 1:
                spike = spike & ~tie_even
            spike = spike.to(x.dtype)
            spikes.append(spike)
            membrane = membrane - spike * weight
        return torch.stack(spikes)
