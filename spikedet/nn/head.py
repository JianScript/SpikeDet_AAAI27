import math
import torch
from torch import nn
from .blocks import SpikeConv, SpikeDWConv, SpikeConvWithoutBN
from .tmlif import decode
from ..assigner import make_anchors, dist2bbox


class DFL(nn.Module):
    def __init__(self, channels=16):
        super().__init__()
        self.conv = nn.Conv2d(channels, 1, 1, bias=False).requires_grad_(False)
        self.conv.weight.data[:] = torch.arange(channels).view(1, channels, 1, 1)
        self.channels = channels

    def forward(self, x):
        b, _, a = x.shape
        return self.conv(x.view(b, 4, self.channels, a).transpose(2, 1).softmax(1)).view(b, 4, a)


class DetectionHead(nn.Module):
    def __init__(self, nc, ch):
        super().__init__()
        self.nc, self.nl, self.reg_max = nc, len(ch), 16
        self.no = nc + 64
        self.register_buffer('stride', torch.tensor([8., 16., 32.]), persistent=False)
        c2, c3 = max(16, ch[0] // 4, 64), max(ch[0], min(nc, 100))
        self.cv2 = nn.ModuleList(nn.Sequential(SpikeConv(x, c2, 3), SpikeConv(c2, c2, 3), SpikeConvWithoutBN(c2, 64, 1)) for x in ch)
        self.cv3 = nn.ModuleList(nn.Sequential(nn.Sequential(SpikeDWConv(x, x, 3), SpikeConv(x, c3, 1)), nn.Sequential(SpikeDWConv(c3, c3, 3), SpikeConv(c3, c3, 1)), SpikeConvWithoutBN(c3, nc, 1)) for x in ch)
        self.dfl = DFL()
        self.shape = None
        self.anchors = None
        self.strides = None
        self.bias_init()

    def bias_init(self):
        for a, b, s in zip(self.cv2, self.cv3, self.stride):
            a[-1].conv.bias.data[:] = 1.0
            b[-1].conv.bias.data[:] = math.log(5 / self.nc / (640 / s) ** 2)

    def forward(self, features):
        outputs = []
        for i, x in enumerate(features):
            y = torch.cat((self.cv2[i](x), self.cv3[i](x)), x.ndim - 3)
            outputs.append(decode(y) if y.ndim == 5 else y)
        if self.training:
            return outputs
        shape = outputs[0].shape
        if self.shape != (shape, outputs[0].device, outputs[0].dtype):
            self.anchors, self.strides = (v.transpose(0, 1) for v in make_anchors(outputs, self.stride, 0.5))
            self.shape = (shape, outputs[0].device, outputs[0].dtype)
        boxes, classes = torch.cat([y.view(shape[0], self.no, -1) for y in outputs], 2).split((64, self.nc), 1)
        boxes = dist2bbox(self.dfl(boxes), self.anchors.unsqueeze(0), xywh=True, dim=1) * self.strides
        return torch.cat((boxes, classes.sigmoid()), 1), outputs
