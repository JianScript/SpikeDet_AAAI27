from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F
import yaml
from .nn.blocks import SpikeConv, SpikeC3k2, SpikeStage
from .nn.head import DetectionHead
from .nn.tmlif import TMLIF

ROOT = Path(__file__).resolve().parents[1]


class Concat(nn.Module):
    def forward(self, x):
        return torch.cat(x, x[0].ndim - 3)


class Upsample(nn.Module):
    def forward(self, x):
        if x.ndim == 4:
            return F.interpolate(x, scale_factor=2, mode='nearest')
        t, b = x.shape[:2]
        y = F.interpolate(x.flatten(0, 1), scale_factor=2, mode='nearest')
        return y.reshape(t, b, *y.shape[1:])


def expand_config(config, nc):
    if 'layers' in config:
        return config['layers']
    layers, channels = [], []
    repeated = ('SpikeC3k2', 'SpikeStage')
    for i, row in enumerate(config['backbone'] + config['head']):
        source, repeats, module, args = row
        if not isinstance(repeats, int) or repeats < 1:
            raise ValueError(f'Invalid repeat count at layer {i}: {repeats}')
        if module not in repeated and repeats != 1:
            raise ValueError(f'{module} requires repeats=1')
        sources = source if isinstance(source, list) else [source]
        if any(not isinstance(j, int) or j >= i or (j < -i and j != -1) for j in sources):
            raise ValueError(f'Invalid input references at layer {i}: {source}')
        inputs = [3 if i == 0 and j == -1 else channels[j] for j in sources]
        args = [nc if a == 'nc' else a for a in args]
        if module in ('SpikeConv', *repeated):
            if len(inputs) != 1:
                raise ValueError(f'{module} expects one input')
            c2 = args[0]
            args = [inputs[0], c2, repeats, *args[1:]] if module in repeated else [inputs[0], *args]
        elif module in ('Upsample', 'nn.Upsample'):
            if len(inputs) != 1 or args not in ([], [None, 2, 'nearest']):
                raise ValueError('Only nearest-neighbor upsampling by 2 is supported')
            module, args, c2 = 'Upsample', [], inputs[0]
        elif module == 'Concat':
            if args not in ([], [1]):
                raise ValueError('Concat must use the channel dimension')
            args, c2 = [], sum(inputs)
        elif module == 'DetectionHead':
            if len(args) > 1:
                raise ValueError('DetectionHead channels are inferred from its inputs')
            args, c2 = [nc, inputs], nc + 4
        else:
            raise ValueError(f'Unsupported model module: {module}')
        layers.append({'from': source, 'module': module, 'args': args})
        channels.append(c2)
    return layers


class SpikeDet(nn.Module):
    def __init__(self, scale='s', nc=None, steps=None, config=None):
        super().__init__()
        if config is None:
            with (ROOT/'configs/models'/f'SpikeDet-{scale.upper()}.yaml').open() as f:
                config = yaml.safe_load(f)
        config = deepcopy(config)
        steps = config.get('steps', 8) if steps is None else steps
        if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 16:
            raise ValueError('steps must be an integer between 1 and 16')
        nc = config.get('nc', 80) if nc is None else nc
        config['nc'] = nc
        config['steps'] = steps
        self.config = config
        self.scale, self.nc, self.steps = config['scale'], nc, steps
        self.names = [str(i) for i in range(nc)]
        self.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        self.inference_mode = 'temporal'
        types = dict(SpikeConv=SpikeConv, SpikeC3k2=SpikeC3k2, SpikeStage=SpikeStage, Upsample=Upsample, Concat=Concat, DetectionHead=DetectionHead)
        blocks = []
        for spec in expand_config(config, nc):
            args = list(spec['args'])
            if spec['module'] == 'DetectionHead':
                args[0] = nc
            block = types[spec['module']](*args)
            block.f = spec['from']
            blocks.append(block)
        self.model = nn.ModuleList(blocks)
        for m in self.modules():
            if isinstance(m, TMLIF):
                m.steps = steps
            if isinstance(m, nn.BatchNorm2d):
                m.eps, m.momentum = 0.001, 0.03
        self.save = {j if j >= 0 else i + j for i, m in enumerate(blocks)
                     for j in ([m.f] if isinstance(m.f, int) else m.f) if j != -1}

    @property
    def stride(self):
        return self.model[-1].stride

    def set_inference_mode(self, mode='temporal'):
        if mode not in ('integer', 'temporal'):
            raise ValueError(mode)
        self.inference_mode = mode
        for m in self.modules():
            if isinstance(m, TMLIF):
                m.inference_mode = mode
        return self

    def forward(self, x):
        saved = []
        temporal = not self.training and self.inference_mode == 'temporal'
        for i, block in enumerate(self.model):
            if block.f != -1:
                x = saved[block.f] if isinstance(block.f, int) else [x if j == -1 else saved[j] for j in block.f]
            x = block(x)
            if i == 0 and temporal:
                x = torch.cat((torch.zeros((self.steps - 1, *x.shape), device=x.device, dtype=x.dtype), x.unsqueeze(0)), 0)
            saved.append(x if i in self.save else None)
        return x


def load_model(weights, device='cpu', inference_mode='temporal'):
    checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != 'spikedet-v1':
        raise ValueError('Expected a SpikeDet release checkpoint')
    model = SpikeDet(checkpoint['scale'], checkpoint['nc'], checkpoint['steps'], checkpoint['config'])
    model.load_state_dict(checkpoint.get('ema') or checkpoint['state_dict'], strict=True)
    model.names = checkpoint['names']
    return model.to(device).eval().set_inference_mode(inference_mode)


def checkpoint_dict(model):
    return dict(format='spikedet-v1', scale=model.scale, nc=model.nc, steps=model.steps,
                config=model.config, names=model.names,
                state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
