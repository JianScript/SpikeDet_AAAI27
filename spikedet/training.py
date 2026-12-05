import copy
import csv
import json
import math
import os
import random
from datetime import timedelta
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from .model import SpikeDet, load_model, checkpoint_dict
from .data import dataset_config, DetectionDataset, dataloader
from .loss import DetectionLoss
from .inference import evaluate


class EMA:
    def __init__(self, model):
        self.model = copy.deepcopy(model).eval()
        self.model.requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        decay = .9999 * (1-math.exp(-self.updates/2000))
        state = model.state_dict()
        for key, value in self.model.state_dict().items():
            if value.is_floating_point():
                value.mul_(decay).add_(state[key].detach(), alpha=1-decay)
            else:
                value.copy_(state[key])


def build_optimizer(model, args):
    bias, decay, norm = [], [], []
    for module in model.modules():
        for name, parameter in module.named_parameters(recurse=False):
            if not parameter.requires_grad:
                continue
            if name == 'bias':
                bias.append(parameter)
            elif isinstance(module, nn.modules.batchnorm._BatchNorm):
                norm.append(parameter)
            else:
                decay.append(parameter)
    accumulate = max(round(64 / args.batch), 1)
    optimizer = torch.optim.SGD(bias, lr=args.lr0, momentum=args.momentum, nesterov=True)
    optimizer.add_param_group(dict(params=decay, weight_decay=args.weight_decay * args.batch * accumulate / 64))
    optimizer.add_param_group(dict(params=norm, weight_decay=0.))
    return optimizer, accumulate


def train(args):
    rank = int(os.environ.get('RANK',-1))
    local_rank = int(os.environ.get('LOCAL_RANK',0))
    world = int(os.environ.get('WORLD_SIZE',1))
    device = torch.device(f'cuda:{local_rank}' if world>1 else args.device)
    if device.type=='cuda':
        torch.cuda.set_device(device)
    if world>1:
        dist.init_process_group('nccl', timeout=timedelta(hours=2))
    main = rank in (-1,0)
    resumed = torch.load(args.resume,map_location='cpu',weights_only=True) if args.resume else None
    if resumed:
        saved = resumed['training_args']
        for name in ['scale','steps','batch','lr0','lrf','momentum','weight_decay','warmup_epochs','close_mosaic','mosaic','mixup','copy_paste','imgsz','seed','amp']:
            setattr(args,name,saved[name])
    torch.set_num_threads(4)
    random.seed(args.seed+max(rank,0))
    np.random.seed(args.seed+max(rank,0))
    torch.manual_seed(args.seed+max(rank,0))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.batch<=0 or args.batch%world:
        raise ValueError('Global batch must be divisible by WORLD_SIZE')
    per_device = args.batch//world
    if per_device<2:
        raise ValueError('Use at least two training images per GPU for batch normalization')
    data = dataset_config(args.data)
    output = Path(args.output)
    if (output/'weights/last.pt').exists() and not args.resume:
        raise FileExistsError(f'Training output already exists; choose another --output or use --resume: {output}')
    if main:
        output.mkdir(parents=True,exist_ok=True)
        (output/'weights').mkdir(exist_ok=True)
    if resumed:
        model = SpikeDet(resumed['scale'],resumed['nc'],resumed['steps'],resumed['config'])
        if data['nc']!=model.nc or data['names']!=resumed['names']:
            raise ValueError('Resume dataset classes must match the checkpoint')
        model.load_state_dict(resumed['state_dict'],strict=True)
    else:
        model = SpikeDet(args.scale,data['nc'],args.steps)
        if args.weights:
            pretrained = load_model(args.weights)
            if pretrained.scale!=model.scale or pretrained.steps!=model.steps:
                raise ValueError('Pretrained scale/steps do not match training configuration')
            source,target = pretrained.state_dict(),model.state_dict()
            compatible = {k:v for k,v in source.items() if k in target and v.shape==target[k].shape}
            model.load_state_dict(compatible,strict=False)
            if main:
                print(f'Initialized {len(compatible)}/{len(target)} parameter/buffer tensors',flush=True)
    args.steps = model.steps
    model.names = data['names']
    model.to(device).train()
    hyp = dict(mosaic=args.mosaic,mixup=args.mixup,copy_paste=args.copy_paste,scale=.5,translate=.1,hsv_h=.015,hsv_s=.7,hsv_v=.4,fliplr=.5)
    dataset = DetectionDataset(data,'train',args.imgsz,per_device,augment=True,hyp=hyp)
    sampler = DistributedSampler(dataset,world,rank,shuffle=True,seed=args.seed) if world>1 else None
    loader = dataloader(dataset,per_device,args.workers,shuffle=True,sampler=sampler,seed=args.seed)
    optimizer, accumulate = build_optimizer(model,args)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type=='cuda')
    ema = EMA(model) if main else None
    start_epoch,best,last_step = 0,-1.,-1
    if resumed:
        optimizer.load_state_dict(resumed['optimizer'])
        scaler.load_state_dict(resumed['scaler'])
        start_epoch,best = resumed['epoch']+1,resumed['best_AP']
        if main:
            ema.model.load_state_dict(resumed['ema'],strict=True)
            ema.updates = resumed['ema_updates']
        if 'torch_rng' in resumed:
            torch.set_rng_state(resumed['torch_rng'])
    if start_epoch>=args.epochs:
        raise ValueError('epochs must exceed the completed checkpoint epoch')
    if main:
        (output/'args.json').write_text(json.dumps(vars(args),indent=2)+'\n')
    criterion = DetectionLoss(model)
    parallel = DistributedDataParallel(model,device_ids=[local_rank],broadcast_buffers=True) if world>1 else model
    warmup = max(round(args.warmup_epochs*len(loader)),100) if args.warmup_epochs>0 else 0
    optimizer.zero_grad(set_to_none=True)
    metrics_file = output/'results.csv'
    for epoch in range(start_epoch,args.epochs):
        parallel.train()
        if sampler:
            sampler.set_epoch(epoch)
        random.seed(args.seed+epoch+max(rank,0))
        np.random.seed(args.seed+epoch+max(rank,0))
        if epoch>=args.epochs-args.close_mosaic:
            dataset.build_transforms(close_mosaic=True)
        progress = (1-epoch/args.epochs)*(1-args.lrf)+args.lrf
        for group in optimizer.param_groups:
            group['lr'] = args.lr0*progress
        losses = torch.zeros(3,device=device)
        bar = tqdm(loader,desc=f'epoch {epoch+1}/{args.epochs}',disable=not main)
        for index,sample in enumerate(bar):
            step = epoch*len(loader)+index
            current_accumulate = accumulate
            if step<=warmup and warmup>0:
                current_accumulate = max(1,round(np.interp(step,[0,warmup],[1,64/args.batch])))
                for group in optimizer.param_groups:
                    group['lr'] = float(np.interp(step,[0,warmup],[0.,args.lr0*progress]))
                    group['momentum'] = float(np.interp(step,[0,warmup],[.8,args.momentum]))
            sample['img'] = sample['img'].to(device,non_blocking=True).float()/255
            for key in ('cls','bboxes','batch_idx'):
                sample[key] = sample[key].to(device,non_blocking=True)
            with torch.autocast(device_type=device.type,enabled=scaler.is_enabled(),dtype=torch.float16):
                loss,items = criterion(parallel(sample['img']),sample)
                loss = loss*world
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite training loss at epoch {epoch}, batch {index}')
            scaler.scale(loss).backward()
            if step-last_step>=current_accumulate or index+1==len(loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(),10.)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema:
                    ema.update(model)
                last_step = step
            losses += items.detach()
            if main:
                bar.set_postfix(loss=float(items.sum()))
        if world>1:
            dist.all_reduce(losses)
        averages = (losses/(len(loader)*world)).cpu().tolist()
        if world>1:
            dist.barrier()
        if main:
            ap = None
            if args.val_every and ((epoch+1)%args.val_every==0 or epoch+1==args.epochs):
                result = evaluate(ema.model,data,str(device),args.val_batch,args.imgsz,args.workers,output/'val','temporal')
                ap = result['AP']
            improved = ap is not None and ap>best
            best = max(best,ap) if ap is not None else best
            checkpoint = checkpoint_dict(model)
            checkpoint.update(epoch=epoch,best_AP=best,ema={k:v.detach().cpu().clone() for k,v in ema.model.state_dict().items()},ema_updates=ema.updates,optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),training_args=vars(args),torch_rng=torch.get_rng_state())
            temporary = output/'weights/last.tmp'
            torch.save(checkpoint,temporary)
            temporary.replace(output/'weights/last.pt')
            if improved:
                torch.save(checkpoint,output/'weights/best.pt')
            exists = metrics_file.exists()
            with metrics_file.open('a',newline='') as f:
                writer = csv.writer(f)
                if not exists:
                    writer.writerow(['epoch','box_loss','cls_loss','dfl_loss','temporal_AP'])
                writer.writerow([epoch+1,*averages,ap])
        if world>1:
            dist.barrier()
    if world>1:
        dist.destroy_process_group()
