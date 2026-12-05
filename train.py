import argparse
from spikedet.training import train


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scale',choices=['s','m','l','x'],default='s')
    p.add_argument('--data',default='configs/datasets/coco.yaml')
    p.add_argument('--weights')
    p.add_argument('--resume')
    p.add_argument('--epochs',type=int,default=600)
    p.add_argument('--batch',type=int)
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--steps',type=int)
    p.add_argument('--lr0',type=float,default=.01)
    p.add_argument('--lrf',type=float,default=.01)
    p.add_argument('--momentum',type=float,default=.937)
    p.add_argument('--weight-decay',type=float,default=.0005)
    p.add_argument('--warmup-epochs',type=float,default=3.)
    p.add_argument('--close-mosaic',type=int,default=10)
    p.add_argument('--mosaic',type=float,default=1.)
    p.add_argument('--mixup',type=float,default=0.)
    p.add_argument('--copy-paste',type=float,default=.1)
    p.add_argument('--amp',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--val-every',type=int,default=1)
    p.add_argument('--val-batch',type=int,default=8)
    p.add_argument('--output',default='runs/train')
    a = p.parse_args()
    a.batch = a.batch or (64 if a.scale=='x' else 128)
    train(a)


if __name__=='__main__':
    main()
