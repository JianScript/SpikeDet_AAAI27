import argparse
import torch
from spikedet.inference import evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weights',required=True)
    p.add_argument('--data',default='configs/datasets/coco.yaml')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--output',default='runs/val')
    p.add_argument('--integer',action='store_true')
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(evaluate(a.weights,a.data,a.device,a.batch,a.imgsz,a.workers,a.output,'integer' if a.integer else 'temporal'))


if __name__=='__main__':
    main()
