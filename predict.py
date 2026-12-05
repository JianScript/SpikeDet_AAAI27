import argparse
import torch
from spikedet.inference import predict


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weights',required=True)
    p.add_argument('--source',required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--conf',type=float,default=.25)
    p.add_argument('--iou',type=float,default=.7)
    p.add_argument('--output',default='runs/predict')
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    predict(a.weights,a.source,a.output,a.device,a.imgsz,a.conf,a.iou)


if __name__=='__main__':
    main()
