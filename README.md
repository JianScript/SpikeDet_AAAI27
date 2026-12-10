# Unleashing SNNs for Object Detection with Time-Modulated Neuron and Dual-Stream Spiking Attention (AAAI 2027)

[English](README.md) | [简体中文](README_zh-CN.md)

Official implementation of **SpikeDet**, accepted at **AAAI 2027**.

[Paper (arXiv:2612.14713)](https://arxiv.org/abs/2612.14713)

## Abstract

Brain-inspired Spiking Neural Networks (SNNs) offer remarkable energy efficiency but still lag behind Artificial Neural Networks (ANNs) in fundamental tasks like object detection, primarily due to the precision bottleneck and limited spatial modeling. To narrow this gap, we propose SpikeDet, a fully spiking object detector that redefines both the microscopic neuron model and macroscopic attention mechanism. At its core, the bio-inspired TM-LIF neuron, with time-modulated membrane dynamics, enhances representational precision and achieves finer input pattern recognition, while maintaining computational efficiency. Building upon this, the proposed Dual-Stream Spiking Attention employs a QV-only design that integrates GlobalMixer and LocalAmplifier modules, facilitating effective spatial semantic modeling with linear complexity. Together, these innovations empower SpikeDet to achieve the state-of-the-art performance across multiple object detection benchmarks with minimal energy consumption. On the widely used COCO dataset, SpikeDet achieves **68.3% mAP@50** and **51.9% mAP@50:95**, setting a new milestone in SNN-based detection and even surpassing several popular ANN models. Extensive ablation studies and evaluations across additional vision tasks further validate the effectiveness and generality of our approach.

## Repository

Standalone implementation of SpikeDet-S/M/L/X with integer-activation training and multi-step inference. Place the pretrained checkpoints in `weights/`. TM-LIF and DSSA are implemented in `spikedet/nn/tmlif.py` and `spikedet/nn/dssa.py`.

Model YAML files use `backbone`/`head` sections with `[from, repeats, module, args]` rows. Channels and repeat counts are specified for each scale; input channels are inferred automatically.

```text
SpikeDet_AAAI27/
├── spikedet/
│   ├── nn/
│   │   ├── tmlif.py
│   │   ├── dssa.py
│   │   ├── blocks.py
│   │   └── head.py
│   ├── model.py
│   ├── training.py
│   └── inference.py
├── configs/
│   ├── models/
│   └── datasets/coco.yaml
├── weights/
├── train.py
├── val.py
├── predict.py
└── requirements.txt
```

Based on YOLOv12 and Ultralytics YOLO; see [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Environment

Tested with Python 3.11, PyTorch 2.2.2, torchvision 0.17.2, and CUDA 12.1. Run commands from the `SpikeDet_AAAI27` directory.

```bash
conda create -n spikedet python=3.11 -y
conda activate spikedet
pip install -r requirements.txt
```

## Inference

Download the pretrained weights from GitHub Releases and save them at these paths relative to the repository root:

- [SpikeDet-S](https://github.com/JianScript/SpikeDet_AAAI27/releases/download/weights-v1/SpikeDet-S.pt): `weights/SpikeDet-S.pt`
- [SpikeDet-M](https://github.com/JianScript/SpikeDet_AAAI27/releases/download/weights-v1/SpikeDet-M.pt): `weights/SpikeDet-M.pt`
- [SpikeDet-L](https://github.com/JianScript/SpikeDet_AAAI27/releases/download/weights-v1/SpikeDet-L.pt) (T=4): `weights/SpikeDet-L.pt`
- [SpikeDet-X](https://github.com/JianScript/SpikeDet_AAAI27/releases/download/weights-v1/SpikeDet-X.pt): `weights/SpikeDet-X.pt`

```bash
python predict.py --weights weights/SpikeDet-S.pt --source path/to/image.jpg --device cuda:0
```

`--source` accepts an image or a directory. Inference automatically uses multi-step mode and reads the number of timesteps from the checkpoint: S/M/X use eight timesteps, and L uses four. Results are saved to `runs/predict/`. Replace `SpikeDet-S.pt` with `SpikeDet-M.pt`, `SpikeDet-L.pt`, or `SpikeDet-X.pt` to use another scale.

## Evaluation

Prepare COCO 2017 images under `images/{train2017,val2017}/`, YOLO labels under `labels/{train2017,val2017}/`, image lists `train2017.txt` and `val2017.txt`, and official annotations `annotations/instances_val2017.json`. Set the dataset root using `path` in [configs/datasets/coco.yaml](configs/datasets/coco.yaml). Image-list entries are relative to the list file, for example `./images/val2017/000000000139.jpg`.

```bash
python val.py --weights weights/SpikeDet-S.pt --data configs/datasets/coco.yaml --batch 16 --device cuda:0 --output runs/val_s
```

Evaluation uses multi-step inference and official COCOeval. Results are saved to `runs/val_s/`. Add `--integer` for integer-activation evaluation.

## Training

Single GPU:

```bash
python train.py --scale s --data configs/datasets/coco.yaml --epochs 600 --batch 16 --device cuda:0 --output runs/train_s
```

Multiple GPUs:

```bash
torchrun --standalone --nproc_per_node=8 train.py --scale s --data configs/datasets/coco.yaml --epochs 600 --batch 128 --output runs/train_s_ddp
```

Use `--scale s`, `m`, `l`, or `x`. `--batch` specifies the global batch size across all GPUs. `--steps` sets T for training; defaults are 8 for S/M/X and 4 for L. Training uses integer activations; validation automatically uses multi-step inference. Checkpoints are saved under the output directory's `weights/` folder and can be used directly for inference.

## Reference

If you find this repo useful, please cite our paper:

```bibtex
@article{zhang2026unleashing,
  title={Unleashing {SNNs} for Object Detection with Time-Modulated Neuron and Dual-Stream Spiking Attention},
  author={Zhang, Jianshu and Ren, Yuji and Huang, Wei and Yuan, Xinzhe and Chen, Zhuo and Ye, Nanyang and Gu, Qinying},
  journal={arXiv preprint arXiv:2612.14713},
  year={2026},
  doi={10.48550/arXiv.2612.14713},
  url={https://arxiv.org/abs/2612.14713}
}
```
