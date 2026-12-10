# Unleashing SNNs for Object Detection with Time-Modulated Neuron and Dual-Stream Spiking Attention (AAAI 2027)

[English](README.md) | [简体中文](README_zh-CN.md)

**SpikeDet** 官方实现，论文已被 **AAAI 2027** 接收。

[论文（arXiv:2612.14713）](https://arxiv.org/abs/2612.14713)

## 摘要

受脑启发的脉冲神经网络（SNN）具有显著的能效优势，但受限于表示精度和空间建模能力，在目标检测等基础任务上仍落后于人工神经网络（ANN）。为缩小这一差距，我们提出全脉冲目标检测器 SpikeDet，从微观神经元模型和宏观注意力机制两个层面进行改进。其中，受生物机制启发的 TM-LIF 神经元引入时间调制的膜电位动态，在保持计算效率的同时提升表示精度，实现更精细的输入模式识别。在此基础上，双流脉冲注意力（DSSA）采用仅含查询流和值流的 QV 设计，结合 GlobalMixer 和 LocalAmplifier，以线性复杂度实现有效的空间语义建模。两者共同使 SpikeDet 在多个目标检测基准上以较低能耗取得领先表现。在 COCO 数据集上，SpikeDet 达到 **68.3% mAP@50** 和 **51.9% mAP@50:95**，并超过多种常用 ANN 模型。消融实验及其他视觉任务上的评估进一步验证了该方法的有效性与通用性。

## 代码仓库

本仓库提供可独立运行的 SpikeDet-S/M/L/X，支持整数激活训练和多步推理。请将预训练权重放到 `weights/`。TM-LIF 和 DSSA 分别实现于 `spikedet/nn/tmlif.py` 和 `spikedet/nn/dssa.py`。

模型 YAML 使用 `backbone`/`head` 分段，每行为 `[from, repeats, module, args]`。通道数和重复次数按各尺寸直接指定，输入通道自动推导。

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

代码基于 YOLOv12 和 Ultralytics YOLO，许可证及来源说明见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。

## 环境

已在 Python 3.11、PyTorch 2.2.2、torchvision 0.17.2 和 CUDA 12.1 环境验证。以下命令均在 `SpikeDet_AAAI27` 目录内执行。

```bash
conda create -n spikedet python=3.11 -y
conda activate spikedet
pip install -r requirements.txt
```

## 推理

从 GitHub Releases 下载预训练权重，并按以下路径保存（相对于仓库根目录）：

- [SpikeDet-S](https://github.com/JianScript/SpikeDet_AAAI27/releases/download/weights-v1/SpikeDet-S.pt)：`weights/SpikeDet-S.pt`
- [SpikeDet-M](https://github.com/JianScript/SpikeDet_AAAI27/releases/download/weights-v1/SpikeDet-M.pt)：`weights/SpikeDet-M.pt`
- [SpikeDet-L](https://github.com/JianScript/SpikeDet_AAAI27/releases/download/weights-v1/SpikeDet-L.pt)（T=4）：`weights/SpikeDet-L.pt`
- [SpikeDet-X](https://github.com/JianScript/SpikeDet_AAAI27/releases/download/weights-v1/SpikeDet-X.pt)：`weights/SpikeDet-X.pt`

```bash
python predict.py --weights weights/SpikeDet-S.pt --source path/to/image.jpg --device cuda:0
```

`--source` 支持单张图像或图像目录。推理自动采用多步模式，并从权重中读取时间步数：S/M/X 使用八步，L 使用四步。结果保存至 `runs/predict/`。使用其他尺寸时，将权重名称替换为 `SpikeDet-M.pt`、`SpikeDet-L.pt` 或 `SpikeDet-X.pt`。

## 评测

准备 COCO 2017 图像 `images/{train2017,val2017}/`、YOLO 标签 `labels/{train2017,val2017}/`、图像列表 `train2017.txt` 和 `val2017.txt`，以及官方标注 `annotations/instances_val2017.json`。在 [configs/datasets/coco.yaml](configs/datasets/coco.yaml) 中设置数据集根目录 `path`。图像列表中的路径相对于列表文件，例如 `./images/val2017/000000000139.jpg`。

```bash
python val.py --weights weights/SpikeDet-S.pt --data configs/datasets/coco.yaml --batch 16 --device cuda:0 --output runs/val_s
```

评测默认使用多步推理和官方 COCOeval，结果保存至 `runs/val_s/`。添加 `--integer` 可使用整数激活进行评测。

## 训练

单卡训练：

```bash
python train.py --scale s --data configs/datasets/coco.yaml --epochs 600 --batch 16 --device cuda:0 --output runs/train_s
```

多卡训练：

```bash
torchrun --standalone --nproc_per_node=8 train.py --scale s --data configs/datasets/coco.yaml --epochs 600 --batch 128 --output runs/train_s_ddp
```

`--scale` 可选 `s`、`m`、`l`、`x`。`--batch` 指定所有 GPU 合计的全局 batch size。`--steps` 设置训练的时间步数 T，S/M/X 默认为 8，L 默认为 4。训练使用整数激活，验证自动切换至多步推理。检查点保存在输出目录的 `weights/` 子目录，可直接用于推理。

## Reference

如果你觉得本仓库有帮助，欢迎引用我们的论文：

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
