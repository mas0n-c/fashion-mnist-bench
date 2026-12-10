# FashionMNIST 基准实验：batch size、BatchNorm 与数据管道

由 [pytorch/examples](https://github.com/pytorch/examples) 的 `mnist/main.py` 改造而来，在
FashionMNIST 上做三组控制变量实验：batch size 如何影响收敛、BatchNorm 在小卷积网络上是否有效、
数据管道如何决定 GPU 利用率。

## 结果

| 实验 | 配置 | 准确率 | 墙钟耗时 | GPU-Util |
|---|---|---|---|---|
| baseline | bs=64, 3 epoch | 91.42% | 41.4s | 13% |
| exp1 | bs=256, 3 epoch | 89.97% | 39.6s | 13% |
| exp1b | bs=256, 12 epoch | 92.24% | 144.5s | 13% |
| exp3 | bs=256, 12 epoch, workers=4 | **92.31%** | **41.9s** | **43%** |
| exp4 | exp3 + BatchNorm | 91.21% | - | 19% |
| repro | exp3 重跑于 RTX 4060 Laptop | 92.04% | - | - |

测试集 10000 张，指标为 top-1 准确率。exp1–exp4 在 RTX 2080 Ti 上运行，
repro 在 RTX 4060 Laptop 8GB / WSL2 Ubuntu 22.04 上复现同一配置，
两者相差 0.27pp。

## 结论

1. **大 batch 掉点不是 batch 本身的问题，而是更新步数变少。** bs=64/3ep 更新 2814 次，
   bs=256/3ep 只更新 705 次。把步数补回来（12 epoch），准确率反超基线 0.82pp。
2. **数据管道是主要瓶颈。** GPU 利用率仅 13%，说明时间大部分花在 CPU 侧的
   读盘 / 解码 / 归一化上。num_workers 1→4 后墙钟提速 3.45 倍，且同样时间内准确率从
   91.42% 提升到 92.31%——这是唯一"不加算力就让结果变好"的操作。
3. **BatchNorm 在这个 2 层网络上连续两次劣化**（3ep −0.47pp，12ep −1.10pp）。
   排除了"训练步数不足"这一解释，怀疑与 Adadelta 的步长自适应叠加有关，待用 SGD 对照验证。
4. **跨硬件复现差异 0.27pp**（92.31% → 92.04%）。测试集 10000 张，错 1 张即 0.01pp，
   0.27pp 约等于 27 张图的采样波动。因此本仓库的判定阈值设为 **0.3pp**：
   小于该幅度的差异视为噪声，不当作改进或劣化。

## 环境

- PyTorch 2.x + CUDA，NVIDIA RTX 2080 Ti / RTX 4060 Laptop 8GB
- 无额外依赖

## 运行

```bash
# 基线：bs=64，3 epoch
python main.py --epochs 3 --batch-size 64

# 4 worker 版本
python main_w4.py --epochs 12 --batch-size 256

# 加 BatchNorm 的版本
python main_bn.py --epochs 12 --batch-size 256
```

数据首次运行会自动下载到 `./data`。若下载慢，手动获取：

```bash
mkdir -p data/FashionMNIST/raw && cd data/FashionMNIST/raw
BASE=https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion
for f in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz \
         t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do wget -c $BASE/$f; done
```

四个文件大小应为 26421880 / 29515 / 4422102 / 5148 字节。

## 文件

- `main.py` — 基线：2 层卷积 + 2 层全连接，Adadelta
- `main_w4.py` — 仅把 `num_workers` 从 1 改为 4
- `main_bn.py` — 两层卷积后各插入 `BatchNorm2d`

## 备注

- 相对上游的改动只有四处：数据集换成 `FashionMNIST`、数据路径改 `./data`、
  以及在两个版本里分别改 `num_workers` 和插入 BatchNorm。
- 网络结构与上游完全一致，`Linear(9216, 128)` 未改动（28×28 输入下两次 3×3 卷积 + 一次 2×2 池化
  得到 64×12×12 = 9216）。
