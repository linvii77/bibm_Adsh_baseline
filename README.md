# AdSH Medical Segmentation Baseline (BIBM)

[AdSH](https://proceedings.mlr.press/v162/guo22e.html) (ICML 2022) 在 **Synapse 20%** 与 **AMOS 5%** 半监督分割任务上的 baseline 复现。

详细实验结果见 **[REPRODUCTION_RESULTS.md](REPRODUCTION_RESULTS.md)**。

## 快速开始

### 1. 环境

```bash
conda create -n adsh-med python=3.10 -y
conda activate adsh-med
pip install -r requirements.txt
```

需要 CUDA GPU。首次克隆请安装 Git LFS 并拉取权重：

```bash
git lfs install
git lfs pull
```

### 2. 数据准备

#### Synapse

```bash
# 目录结构
synapse_data/
├── npy/          # 30 个体积: 0001_image.npy, 0001_label.npy, ...
└── splits/       # 已包含在仓库中
```

npy 数据可从 DHC 项目获取（`synapse_data/npy/`），或从 HPC：
`zimuzhang2302@login.hpc.xjtlu.edu.cn:/path/to/DHC_bibm/synapse_data/npy`

```bash
export SYNAPSE_DATA_ROOT=./synapse_data
```

#### AMOS

```bash
# 设置 ECCV 根目录（需含 AMOS npy 与 amos_splits）
export ECCV_ROOT=/path/to/ECCV
# ECCV/AMOS/amos_XXXX_image.npy
# ECCV/amos_splits/*.txt
```

### 3. 使用仓库权重直接评估（复现论文表格指标）

```bash
bash run_eval.sh synapse   # 期望 Mean DSC ≈ 32.48
bash run_eval.sh amos      # 期望 Mean DSC ≈ 38.22（约 2h）
```

或手动：

```bash
python evaluate_4metrics.py --task synapse \
  --ckpt checkpoints/synapse_20p_seed0/best_model.pth \
  --exp Task_synapse_20p/adsh/seed0 --gpu 0

python evaluate_4metrics.py --task amos \
  --ckpt checkpoints/amos_5p_seed0/best_model.pth \
  --exp Task_amos_5p/adsh/seed0 --gpu 0
```

### 4. 重新训练

```bash
bash run_adsh_single.sh <GPU_ID> <TASK> <PCT> <SEED>
# 示例
bash run_adsh_single.sh 0 synapse 20 0
bash run_adsh_single.sh 0 amos 5 0
```

权重保存在 `logs/Task_<task>_<pct>p/adsh/seed<seed>/ckpts/best_model.pth`。

## 仓库结构

| 路径 | 说明 |
|------|------|
| `train_medical.py` | AdSH 双 VNet 训练主程序 |
| `evaluate_4metrics.py` | 滑动窗口推理 + DSC/HD95/NSD/ASD |
| `medical/` | VNet、数据加载、损失、推理 |
| `checkpoints/` | 两个数据集的 best 权重（Git LFS） |
| `results/` | 评估结果与训练日志摘要 |
| `synapse_data/splits/` | Synapse 数据划分 |

## 引用

```bibtex
@inproceedings{guo2022adsh,
  title={Class-Imbalanced Semi-Supervised Learning with Adaptive Thresholding},
  author={Lan-Zhe Guo and Yu-Feng Li},
  booktitle={ICML},
  year={2022}
}
```
