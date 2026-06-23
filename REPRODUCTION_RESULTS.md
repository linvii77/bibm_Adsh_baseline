# AdSH Medical Segmentation Baseline — 复现实验详细结果

> 论文：*Class-Imbalanced Semi-Supervised Learning with Adaptive Thresholding* (AdSH, ICML 2022)  
> 任务：医学图像半监督分割 baseline 复现（Synapse + AMOS）  
> 复现日期：2026-06-23  
> 随机种子：seed=0（每个数据集各跑 1 次）

---

## 1. 实验总览

| 数据集 | 标注比例 | 模型 | 训练 epoch | Best eval Dice | Test Mean DSC | 权重文件 |
|--------|----------|------|------------|----------------|---------------|----------|
| **Synapse** | 20% (4/20 vol) | Dual VNet (A+B) | 300 | **33.3%** @ ep240 | **32.48%** | `checkpoints/synapse_20p_seed0/best_model.pth` |
| **AMOS** | 5% (10 vol) | Dual VNet (A+B) | 300 | **35.0%** @ ep260 | **38.22%** | `checkpoints/amos_5p_seed0/best_model.pth` |

评估协议（与 DHC 一致）：
- 推理：滑动窗口 patch=(64,128,128)，stride=(32,16)，A+B logits 平均后 softmax
- 指标：DSC(%)、HD95(voxel)、NSD(%，τ=2)、ASD(voxel)
- 测试集：各数据集 `test.txt` 全部病例

---

## 2. Synapse 20% — 训练详情

### 2.1 数据与划分

| 项目 | 内容 |
|------|------|
| 数据格式 | DHC 风格 3D npy 体积 (`{id}_image.npy`, `{id}_label.npy`) |
| 数据目录 | `synapse_data/npy/`（30 volumes，需自行下载，见 README） |
| 划分文件 | `synapse_data/splits/` |
| Labeled (20%) | 4 volumes：`labeled_20p.txt` |
| Unlabeled (20%) | 16 volumes：`unlabeled_20p.txt` |
| Eval | 4 volumes：`eval.txt`（0001, 0024, 0028, 0036） |
| Test | 6 volumes：`test.txt`（0008, 0027, 0029, 0033, 0037, 0039） |
| 类别数 | 14（1 背景 + 13 前景器官） |

### 2.2 超参数

```
task=synapse, seed=0, max_epoch=300
split_labeled=labeled_20p, split_unlabeled=unlabeled_20p
batch_size=2, base_lr=3e-2, cps_w=0.1, cps_rampup=True
sup_loss=w_ce+dice, cps_loss=wce, mixed_precision=True
patch_size=(64,128,128), n_filters=32, early_stop_patience=100
optimizer=SGD(momentum=0.9), lr_schedule=poly(exponent=0.9)
```

### 2.3 训练过程

| 项目 | 值 |
|------|-----|
| 训练环境 | 本地 RTX 4090 |
| 训练时长 | ~12 min（300 epochs） |
| Best checkpoint | epoch **240**，eval Mean Dice **0.333** |
| Final epoch 300 | eval Mean Dice **0.320** |
| 日志 | `results/synapse_20p_seed0/train.log`（摘要） |

### 2.4 Test 集四项指标（seed0）

| Class | DSC | HD95 | NSD | ASD |
|-------|-----|------|-----|-----|
| Aorta | 54.8 | 7.5 | 66.9 | 2.6 |
| Gallbladder | 55.2 | 7.7 | 71.3 | 3.0 |
| Spleen | 41.1 | 16.1 | 56.1 | 5.5 |
| Left Kidney | 7.0 | 69.4 | 15.1 | 65.8 |
| Right Kidney | 0.0 | 128.0 | 0.0 | 128.0 |
| Liver | 90.3 | 13.3 | 88.7 | 3.6 |
| Stomach | 30.3 | 23.3 | 39.8 | 10.3 |
| Pancreas | 68.7 | 12.6 | 81.2 | 2.5 |
| Duodenum | 58.5 | 9.5 | 75.1 | 2.4 |
| Portal Vein | 0.0 | 128.0 | 0.0 | 128.0 |
| Vena Cava | 16.4 | 20.1 | 26.6 | 4.1 |
| Left Adrenal | 0.0 | 128.0 | 0.0 | 128.0 |
| Right Adrenal | 0.0 | 128.0 | 0.0 | 128.0 |
| **Mean** | **32.48** | **53.19** | **40.06** | **47.06** |

完整评估文件：`results/synapse_20p_seed0/evaluation_4metrics.txt`

---

## 3. AMOS 5% — 训练详情

### 3.1 数据与划分

| 项目 | 内容 |
|------|------|
| 数据格式 | 3D npy (`amos_XXXX_image.npy`, `amos_XXXX_label.npy`) |
| 数据目录 | `$ECCV_ROOT/AMOS/`（需自行准备，见 README） |
| 划分文件 | `$ECCV_ROOT/amos_splits/` |
| Labeled (5%) | 10 volumes：`labeled_5p.txt` |
| Unlabeled (5%) | 其余训练集：`unlabeled_5p.txt` |
| Eval | `eval.txt` |
| Test | 120 volumes：`test.txt` |
| 类别数 | 16（1 背景 + 15 前景器官） |

### 3.2 超参数

```
task=amos, seed=0, max_epoch=300
split_labeled=labeled_5p, split_unlabeled=unlabeled_5p
batch_size=2, base_lr=3e-2, cps_w=0.1, cps_rampup=True
sup_loss=w_ce+dice, cps_loss=wce, mixed_precision=True
num_workers=4, early_stop_patience=50
```

### 3.3 训练过程

| 项目 | 值 |
|------|-----|
| 训练环境 | HPC XJTLU（gpua800，1×A800） |
| Best checkpoint | epoch **260**，eval Mean Dice **0.350** |
| Final epoch 300 | eval Mean Dice **0.350** |
| 日志 | `results/amos_5p_seed0/train_summary.txt` |

### 3.4 Test 集四项指标（seed0）

| Class | DSC | HD95 | NSD | ASD |
|-------|-----|------|-----|-----|
| Spleen | 65.2 | 25.1 | 69.0 | 10.6 |
| Right Kidney | 62.8 | 31.8 | 68.5 | 15.7 |
| Left Kidney | 52.0 | 37.6 | 58.3 | 18.4 |
| Gallbladder | 6.7 | 119.5 | 6.7 | 119.5 |
| Esophagus | 0.0 | 128.0 | 0.0 | 128.0 |
| Liver | 83.9 | 21.1 | 82.6 | 5.4 |
| Stomach | 38.9 | 44.9 | 40.2 | 18.3 |
| Aorta | 66.6 | 22.6 | 73.2 | 4.6 |
| IVC | 58.8 | 21.1 | 66.2 | 10.9 |
| Pancreas | 36.0 | 31.4 | 42.8 | 12.7 |
| Right Adrenal | 0.0 | 128.0 | 0.0 | 128.0 |
| Left Adrenal | 0.0 | 128.0 | 0.0 | 128.0 |
| Duodenum | 14.6 | 48.3 | 21.0 | 29.0 |
| Bladder | 68.6 | 11.4 | 72.8 | 4.4 |
| Prostate/Uterus | 19.2 | 103.5 | 19.2 | 103.5 |
| **Mean** | **38.22** | **60.15** | **41.36** | **49.13** |

完整评估文件：`results/amos_5p_seed0/evaluation_4metrics.txt`

---

## 4. 一键复现评估（使用本仓库权重）

### Synapse

```bash
export SYNAPSE_DATA_ROOT=./synapse_data   # 需含 npy/ 和 splits/
python evaluate_4metrics.py \
  --task synapse \
  --exp Task_synapse_20p/adsh/seed0 \
  --ckpt checkpoints/synapse_20p_seed0/best_model.pth \
  --gpu 0
```

期望输出 Mean DSC ≈ **32.48**（允许 ±0.1 浮点误差）。

### AMOS

```bash
export ECCV_ROOT=/path/to/ECCV   # 需含 AMOS/ 和 amos_splits/
python evaluate_4metrics.py \
  --task amos \
  --exp Task_amos_5p/adsh/seed0 \
  --ckpt checkpoints/amos_5p_seed0/best_model.pth \
  --gpu 0
```

期望输出 Mean DSC ≈ **38.22**。AMOS test 集 120 例，推理+指标计算约 2 小时（RTX 4090）。

---

## 5. 重新训练（可选）

```bash
# Synapse 20%
bash run_adsh_single.sh 0 synapse 20 0

# AMOS 5%
bash run_adsh_single.sh 0 amos 5 0
```

训练完成后将 `logs/Task_*/adsh/seed0/ckpts/best_model.pth` 用于评估。

---

## 6. 备注

1. **checkpoint 格式**：`best_model.pth` 含 `A`、`B` 两个 VNet 的 state_dict，评估时取平均。
2. **空类惩罚**：预测或标签为空时，DSC=0，HD95/ASD=128（与 DHC 评估脚本一致）。
3. **与 DHC 论文对比**：DHC Synapse 20% 约 47% Dice（3-fold + 不同评估流程）；本结果为单 seed、单 fold，仅作 AdSH baseline 参考。
4. **依赖版本**：PyTorch ≥1.10，medpy，scipy，tqdm，tensorboard。

---

## 7. 文件清单

```
bibm_Adsh_baseline/
├── REPRODUCTION_RESULTS.md      # 本文件
├── README.md                    # 环境配置与数据准备
├── requirements.txt
├── train_medical.py             # AdSH 医学分割训练
├── evaluate_4metrics.py         # DSC/HD95/NSD/ASD 评估
├── run_adsh_single.sh           # 单 seed 训练
├── run_eval.sh                  # 一键评估（使用仓库权重）
├── medical/                     # 模型、数据、损失、推理
├── synapse_data/splits/         # Synapse 划分（不含 npy 体积）
├── checkpoints/
│   ├── synapse_20p_seed0/best_model.pth
│   └── amos_5p_seed0/best_model.pth
└── results/
    ├── synapse_20p_seed0/
    └── amos_5p_seed0/
```
