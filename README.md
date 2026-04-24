下面是一份可以直接交给 Codex 的 Markdown 版项目实现规格书。你可以保存为 `PROJECT_SPEC.md`，然后让 Codex 按照这个文档完整生成实验代码、配置、脚本和报告素材。

---

````markdown
# Project II – Output Space UDA and LMM Transfer：完整实验实现规格书

## 0. 项目背景与总目标

本项目包含两个核心任务：

1. **Task I：Output Space UDA / Self-Training for Domain Adaptation**
   - 目标是在不同 source → target 数据集迁移场景下，比较多种基于 self-training 的无监督领域自适应方法。
   - 需要实现并评估：
     - Vanilla Self-Training
     - Class-Balanced Self-Training
     - Confidence Regularized Self-Training

2. **Task II：Large Multimodal Model Knowledge Transfer**
   - 目标是研究如何利用 CLIP 这类大规模视觉语言模型的知识迁移到下游分类任务。
   - 需要实现并评估：
     - CLIP Zero-shot baseline
     - CLIP-Adapter
     - Tip-Adapter

项目要求在多个 source → target 数据集对上进行实验，并在最终报告中展示定量结果、定性结果、可视化分析，以及不同方法的优缺点讨论。项目说明要求覆盖最多五组数据集对，包括 MNIST → USPS、SVHN → MNIST、Amazon → Webcam、Art → Real-World、Photo → Sketch，并需要提交 PDF 报告；若使用生成式 AI，需要在报告中声明。项目截止时间为 **April 30, 2026**。项目原始要求来自课程文件。:contentReference[oaicite:0]{index=0}

---

# 1. 项目最终交付物

最终代码仓库需要包含以下内容：

```text
project_uda_lmm_transfer/
├── README.md
├── PROJECT_SPEC.md
├── requirements.txt
├── environment.yml
├── configs/
│   ├── task1_uda/
│   │   ├── mnist_usps.yaml
│   │   ├── svhn_mnist.yaml
│   │   ├── office31_amazon_webcam.yaml
│   │   ├── officehome_art_real.yaml
│   │   └── pacs_photo_sketch.yaml
│   └── task2_lmm/
│       ├── mnist_usps.yaml
│       ├── svhn_mnist.yaml
│       ├── office31_amazon_webcam.yaml
│       ├── officehome_art_real.yaml
│       └── pacs_photo_sketch.yaml
├── data/
│   └── README.md
├── scripts/
│   ├── download_datasets.py
│   ├── run_task1_all.sh
│   ├── run_task2_all.sh
│   ├── run_all_experiments.sh
│   ├── aggregate_results.py
│   └── generate_report_assets.py
├── src/
│   ├── common/
│   │   ├── seed.py
│   │   ├── logger.py
│   │   ├── metrics.py
│   │   ├── visualization.py
│   │   ├── checkpoint.py
│   │   └── registry.py
│   ├── datasets/
│   │   ├── transforms.py
│   │   ├── digit_datasets.py
│   │   ├── office31.py
│   │   ├── officehome.py
│   │   ├── pacs.py
│   │   ├── datamodule.py
│   │   └── classnames.py
│   ├── models/
│   │   ├── cnn_digits.py
│   │   ├── resnet_classifier.py
│   │   ├── clip_backbone.py
│   │   ├── clip_adapter.py
│   │   └── tip_adapter.py
│   ├── task1_uda/
│   │   ├── train_source.py
│   │   ├── pseudo_label.py
│   │   ├── self_training.py
│   │   ├── methods.py
│   │   └── evaluate.py
│   ├── task2_lmm/
│   │   ├── zero_shot_clip.py
│   │   ├── train_clip_adapter.py
│   │   ├── eval_tip_adapter.py
│   │   └── evaluate.py
│   └── analysis/
│       ├── plot_curves.py
│       ├── plot_confusion_matrix.py
│       ├── plot_tsne.py
│       ├── compare_methods.py
│       └── qualitative_samples.py
├── outputs/
│   ├── task1_uda/
│   ├── task2_lmm/
│   └── report_assets/
└── report/
    ├── report_template.md
    ├── ai_declaration.md
    └── final_report_assets/
````

---

# 2. 实验总体设计

## 2.1 数据集对

需要支持以下五组 source → target domain adaptation setting：

| ID | Dataset Pair     | Source           | Target                 | Task Type             |
| -- | ---------------- | ---------------- | ---------------------- | --------------------- |
| D1 | MNIST → USPS     | MNIST            | USPS                   | Digit classification  |
| D2 | SVHN → MNIST     | SVHN             | MNIST                  | Digit classification  |
| D3 | Amazon → Webcam  | Office-31 Amazon | Office-31 Webcam       | Object classification |
| D4 | Art → Real-World | Office-Home Art  | Office-Home Real-World | Object classification |
| D5 | Photo → Sketch   | PACS Photo       | PACS Sketch            | Object classification |

所有实验都需要统一输出：

```text
outputs/
├── task1_uda/
│   └── <dataset_pair>/<method>/<seed>/
│       ├── config.yaml
│       ├── training_log.jsonl
│       ├── metrics.json
│       ├── best_model.pt
│       ├── pseudo_label_stats.csv
│       ├── curves.png
│       ├── confusion_matrix.png
│       ├── tsne_source_target.png
│       └── qualitative_samples.png
└── task2_lmm/
    └── <dataset_pair>/<method>/<seed>/
        ├── config.yaml
        ├── training_log.jsonl
        ├── metrics.json
        ├── best_model.pt
        ├── curves.png
        ├── confusion_matrix.png
        ├── tsne_clip_features.png
        └── qualitative_samples.png
```

## 2.2 随机种子

所有实验默认运行三个 seeds：

```yaml
seeds: [0, 1, 2]
```

最终结果需要报告：

```text
mean accuracy ± std
```

同时保存每个 seed 的独立结果。

---

# 3. Task I：Output Space UDA Self-Training

## 3.1 Task I 目标

Task I 需要 benchmark 三类 self-training 方法：

1. **Vanilla Self-Training**
2. **Class-Balanced Self-Training**
3. **Confidence Regularized Self-Training**

实验流程：

```text
Step 1: 用 source labeled data 训练 source-only classifier
Step 2: 用 source model 对 unlabeled target data 生成 pseudo labels
Step 3: 按照不同 self-training 策略筛选或加权 pseudo labels
Step 4: 使用 source labeled data + target pseudo-labeled data 继续训练
Step 5: 在 target test set 上评估
Step 6: 记录 pseudo label 质量、类别分布、置信度分布、最终准确率
```

需要额外实现一个 baseline：

```text
Source-only baseline
```

所以 Task I 最终方法包括：

| Method                               | Description                              |
| ------------------------------------ | ---------------------------------------- |
| Source-only                          | 只在 source labeled data 上训练，然后直接测试 target |
| Vanilla Self-Training                | 选择高置信度 target 样本作为 pseudo-labeled data   |
| Class-Balanced Self-Training         | 对每个类别分别选择 pseudo label，避免类别不均衡           |
| Confidence Regularized Self-Training | 使用置信度正则项，使模型对 target prediction 更稳定、更可靠  |

---

## 3.2 Task I 模型架构

### 3.2.1 Digit datasets: MNIST / USPS / SVHN

使用轻量 CNN：

```python
ConvBlock(1 or 3 -> 32)
ConvBlock(32 -> 64)
MaxPool
ConvBlock(64 -> 128)
GlobalAvgPool
Linear(128 -> num_classes)
```

要求：

* MNIST / USPS 输入统一处理为 `1 x 28 x 28`
* SVHN 输入可以处理为 `3 x 32 x 32`
* 对 SVHN → MNIST：

  * 方案 A：把 MNIST 灰度图复制成 3 channel
  * 方案 B：把 SVHN 转成 grayscale
  * 推荐实现 A，保证 source RGB 信息完整

### 3.2.2 Office-31 / Office-Home / PACS

使用 ResNet-50 backbone：

```text
torchvision.models.resnet50(pretrained=True)
replace final fc with num_classes classifier
```

要求：

* ImageNet normalization
* image size: 224 × 224
* 支持 freeze backbone / finetune backbone
* 默认 finetune last block + classifier
* 配置中可选：

```yaml
model:
  backbone: resnet50
  pretrained: true
  freeze_backbone: false
  freeze_until_layer: layer3
```

---

## 3.3 Task I 方法细节

### 3.3.1 Source-only baseline

训练目标：

```math
L_source = CE(f_\theta(x_s), y_s)
```

流程：

```text
for epoch in source_epochs:
    sample source batch
    compute cross entropy loss
    update model
evaluate on target test
```

输出：

```json
{
  "method": "source_only",
  "target_acc": ...,
  "source_val_acc": ...,
  "best_epoch": ...
}
```

---

### 3.3.2 Vanilla Self-Training

Pseudo label 生成：

```math
p_t = softmax(f_\theta(x_t))
\hat{y}_t = argmax(p_t)
c_t = max(p_t)
```

选择规则：

```text
select target samples where confidence >= threshold
```

默认配置：

```yaml
pseudo_label:
  threshold: 0.9
  update_every: 1
  max_pseudo_per_epoch: null
```

训练目标：

```math
L = L_source + lambda_t * L_pseudo
```

其中：

```math
L_pseudo = CE(f_\theta(x_t), \hat{y}_t)
```

实现要求：

* 每个 epoch 重新生成 pseudo labels
* 记录每个 epoch 的：

  * pseudo label 数量
  * 平均置信度
  * 每一类 pseudo label 数量
  * target validation/test accuracy
* 如果某个 epoch 没有样本超过 threshold，自动降低 threshold，但必须记录：

```text
threshold = max(min_threshold, threshold - threshold_decay)
```

配置：

```yaml
pseudo_label:
  threshold: 0.9
  min_threshold: 0.5
  threshold_decay: 0.05
```

---

### 3.3.3 Class-Balanced Self-Training

目的：

Vanilla self-training 容易偏向 source model 更有信心的类别，因此 pseudo labels 会类别不均衡。Class-balanced self-training 需要让每个类别都有机会被选择。

实现方式：

```text
For each class k:
    collect target samples predicted as class k
    sort by confidence descending
    select top ratio or top K samples
```

默认选择策略：

```yaml
class_balanced:
  mode: top_ratio
  top_ratio: 0.2
  min_per_class: 5
  max_per_class: null
```

算法：

```python
for class_id in range(num_classes):
    indices_k = where(pred_label == class_id)
    sort indices_k by confidence descending
    select top ceil(top_ratio * len(indices_k))
    ensure at least min_per_class if available
```

训练 loss：

```math
L = L_source + lambda_t * CE(f_\theta(x_t), \hat{y}_t)
```

必须记录：

```text
selected samples per class
pseudo label entropy
class distribution KL divergence against uniform distribution
per-class target accuracy
```

分析重点：

* 是否缓解类别偏置
* 对 tail classes 是否有提升
* 是否会引入低置信度错误 pseudo labels

---

### 3.3.4 Confidence Regularized Self-Training

目标：

在 self-training 时不仅使用 pseudo labels，还加入 confidence regularization，避免模型在 target domain 上过度自信或不稳定。

需要实现两种正则项，并通过配置选择：

#### Option A: Entropy Minimization

鼓励模型对 target samples 产生低熵、高确定性的预测。

```math
L_ent = - \frac{1}{N} \sum_i \sum_c p_{i,c} \log p_{i,c}
```

总 loss：

```math
L = L_source + \lambda_p L_pseudo + \lambda_e L_ent
```

#### Option B: Confidence Penalty / Confidence Regularization

避免模型过度集中到错误 pseudo label，可加入置信度平滑项。

```math
L_conf = \frac{1}{N} \sum_i (max(p_i) - \tau)^2
```

其中 `tau` 是目标置信度，例如 0.9。

总 loss：

```math
L = L_source + \lambda_p L_pseudo + \lambda_c L_conf
```

配置：

```yaml
confidence_regularization:
  type: entropy_minimization
  lambda_entropy: 0.01
  lambda_conf: 0.01
  target_confidence: 0.9
```

要求：

* 默认实现 entropy minimization
* 同时保留 confidence penalty 可选实现
* 记录：

  * target prediction entropy
  * average max confidence
  * pseudo label accuracy if target labels are available for analysis only
  * confidence histogram

注意：

target train labels 在 UDA 训练过程中不能用于训练，只能用于离线分析 pseudo label quality。

---

## 3.4 Task I 训练流程

完整流程：

```bash
python -m src.task1_uda.train_source \
  --config configs/task1_uda/mnist_usps.yaml \
  --method source_only \
  --seed 0

python -m src.task1_uda.self_training \
  --config configs/task1_uda/mnist_usps.yaml \
  --method vanilla \
  --seed 0

python -m src.task1_uda.self_training \
  --config configs/task1_uda/mnist_usps.yaml \
  --method class_balanced \
  --seed 0

python -m src.task1_uda.self_training \
  --config configs/task1_uda/mnist_usps.yaml \
  --method confidence_regularized \
  --seed 0
```

批量运行：

```bash
bash scripts/run_task1_all.sh
```

---

## 3.5 Task I 配置文件示例

```yaml
project:
  name: task1_uda_mnist_usps

dataset:
  name: mnist_usps
  source: mnist
  target: usps
  num_classes: 10
  image_size: 28
  channels: 1
  data_root: ./data

model:
  type: cnn_digits
  pretrained: false

training:
  source_epochs: 30
  self_training_epochs: 30
  batch_size: 128
  lr: 0.001
  weight_decay: 0.0005
  optimizer: adam
  scheduler: cosine
  num_workers: 4

pseudo_label:
  threshold: 0.9
  min_threshold: 0.5
  threshold_decay: 0.05
  update_every: 1

class_balanced:
  mode: top_ratio
  top_ratio: 0.2
  min_per_class: 5

confidence_regularization:
  type: entropy_minimization
  lambda_entropy: 0.01
  lambda_conf: 0.01
  target_confidence: 0.9

loss:
  lambda_source: 1.0
  lambda_target: 1.0

evaluation:
  eval_every: 1
  save_best: true
  metrics:
    - accuracy
    - macro_f1
    - per_class_accuracy
    - confusion_matrix

seeds:
  - 0
  - 1
  - 2
```

---

# 4. Task II：LMM Knowledge Transfer with CLIP

## 4.1 Task II 目标

Task II 需要研究如何利用大规模多模态模型 CLIP 的知识完成下游分类任务。

需要实现：

1. CLIP Zero-shot baseline
2. CLIP-Adapter
3. Tip-Adapter

需要在相同五个 dataset pairs 上实验。

对于 Task II，每个 source → target pair 的解释如下：

* source domain labeled data 用于 adapter / cache learning
* target domain test data 用于评估 transfer performance
* target train data 不用于 supervised training，除非作为 optional few-shot setting 明确配置
* 默认实验：使用 source domain labeled data 作为 downstream adaptation data，然后测试 target domain

---

## 4.2 CLIP Backbone

使用 OpenAI CLIP 或 OpenCLIP。

推荐默认：

```text
ViT-B/16
```

代码中需要支持：

```yaml
clip:
  backend: open_clip
  model_name: ViT-B-16
  pretrained: laion2b_s34b_b88k
```

或者：

```yaml
clip:
  backend: openai_clip
  model_name: ViT-B/16
```

需要实现：

```python
encode_image(images) -> normalized image features
encode_text(prompts) -> normalized text features
```

所有 CLIP features 需要 L2 normalize：

```python
features = features / features.norm(dim=-1, keepdim=True)
```

---

## 4.3 Prompt Template

每个数据集需要 class names 和 prompt templates。

示例：

```python
DIGIT_TEMPLATES = [
    "a photo of the digit {}.",
    "an image of the handwritten digit {}."
]

OFFICE_TEMPLATES = [
    "a photo of a {}.",
    "a clean product photo of a {}.",
    "an image of a {} object."
]

PACS_TEMPLATES = [
    "a photo of a {}.",
    "a sketch of a {}.",
    "an artistic image of a {}."
]
```

文本特征计算：

```python
for class_name in classnames:
    prompts = [template.format(class_name) for template in templates]
    text_features = clip.encode_text(prompts)
    class_feature = mean(text_features)
    class_feature = normalize(class_feature)
```

---

## 4.4 CLIP Zero-shot Baseline

预测：

```math
logits = scale * image_features @ text_features.T
```

默认：

```yaml
clip:
  logit_scale: 100.0
```

输出：

```json
{
  "method": "clip_zero_shot",
  "target_acc": ...,
  "macro_f1": ...,
  "per_class_acc": ...
}
```

---

## 4.5 CLIP-Adapter

CLIP-Adapter 思路：

* 冻结 CLIP image encoder 和 text encoder
* 在 image feature 后面加入一个小型 adapter
* adapter 学习下游数据分布
* 最终 feature 是原始 CLIP feature 和 adapted feature 的 residual fusion

架构：

```python
class ClipAdapter(nn.Module):
    def __init__(self, dim, reduction=4):
        self.adapter = nn.Sequential(
            nn.Linear(dim, dim // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(dim // reduction, dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, image_features):
        adapted = self.adapter(image_features)
        output = alpha * adapted + (1 - alpha) * image_features
        output = normalize(output)
        return output
```

训练目标：

```math
L = CE(scale * f_adapter(x) @ text_features.T, y)
```

默认配置：

```yaml
clip_adapter:
  reduction: 4
  alpha: 0.2
  train_epochs: 20
  lr: 0.001
  weight_decay: 0.0001
  batch_size: 64
```

要求：

* CLIP backbone frozen
* 只训练 adapter
* 训练数据：source labeled data
* 测试数据：target test data
* 保存 best adapter checkpoint
* 输出训练曲线和 target accuracy

---

## 4.6 Tip-Adapter

Tip-Adapter 思路：

* 不训练或少训练
* 用 labeled source data 构建 cache model
* cache keys 是 source image features
* cache values 是 one-hot labels
* target image 与 cache keys 计算相似度
* 将 cache logits 与 CLIP zero-shot logits 融合

Cache construction：

```python
cache_keys = []
cache_values = []

for image, label in source_loader:
    feat = clip.encode_image(image)
    feat = normalize(feat)
    cache_keys.append(feat)
    cache_values.append(one_hot(label))
```

推理：

```math
clip_logits = scale * image_features @ text_features.T
affinity = image_features @ cache_keys.T
cache_logits = exp(- beta * (1 - affinity)) @ cache_values
final_logits = clip_logits + alpha * cache_logits
```

默认配置：

```yaml
tip_adapter:
  alpha: 1.0
  beta: 5.5
  search_hparams: true
  alpha_grid: [0.1, 0.5, 1.0, 2.0, 5.0]
  beta_grid: [1.0, 3.0, 5.5, 8.0, 10.0]
```

要求：

* 默认实现 training-free Tip-Adapter
* 支持超参数搜索
* 如果有 source validation split，用 source val 搜索 alpha / beta
* 如果没有 source val，自动从 source train split 出 20% validation
* 不能使用 target labels 选择超参数
* 记录最佳 alpha / beta
* 输出 cache size、feature dimension、推理速度

---

## 4.7 Task II 运行命令

单个实验：

```bash
python -m src.task2_lmm.zero_shot_clip \
  --config configs/task2_lmm/mnist_usps.yaml \
  --seed 0

python -m src.task2_lmm.train_clip_adapter \
  --config configs/task2_lmm/mnist_usps.yaml \
  --seed 0

python -m src.task2_lmm.eval_tip_adapter \
  --config configs/task2_lmm/mnist_usps.yaml \
  --seed 0
```

批量运行：

```bash
bash scripts/run_task2_all.sh
```

运行全部实验：

```bash
bash scripts/run_all_experiments.sh
```

---

# 5. 数据下载与加载要求

## 5.1 数据下载脚本

需要实现：

```bash
python scripts/download_datasets.py --dataset mnist
python scripts/download_datasets.py --dataset usps
python scripts/download_datasets.py --dataset svhn
python scripts/download_datasets.py --dataset office31
python scripts/download_datasets.py --dataset officehome
python scripts/download_datasets.py --dataset pacs
```

也支持一次性下载：

```bash
python scripts/download_datasets.py --all
```

## 5.2 数据目录格式

```text
data/
├── mnist/
├── usps/
├── svhn/
├── office31/
│   ├── amazon/
│   ├── webcam/
│   └── dslr/
├── officehome/
│   ├── Art/
│   ├── Clipart/
│   ├── Product/
│   └── Real_World/
└── pacs/
    ├── art_painting/
    ├── cartoon/
    ├── photo/
    └── sketch/
```

## 5.3 Dataset Loader

统一返回：

```python
source_train_loader
source_val_loader
target_train_unlabeled_loader
target_test_loader
num_classes
classnames
```

对于 UDA：

* source train labels 可用
* target train labels 不参与训练
* target train labels 只允许用于 analysis，不允许参与 model selection
* target test labels 用于最终 evaluation

---

# 6. 指标设计

所有方法都需要输出以下指标：

## 6.1 Main Metrics

```text
target accuracy
target macro-F1
target per-class accuracy
confusion matrix
```

## 6.2 Task I 额外指标

```text
pseudo label count
pseudo label average confidence
pseudo label class distribution
pseudo label entropy
pseudo label accuracy for analysis only
selected pseudo labels per class
target prediction entropy
```

## 6.3 Task II 额外指标

```text
CLIP zero-shot accuracy
adapter training loss curve
adapter validation accuracy
Tip-Adapter best alpha
Tip-Adapter best beta
cache size
feature dimension
inference time per sample
```

## 6.4 结果聚合

实现：

```bash
python scripts/aggregate_results.py \
  --input outputs \
  --output outputs/summary_results.csv
```

输出：

```text
outputs/summary_results.csv
outputs/summary_results.md
outputs/report_assets/task1_table.csv
outputs/report_assets/task2_table.csv
```

表格格式：

| Task | Dataset Pair | Method | Acc Mean | Acc Std | Macro-F1 Mean | Macro-F1 Std |
| ---- | ------------ | ------ | -------: | ------: | ------------: | -----------: |

---

# 7. 可视化要求

必须实现以下可视化。

## 7.1 Accuracy Curves

对每个方法画：

```text
epoch vs source_val_acc
epoch vs target_test_acc
epoch vs loss
```

保存：

```text
curves.png
```

## 7.2 Pseudo Label Statistics

Task I 需要画：

```text
pseudo label count over epochs
average confidence over epochs
class distribution bar plot
confidence histogram
entropy curve
```

保存：

```text
pseudo_label_stats.png
```

## 7.3 Confusion Matrix

每个最终模型保存：

```text
confusion_matrix.png
```

要求：

* 横轴 predicted label
* 纵轴 true label
* 同时保存 normalized confusion matrix

## 7.4 t-SNE / UMAP Feature Visualization

Task I：

```text
source features vs target features
color by class
marker by domain
```

Task II：

```text
CLIP image features
Adapter features
Tip-Adapter cache features
```

保存：

```text
tsne_source_target.png
tsne_clip_features.png
```

## 7.5 Qualitative Samples

保存每个方法的：

```text
correct high-confidence target samples
wrong high-confidence target samples
low-confidence target samples
```

每张图需要显示：

```text
true label
predicted label
confidence
method
```

保存：

```text
qualitative_samples.png
```

---

# 8. 报告分析要求

最终 report 需要包含以下内容。

## 8.1 Cover Page

包括：

```text
Project II – Output Space UDA and LMM Transfer

Name:
Matriculation Number:
Course:
Submission Date:
```

如果是小组：

```text
Group Members:
Name 1, Matric No.
Name 2, Matric No.
...
```

---

## 8.2 Abstract

简要说明：

```text
This project studies output-space unsupervised domain adaptation through self-training and investigates knowledge transfer from large multimodal models through CLIP-based adaptation methods. We benchmark vanilla self-training, class-balanced self-training, confidence-regularized self-training, CLIP zero-shot, CLIP-Adapter, and Tip-Adapter across five domain adaptation benchmarks.
```

---

## 8.3 Introduction

需要说明：

* Domain adaptation 的动机
* Source domain 和 target domain 分布不一致的问题
* Self-training 为什么适合 UDA
* LMM / CLIP 为什么适合 transfer learning
* 本项目的两个任务

---

## 8.4 Methodology

分为两个部分。

### Task I Methodology

介绍：

```text
Source-only baseline
Vanilla self-training
Class-balanced self-training
Confidence-regularized self-training
```

需要给出 loss function、pseudo label selection、训练流程。

### Task II Methodology

介绍：

```text
CLIP zero-shot
CLIP-Adapter
Tip-Adapter
Prompt templates
Cache construction
Feature normalization
```

---

## 8.5 Experimental Setup

需要包含：

```text
Datasets
Source-target pairs
Model architectures
Hyperparameters
Training details
Evaluation metrics
Random seeds
Hardware environment
```

---

## 8.6 Quantitative Results

至少包含两个主表：

### Task I Result Table

| Dataset Pair | Source-only | Vanilla ST | Class-Balanced ST | Confidence-Reg ST |
| ------------ | ----------: | ---------: | ----------------: | ----------------: |

### Task II Result Table

| Dataset Pair | CLIP Zero-shot | CLIP-Adapter | Tip-Adapter |
| ------------ | -------------: | -----------: | ----------: |

需要报告：

```text
mean accuracy ± standard deviation
```

---

## 8.7 Qualitative Results

需要展示：

* pseudo label 成功样例
* pseudo label 错误样例
* high-confidence but wrong samples
* CLIP zero-shot failure cases
* Adapter 改善的案例
* Tip-Adapter cache 帮助分类的案例

---

## 8.8 Discussion

必须讨论：

### Task I Discussion

需要分析：

1. Vanilla self-training 的优点：

   * 简单
   * 容易实现
   * 对 high-confidence target samples 有效

2. Vanilla self-training 的缺点：

   * 容易 confirmation bias
   * 容易类别不均衡
   * source model 错误会被放大

3. Class-balanced self-training 的优点：

   * 缓解 pseudo label 类别偏置
   * 对 tail classes 可能更好

4. Class-balanced self-training 的缺点：

   * 可能选入低置信度样本
   * 如果某些类别本身预测很差，class balance 会引入噪声

5. Confidence-regularized self-training 的优点：

   * 提升 target prediction 稳定性
   * 有助于减少过度自信错误

6. Confidence-regularized self-training 的缺点：

   * 对正则系数敏感
   * 可能在困难 target samples 上过度约束

### Task II Discussion

需要分析：

1. CLIP zero-shot 的优点：

   * 不需要训练
   * 泛化能力强
   * 对自然图像任务表现较好

2. CLIP zero-shot 的缺点：

   * 对 digit datasets 可能不稳定
   * prompt template 敏感
   * domain-specific visual style 下可能失效

3. CLIP-Adapter 的优点：

   * 只训练少量参数
   * 可以适配下游数据分布
   * 比 full fine-tuning 更高效

4. CLIP-Adapter 的缺点：

   * 需要训练
   * 可能 overfit source domain
   * 对 target domain shift 不一定稳健

5. Tip-Adapter 的优点：

   * training-free
   * 利用 cache 快速适配
   * 实现简单，推理可解释

6. Tip-Adapter 的缺点：

   * cache size 影响推理效率
   * 对 source cache quality 敏感
   * alpha / beta 超参数重要

---

## 8.9 Conclusion

总结：

```text
The project compares output-space UDA methods and CLIP-based transfer learning methods across multiple domain adaptation settings. The experiments show how pseudo-label selection strategies affect self-training performance and how LMM knowledge can be adapted through lightweight adapters or cache-based mechanisms.
```

---

## 8.10 AI Declaration

必须包含：

```text
Generative AI Declaration:

During the preparation of this project, generative AI tools were used to assist with project planning, code structure design, debugging suggestions, and report drafting. All experimental implementation, result verification, analysis, and final submission were reviewed and validated by the authors.
```

---

# 9. 代码实现细节

## 9.1 通用训练接口

所有训练脚本必须支持：

```bash
--config
--method
--seed
--output_dir
--device
```

示例：

```bash
python -m src.task1_uda.self_training \
  --config configs/task1_uda/svhn_mnist.yaml \
  --method class_balanced \
  --seed 1 \
  --device cuda:0
```

---

## 9.2 日志格式

每个 epoch 写入一行 JSONL：

```json
{
  "epoch": 1,
  "train_loss": 0.532,
  "source_val_acc": 0.91,
  "target_test_acc": 0.74,
  "pseudo_count": 4210,
  "pseudo_avg_conf": 0.93,
  "lr": 0.0009
}
```

最终保存：

```json
{
  "best_epoch": 18,
  "best_target_acc": 0.812,
  "macro_f1": 0.798,
  "per_class_accuracy": {
    "0": 0.91,
    "1": 0.87
  }
}
```

---

## 9.3 Checkpoint

保存：

```text
last_model.pt
best_model.pt
```

checkpoint 内容：

```python
{
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "epoch": epoch,
    "best_metric": best_acc,
    "config": config
}
```

---

## 9.4 Reproducibility

必须实现：

```python
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
```

---

# 10. 实验矩阵

## 10.1 Task I 实验矩阵

```text
5 dataset pairs × 4 methods × 3 seeds
= 60 runs
```

Methods：

```text
source_only
vanilla_self_training
class_balanced_self_training
confidence_regularized_self_training
```

## 10.2 Task II 实验矩阵

```text
5 dataset pairs × 3 methods × 3 seeds
= 45 runs
```

Methods：

```text
clip_zero_shot
clip_adapter
tip_adapter
```

总计：

```text
105 runs
```

---

# 11. Shell 脚本要求

## 11.1 run_task1_all.sh

```bash
#!/bin/bash

DATASETS=(
  "mnist_usps"
  "svhn_mnist"
  "office31_amazon_webcam"
  "officehome_art_real"
  "pacs_photo_sketch"
)

METHODS=(
  "source_only"
  "vanilla"
  "class_balanced"
  "confidence_regularized"
)

SEEDS=(0 1 2)

for dataset in "${DATASETS[@]}"; do
  for method in "${METHODS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      python -m src.task1_uda.self_training \
        --config configs/task1_uda/${dataset}.yaml \
        --method ${method} \
        --seed ${seed}
    done
  done
done
```

## 11.2 run_task2_all.sh

```bash
#!/bin/bash

DATASETS=(
  "mnist_usps"
  "svhn_mnist"
  "office31_amazon_webcam"
  "officehome_art_real"
  "pacs_photo_sketch"
)

METHODS=(
  "clip_zero_shot"
  "clip_adapter"
  "tip_adapter"
)

SEEDS=(0 1 2)

for dataset in "${DATASETS[@]}"; do
  for method in "${METHODS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      if [ "$method" = "clip_zero_shot" ]; then
        python -m src.task2_lmm.zero_shot_clip \
          --config configs/task2_lmm/${dataset}.yaml \
          --seed ${seed}
      elif [ "$method" = "clip_adapter" ]; then
        python -m src.task2_lmm.train_clip_adapter \
          --config configs/task2_lmm/${dataset}.yaml \
          --seed ${seed}
      elif [ "$method" = "tip_adapter" ]; then
        python -m src.task2_lmm.eval_tip_adapter \
          --config configs/task2_lmm/${dataset}.yaml \
          --seed ${seed}
      fi
    done
  done
done
```

---

# 12. README 需要包含的内容

`README.md` 需要写清楚：

```markdown
# Project II – Output Space UDA and LMM Transfer

## Installation

conda env create -f environment.yml
conda activate uda_lmm

or

pip install -r requirements.txt

## Download Datasets

python scripts/download_datasets.py --all

## Run Task I

bash scripts/run_task1_all.sh

## Run Task II

bash scripts/run_task2_all.sh

## Aggregate Results

python scripts/aggregate_results.py --input outputs --output outputs/summary_results.csv

## Generate Report Assets

python scripts/generate_report_assets.py

## Output Structure

Explain outputs folder.

## Reproducibility

All experiments are run with seeds 0, 1, and 2.
```

---

# 13. requirements.txt

建议包含：

```text
torch
torchvision
torchaudio
numpy
pandas
scikit-learn
matplotlib
seaborn
tqdm
pyyaml
Pillow
open_clip_torch
clip @ git+https://github.com/openai/CLIP.git
umap-learn
tensorboard
```

如果 `clip @ git+...` 安装失败，需要代码支持 fallback 到 `open_clip_torch`。

---

# 14. 关键实现注意事项

## 14.1 不允许 target labels 参与训练

对于 UDA：

```text
target train labels must not be used for training or model selection
```

target labels 只能用于：

```text
final evaluation
offline pseudo-label quality analysis
visualization
```

## 14.2 所有方法必须公平比较

同一 dataset pair 下：

```text
same train/val split
same random seeds
same backbone
same image preprocessing
same evaluation metrics
```

## 14.3 CLIP 类别名称必须统一

需要在：

```text
src/datasets/classnames.py
```

中维护：

```python
CLASSNAMES = {
    "mnist": ["0", "1", ..., "9"],
    "office31": [...],
    "officehome": [...],
    "pacs": [...]
}
```

## 14.4 报告中的所有表格来自自动生成结果

不允许手动复制粘贴不一致结果。

必须通过：

```bash
python scripts/aggregate_results.py
```

生成统一表格。

---

# 15. 最终验收标准

项目完成后，必须能够做到：

```bash
# 1. 安装环境
conda env create -f environment.yml

# 2. 下载数据
python scripts/download_datasets.py --all

# 3. 运行全部实验
bash scripts/run_all_experiments.sh

# 4. 聚合结果
python scripts/aggregate_results.py --input outputs --output outputs/summary_results.csv

# 5. 生成报告素材
python scripts/generate_report_assets.py
```

最终必须产生：

```text
outputs/summary_results.csv
outputs/summary_results.md
outputs/report_assets/task1_table.csv
outputs/report_assets/task2_table.csv
outputs/report_assets/*.png
```

并且报告中可以直接引用这些结果。

---

# 16. 推荐 Codex 实现顺序

请 Codex 按以下顺序实现：

1. 搭建项目目录结构
2. 实现 config loader、logger、seed、metrics、checkpoint
3. 实现 dataset loaders
4. 实现 digit CNN 和 ResNet classifier
5. 实现 Task I source-only baseline
6. 实现 pseudo label generation
7. 实现 vanilla self-training
8. 实现 class-balanced self-training
9. 实现 confidence-regularized self-training
10. 实现 CLIP backbone wrapper
11. 实现 CLIP zero-shot
12. 实现 CLIP-Adapter
13. 实现 Tip-Adapter
14. 实现 evaluation scripts
15. 实现 visualization scripts
16. 实现 result aggregation
17. 实现 shell scripts
18. 实现 README
19. 实现 report template 和 AI declaration
20. 全量运行 smoke test

---

# 17. Smoke Test 要求

在全量实验前，必须支持快速测试：

```bash
python -m src.task1_uda.self_training \
  --config configs/task1_uda/mnist_usps.yaml \
  --method vanilla \
  --seed 0 \
  --debug

python -m src.task2_lmm.zero_shot_clip \
  --config configs/task2_lmm/mnist_usps.yaml \
  --seed 0 \
  --debug
```

debug 模式要求：

```yaml
debug:
  enabled: true
  max_train_samples: 512
  max_test_samples: 512
  epochs: 2
```

debug 只用于检查代码正确性，正式结果不能使用 debug。

---

# 18. 最终报告建议标题

```text
Output-Space Unsupervised Domain Adaptation and Multimodal Knowledge Transfer with CLIP
```

副标题：

```text
A Comparative Study of Self-Training, CLIP-Adapter, and Tip-Adapter across Cross-Domain Classification Benchmarks
```

---

# 19. 项目核心结论写作方向

最终分析可以围绕以下问题展开：

1. Self-training 是否稳定提升 source-only baseline？
2. Class-balanced pseudo label selection 是否缓解类别偏置？
3. Confidence regularization 是否减少 high-confidence wrong predictions？
4. CLIP zero-shot 在哪些数据集上已经足够强？
5. CLIP-Adapter 是否会 overfit source domain？
6. Tip-Adapter 是否在 small-data adaptation 场景更有效？
7. Digit datasets 和 natural image datasets 上的规律是否不同？
8. 当 source-target domain gap 很大时，哪类方法更稳健？

---

# 20. 需要特别避免的问题

实现中必须避免：

```text
1. 使用 target train labels 训练 UDA model
2. 使用 target test accuracy 选择 checkpoint
3. 不同方法使用不同 backbone 导致比较不公平
4. 只跑单个 seed
5. 只报告 accuracy，不报告 per-class behavior
6. 没有保存 pseudo label statistics
7. 没有 qualitative analysis
8. 没有 AI declaration
9. 没有记录完整 config
10. 结果表格和实际 logs 不一致
```

---

# 21. 最终一句话目标

This project should deliver a complete, reproducible, and well-analyzed benchmark comparing output-space self-training methods for UDA and CLIP-based LMM transfer methods across five source-target domain adaptation benchmarks.

```

---
```
