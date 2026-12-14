# SYNDRA-TCM

[English](README.md) | **简体中文**

SYNDRA-TCM 是 **SYNDRA：基于诊察观察图表示与自适应融合的中医证候分类** 的代码实现。

## 模型概述

SYNDRA 利用大语言模型进行训练数据增强和诊察观察切分，通过共享 BERT 编码主诉与诊察观察。模型以诊察观察为节点构建全连接有向图，独立计算不同传播方向的边权，并通过接收节点增益调节信息传播。病例级 Gate 对主诉表示和图表示进行自适应缩放与拼接，实现证候分类。

模型采用两阶段训练策略。第一阶段联合训练共享编码器、图学习模块和分类器，第二阶段冻结特征提取模块，仅更新 Gate 和分类器末层。

![SYNDRA 模型架构图](assets/model-architecture.png)

## 环境与安装

实验使用以下运行环境。

| 组件 | 版本 |
|---|---|
| Python | 3.8.20 |
| PyTorch | 1.13.0+cu117 |
| DGL | 1.0.2+cu117 |
| CUDA Toolkit | 11.7.0 |
| Transformers | 4.46.3 |
| NumPy | 1.24.3 |
| PyYAML | 6.0.3 |

准备好对应版本的 PyTorch 和 DGL 后，在项目根目录执行以下命令。

```bash
python -m pip install -e .
```

模型及训练参数见 [config/default.yaml](config/default.yaml)。BERT 默认从本地加载，请提前准备预训练模型及配套分词器。

## 数据准备

### 数据集与输入格式

本研究使用 TCM-SD（Ren et al., 2022）数据集派生的数据进行中医证候分类。原始数据集采用 CC BY-NC-SA 4.0 许可协议。请通过原始数据集仓库获取数据，并按照以下格式整理为 JSONL 文件。

[数据集仓库](https://github.com/Borororo/ZY-BERT) · [原始论文](https://aclanthology.org/2022.ccl-1.80/) · [数据集许可协议](https://creativecommons.org/licenses/by-nc-sa/4.0/)

| 字段 | 说明 |
|---|---|
| `sample_id` | 唯一病例标识，训练集与验证集之间不得重复 |
| `label` | 证候类别在类别列表中的整数索引 |
| `chief_complaint` | 主诉文本 |
| `detection` | 原始诊察记录 |
| `observations` | 切分后的诊察观察列表 |

原始数据可省略 `observations` 字段。类别名称以有序 JSON 列表保存至 `data/labels.json`。

数据增强和观察切分需要调用大语言模型。请将 [配置模板](config/private_config.example.yaml) 复制为 `config/private_config.yaml`，分别在 `llm.augmentation` 和 `llm.segmentation` 下填写服务地址和 API 密钥。将下方的 `MODEL_NAME` 替换为相应的模型名称。

### 数据增强

[增强脚本](scripts/augment_cases.py) 使用大语言模型按证候类别生成补充病例，并与原始训练集合并。验证集和测试集不参与增强。

```bash
python scripts/augment_cases.py \
    --train data/raw_train.jsonl \
    --labels data/labels.json \
    --output data/augmented_train.jsonl \
    --model MODEL_NAME \
    --per-class 5 \
    --timeout 120
```

上述命令使用基础提示词模板演示数据增强流程。如需按论文中的方法生成病例，请自行准备知识线索、训练集中的参考病例和完整提示词。可通过 `--context` 提供各类别的参考材料，通过 `--prompt-file` 自定义提示词。

### 诊察观察切分

[切分脚本](scripts/segment_observations.py) 使用大语言模型将诊察记录切分为观察表达。请自行准备切分提示词文件。请在提示词中要求模型用 `<SEG>` 分隔各条诊察观察。向外部模型服务发送诊察记录前，请先对数据脱敏，并确认已获准向该服务提供相关数据。

```bash
python scripts/segment_observations.py \
    --input data/augmented_train.jsonl \
    --output data/train.jsonl \
    --model MODEL_NAME \
    --prompt-file prompts/segmentation.txt
```

对原始验证集和测试集执行相同的切分步骤，分别生成 `data/dev.jsonl` 和 `data/test.jsonl`。脚本执行基础格式检查，切分结果的语义一致性需另行核验。

本项目不包含临床病例、生成病例、实验使用的完整提示词及从病历中提取的相关资源。

## 训练

### 第一阶段

联合训练共享编码器、诊察观察图模块和分类器。

```bash
PYTHONPATH=src python -m syndra_tcm.cli \
    --config config/default.yaml \
    train-stage1
```

### 第二阶段

加载第一阶段最佳模型，训练病例级 Gate 和分类器末层。

```bash
PYTHONPATH=src python -m syndra_tcm.cli \
    train-stage2 \
    --stage1 outputs/run/stage1/best.pt \
    --device cuda
```

两个阶段均根据验证集 Macro-F1 选择最佳模型。

## 评估

使用第二阶段最佳模型在测试集上进行评估。

```bash
PYTHONPATH=src python -m syndra_tcm.cli evaluate \
    --checkpoint outputs/run/stage2/best.pt \
    --input data/test.jsonl \
    --output outputs/test_predictions.jsonl \
    --device cuda
```

评估指标包括 Accuracy 和 Macro-F1。
