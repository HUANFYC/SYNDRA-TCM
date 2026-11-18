# SYNDRA-TCM

[English](README.md) | **简体中文**

SYNDRA-TCM 是 **SYNDRA：基于诊察观察图表示与自适应融合的中医证候分类** 的代码实现。

## 模型概述

SYNDRA 结合诊察观察图学习与病例级自适应融合，利用主诉语义及诊察观察之间的关系进行证候预测。主诉和诊察观察使用共享参数的中文 BERT 编码。

图学习模块建模同一病例内观察片段之间的联系，并聚合形成诊察观察图表示。自适应融合模块通过病例级 Gate 调节主诉表示与图表示的相对贡献，将缩放后的两路表示拼接，交由分类器预测证候。

训练分为两个阶段：先训练基础模型，再冻结基础模型的表示提取部分，训练 Gate 与分类器末层。

![SYNDRA 模型结构图](assets/model-architecture.png)

*论文模型图：共享编码、观察图学习、病例级门控融合与证候分类。*

## 实验使用环境

本研究实验使用以下环境。

| 组件 | 版本 |
|---|---|
| Python | 3.8.20 |
| PyTorch | 1.13.0+cu117 |
| DGL | 1.0.2+cu117 |
| CUDA Toolkit | 11.7.0 |
| Transformers | 4.46.3 |
| NumPy | 1.24.3 |
| PyYAML | 6.0.3 |

PyTorch 和 DGL 均使用 CUDA 11.7 构建。DGL 通过 Conda 的 `dglteam/label/cu117` 渠道安装，PyTorch 和 Transformers 通过 pip 安装。

## 安装

在计算节点的仓库根目录安装：

```bash
python -m pip install -e .
```

依赖列表见 [pyproject.toml](pyproject.toml)。

## 数据准备

可用数据集包括 Ren 等人（2022）提出的 TCM-SD，这是一个面向中医证候辨识的公开数据集。请通过原作者发布说明获取数据，保留来源引用，并整理为下述输入格式。参见[数据集仓库](https://github.com/Borororo/ZY-BERT)和[原始论文](https://aclanthology.org/2022.ccl-1.80/)。

训练集、验证集和测试集均使用带标签的 JSONL 格式，类别名称使用有序 JSON 列表。训练集、验证集和类别列表的文件位置在 [config/default.yaml](config/default.yaml) 中设置；完成切分的测试集通过 `evaluate --input` 指定。

每条 JSONL 记录包含以下字段：

| 字段 | 内容 |
|---|---|
| `sample_id` | 在当前数据划分内唯一的标识 |
| `label` | 参考证候类别在类别列表中的整数索引；训练、验证和测试记录均需提供 |
| `chief_complaint` | 主诉文本 |
| `detection` | 原始诊察观察文本 |
| `observations` | 已准备好的观察片段列表 |

**训练集、验证集、测试集都需要先使用 LLM 切分其中的非空 `detection`，将诊察观察片段写入各病例的 `observations` 列表，再进行模型训练或评估。** 配置文件中设置的是数据文件位置，不需要逐条填写观察片段。

图编码使用 `observations`，`detection` 保留用于输入签名检查。空白观察会被过滤，重复出现的非空观察仍作为独立节点保留。缺少观察字段、非空原文对应的观察列表为空，或整个输入文件没有任何有效观察时，程序会报错并提示先用 LLM 切分。原文确实为空的个别病例，可以在其余病例已完成切分的输入文件中保留空列表。

### LLM 切分

[切分脚本](scripts/segment_observations.py) 读取原始 JSONL，输出带有 `observations` 的病例记录。**本项目不提供提示词文本或提示词示例。** 请自行准备外部提示词文件，脚本只读取该文件，不内置默认提示词。

将[私密配置模板](config/private_config.example.yaml)复制为本地 `config/private_config.yaml`，在 `llm.segmentation.base_url` 和 `llm.segmentation.api_key` 中填写兼容 chat completions 的服务连接信息，通过 `--model` 指定模型名称。连接信息只保留在本地。请求只发送外部提示词和 `detection`，不发送病例标签或主诉。

```bash
python scripts/segment_observations.py --input data/raw_train.jsonl --output data/train.jsonl --model MODEL_NAME --prompt-file prompts/segmentation.txt
python scripts/segment_observations.py --input data/raw_dev.jsonl --output data/dev.jsonl --model MODEL_NAME --prompt-file prompts/segmentation.txt
python scripts/segment_observations.py --input data/raw_test.jsonl --output data/test.jsonl --model MODEL_NAME --prompt-file prompts/segmentation.txt
```

请替换 `MODEL_NAME` 和文件路径。输出在观察边界使用 `<SEG>`。LLM 识别观察边界，并可依据原文补全共享描述，使观察表达保留相应的对象和限定信息。脚本解析分隔符并检查观察列表的非空格式，保留病例标识、标签和顺序。

对字面不一致的结果，在数据准备流程中使用同一 LLM 复核临床含义，检查观察内容、部位及否定、程度、时间等限定是否改变，以及是否存在信息新增或遗漏。含义不一致时重新切分并再次复核，仍不一致时由人工处理，再将通过核验的观察列表用于模型。脚本中的格式检查完成后，仍需在数据准备流程中完成上述语义复核。三个数据划分使用相同的切分模型与外部提示词，测试集也必须先完成 LLM 切分再评估。

超时与重试设置在 [config/segmentation.yaml](config/segmentation.yaml)。成功结果缓存在输出文件旁的 `*.segmentation-cache.jsonl` 中，原文、模型和外部提示词相同时可复用。脚本不覆盖已有输出或输入文件。本地 `prompts/` 目录和切分缓存已加入 Git 忽略规则。

训练与评估读取准备好的文件，不会自动调用 LLM。

仓库不包含真实病例、生成病例、模型权重、缓存、预测文件或运行日志。

## 配置

模型、训练和运行设置统一放在 [config/default.yaml](config/default.yaml)。公开配置和覆盖文件会拒绝未知字段；固定实现选项只接受已确定的取值。

BERT 默认从本地加载，请准备模型与分词器目录，或使用已有本地缓存。在公开配置中设置模型位置、数据和输出路径。相对路径以执行命令时的工作目录为基准。

[私密配置模板](config/private_config.example.yaml) 的连接字段留空，实际凭据存入被忽略的本地文件 `config/private_config.yaml`。离线训练与评估不会读取该文件。

检查配置：

```bash
PYTHONPATH=src python -m syndra_tcm.cli --config config/default.yaml validate-config
```

配置检查与第一阶段训练可在子命令前通过 `--override config/run.yaml` 提供部分覆盖。第二阶段与评估使用 checkpoint 保存的配置，不接受 `--config` 或 `--override`。

## 训练与评估

训练基础模型：

```bash
PYTHONPATH=src python -m syndra_tcm.cli --config config/default.yaml train-stage1
```

从选定的第一阶段 checkpoint 训练 Gate 与分类器末层：

```bash
PYTHONPATH=src python -m syndra_tcm.cli train-stage2 --stage1 outputs/run/stage1/best.pt --device cuda
```

使用已经完成 LLM 切分的带标签测试集评估：

```bash
PYTHONPATH=src python -m syndra_tcm.cli evaluate --checkpoint outputs/run/stage2/best.pt --input data/test.jsonl --output outputs/test_predictions.jsonl --device cuda
```

第二阶段会检查训练集与验证集是否匹配第一阶段保存的输入签名。训练阶段输出目录和评估文件不会覆盖已有结果。移动 checkpoint 时，请将 `best.pt` 与相邻的 `tokenizer/` 目录一并保留。

训练使用交叉熵，以完整验证集 Macro-F1 选择 checkpoint；同分时保留首次结果。Macro-F1 统计包含类别映射中的全部类别。
