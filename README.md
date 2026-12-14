# SYNDRA-TCM

**English** | [简体中文](README.zh-CN.md)

SYNDRA-TCM implements **SYNDRA: Syndrome Classification with Diagnostic Observation Graph Representations and Adaptive Fusion for Traditional Chinese Medicine**.

## Model overview

SYNDRA uses a large language model (LLM) to augment training data and split diagnostic records into observations. A shared BERT encoder represents the chief complaint and each observation. The observations form a fully connected directed graph. The model learns edge weights independently for each direction and scales incoming messages with a receiver gain. A case-level Gate rescales the chief-complaint and graph representations before concatenation and classification.

Stage 1 jointly trains the shared encoder, graph module, and classifier. Stage 2 freezes the feature extractors and updates only the Gate and the final classifier layer.

![SYNDRA model architecture](assets/model-architecture.png)

## Environment and installation

The experiments used the following environment.

| Component | Version |
|---|---|
| Python | 3.8.20 |
| PyTorch | 1.13.0+cu117 |
| DGL | 1.0.2+cu117 |
| CUDA Toolkit | 11.7.0 |
| Transformers | 4.46.3 |
| NumPy | 1.24.3 |
| PyYAML | 6.0.3 |

Install the matching PyTorch and DGL builds, then run the following command from the repository root.

```bash
python -m pip install -e .
```

See [config/default.yaml](config/default.yaml) for model and training settings. BERT loads from local files by default. Prepare the pretrained model and its tokenizer before training.

## Data preparation

### Dataset and input format

This study uses data derived from the TCM-SD dataset (Ren et al., 2022) for traditional Chinese medicine syndrome classification. The original dataset is licensed under CC BY-NC-SA 4.0. Obtain the data from the original dataset repository and prepare JSONL files with the fields below.

[Dataset Repository](https://github.com/Borororo/ZY-BERT) · [Original Paper](https://aclanthology.org/2022.ccl-1.80/) · [Dataset License](https://creativecommons.org/licenses/by-nc-sa/4.0/)

| Field | Description |
|---|---|
| `sample_id` | Unique case identifier that must not overlap between training and validation sets |
| `label` | Integer index of the syndrome in the class list |
| `chief_complaint` | Chief complaint text |
| `detection` | Original diagnostic record |
| `observations` | List of segmented diagnostic observations |

Raw records may omit `observations`. Save the class names as an ordered JSON list in `data/labels.json`.

Both augmentation and segmentation use an LLM. Copy the [configuration template](config/private_config.example.yaml) to `config/private_config.yaml` and fill in the service URL and API key under both `llm.augmentation` and `llm.segmentation`. Replace `MODEL_NAME` below with the model name for each task.

### Data augmentation

The [augmentation script](scripts/augment_cases.py) generates additional cases for each syndrome and merges them with the original training set. It excludes validation and test cases.

```bash
python scripts/augment_cases.py \
    --train data/raw_train.jsonl \
    --labels data/labels.json \
    --output data/augmented_train.jsonl \
    --model MODEL_NAME \
    --per-class 5 \
    --timeout 120
```

The command above demonstrates data augmentation with a basic prompt template. To follow the method described in the paper, prepare your own knowledge cues, reference cases from the training set, and full prompts. Use `--context` for class-specific reference material and `--prompt-file` for a custom prompt.

### Diagnostic observation segmentation

The [segmentation script](scripts/segment_observations.py) uses an LLM to split diagnostic records into individual observations. Supply your own segmentation prompt file. Specify `<SEG>` as the separator between observations in the prompt. Before sending records to an external model service, de-identify the data and confirm that you have permission to share it with that service.

```bash
python scripts/segment_observations.py \
    --input data/augmented_train.jsonl \
    --output data/train.jsonl \
    --model MODEL_NAME \
    --prompt-file prompts/segmentation.txt
```

Repeat the segmentation step on the original validation and test sets to produce `data/dev.jsonl` and `data/test.jsonl`. The script checks basic formatting. Verify separately that the observations preserve the meaning of the source records.

The repository excludes clinical cases, generated cases, full experimental prompts, and resources extracted from medical records.

## Training

### Stage 1

Train the shared encoder, diagnostic observation graph module, and classifier jointly.

```bash
PYTHONPATH=src python -m syndra_tcm.cli \
    --config config/default.yaml \
    train-stage1
```

### Stage 2

Load the best Stage 1 checkpoint and train the case-level Gate and the final classifier layer.

```bash
PYTHONPATH=src python -m syndra_tcm.cli \
    train-stage2 \
    --stage1 outputs/run/stage1/best.pt \
    --device cuda
```

Both stages select the checkpoint with the highest validation Macro-F1.

## Evaluation

Evaluate the best Stage 2 checkpoint on the test set.

```bash
PYTHONPATH=src python -m syndra_tcm.cli evaluate \
    --checkpoint outputs/run/stage2/best.pt \
    --input data/test.jsonl \
    --output outputs/test_predictions.jsonl \
    --device cuda
```

Evaluation reports accuracy and Macro-F1.
