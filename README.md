# SYNDRA-TCM

**English** | [简体中文](README.zh-CN.md)

SYNDRA-TCM implements **SYNDRA: Syndrome Classification with Diagnostic Observation Graph Representations and Adaptive Fusion for Traditional Chinese Medicine**.

## Model overview

SYNDRA combines diagnostic observation graph learning with case-level adaptive fusion, using chief-complaint semantics and relationships among diagnostic observations for syndrome prediction. A shared Chinese BERT encoder represents both the chief complaint and diagnostic observations.

The graph learning module models relationships among observations within each case and aggregates them into a diagnostic observation graph representation. The adaptive fusion module uses a case-level Gate to adjust the relative contributions of the chief-complaint and graph representations. The scaled representations are concatenated and passed to a syndrome classifier.

Training has two stages: first train the base model, then freeze its representations and train the Gate together with the final classifier layer.

![SYNDRA model architecture](assets/model-architecture.png)

*Architecture from the paper: shared encoding, observation graph learning, case-level gated fusion, and syndrome classification.*

## Experimental environment

The experiments in this study used the following environment.

| Component | Version |
|---|---|
| Python | 3.8.20 |
| PyTorch | 1.13.0+cu117 |
| DGL | 1.0.2+cu117 |
| CUDA Toolkit | 11.7.0 |
| Transformers | 4.46.3 |
| NumPy | 1.24.3 |
| PyYAML | 6.0.3 |

Both PyTorch and DGL use CUDA 11.7 builds. DGL was installed through the Conda channel `dglteam/label/cu117`, and PyTorch and Transformers were installed through pip.

## Installation

On a compute node, install the package from the repository root:

```bash
python -m pip install -e .
```

Dependencies are listed in [pyproject.toml](pyproject.toml).

## Data preparation

One available dataset is TCM-SD, introduced by Ren et al. (2022) for TCM syndrome differentiation. Obtain the data through the original authors' release instructions, retain the source citation, and prepare the input format described below. See the [dataset repository](https://github.com/Borororo/ZY-BERT) and [original paper](https://aclanthology.org/2022.ccl-1.80/).

Prepare the training, development, and test splits as labeled JSONL files, and the class names as an ordered JSON list. Set the training/development file locations and class-list location in [config/default.yaml](config/default.yaml). Supply the prepared test file to `evaluate` through `--input`.

Each JSONL record uses these fields:

| Field | Content |
|---|---|
| `sample_id` | A unique identifier within the split |
| `label` | The reference class index, required in training, development, and test records |
| `chief_complaint` | Chief-complaint text |
| `detection` | Original diagnostic observation text |
| `observations` | A list of prepared observation expressions |

**Use an LLM to segment the nonempty `detection` texts in all three splits: training, development, and test. Save the expressions in each record's `observations` list before model training or evaluation.** The configuration stores data-file locations, not the observation lists themselves.

Graph encoding uses `observations`; `detection` is retained for input signatures. Blank observations are discarded, and repeated nonblank occurrences remain separate nodes. Missing observations, an empty list for nonempty diagnostic text, or an input file with no valid observations will stop with a message asking for LLM segmentation. An individual case whose diagnostic text is genuinely empty may retain an empty list among otherwise prepared cases.

### LLM segmentation

The [segmentation script](scripts/segment_observations.py) reads raw JSONL records and writes prepared records with `observations`. **No prompt text or prompt examples are provided.** Supply your own external prompt file; the script reads it without embedding a default prompt.

Copy the [private configuration template](config/private_config.example.yaml) to `config/private_config.yaml` and fill `llm.segmentation.base_url` and `llm.segmentation.api_key` for your chat-completions-compatible service. Specify its model name with `--model`. Connection settings remain local. The request sends the external prompt and `detection`, without the case label or chief complaint.

```bash
python scripts/segment_observations.py --input data/raw_train.jsonl --output data/train.jsonl --model MODEL_NAME --prompt-file prompts/segmentation.txt
python scripts/segment_observations.py --input data/raw_dev.jsonl --output data/dev.jsonl --model MODEL_NAME --prompt-file prompts/segmentation.txt
python scripts/segment_observations.py --input data/raw_test.jsonl --output data/test.jsonl --model MODEL_NAME --prompt-file prompts/segmentation.txt
```

Replace `MODEL_NAME` and the file paths with your own values. Use `<SEG>` at observation boundaries in the output. The LLM identifies boundaries and may supply shared descriptions grounded in the original text so that observations retain their associated objects and qualifiers. The script parses the separators, checks that the observation list contains nonblank expressions, and preserves record identifiers, labels, and row order.

For results that differ in wording, use the same LLM during data preparation to assess whether the clinical meaning remains consistent, including the observations, body sites, qualifiers such as negation, degree, and time, and any added or omitted information. Segment and assess inconsistent results again, with manual review if inconsistencies persist, and supply the checked observations to the model. After the script's format checks, complete this semantic review in the data preparation workflow. Use the same segmentation model and external prompt for all three splits. Test data also require LLM segmentation before evaluation.

Timeout and retry settings are in [config/segmentation.yaml](config/segmentation.yaml). Successful results are cached next to the output in a `*.segmentation-cache.jsonl` file and can be reused with the same original text, model and external prompt. The script does not overwrite existing output or input files. Local `prompts/` and segmentation caches are ignored by Git.

Training and evaluation read prepared files and do not call the LLM automatically.

Clinical records, generated cases, model weights, caches, predictions, and logs are excluded from the repository.

## Configuration

Model, training, and runtime settings are defined in [config/default.yaml](config/default.yaml). Public configuration files and overrides reject unknown fields and alternative values for fixed implementation choices.

Use a local BERT model/tokenizer directory or an existing local cache, since loading uses local files by default. Set the model location and data/output paths in the public configuration. Relative paths are resolved from the command's working directory.

The empty [private configuration template](config/private_config.example.yaml) is separate from local credentials in ignored `config/private_config.yaml`. Offline training and evaluation do not load that file.

Validate a configuration with:

```bash
PYTHONPATH=src python -m syndra_tcm.cli --config config/default.yaml validate-config
```

For configuration validation and Stage 1, a partial override can be supplied before the subcommand, for example `--override config/run.yaml`. Stage 2 and evaluation use the checkpoint configuration and reject `--config` and `--override`.

## Training and evaluation

Train the base model:

```bash
PYTHONPATH=src python -m syndra_tcm.cli --config config/default.yaml train-stage1
```

Train the Gate and final classifier layer from the selected Stage 1 checkpoint:

```bash
PYTHONPATH=src python -m syndra_tcm.cli train-stage2 --stage1 outputs/run/stage1/best.pt --device cuda
```

Evaluate the checkpoint on the labeled test file after LLM segmentation:

```bash
PYTHONPATH=src python -m syndra_tcm.cli evaluate --checkpoint outputs/run/stage2/best.pt --input data/test.jsonl --output outputs/test_predictions.jsonl --device cuda
```

Stage 2 checks that training and development data match the Stage 1 input signatures. Output stage folders and evaluation files are created without overwriting existing runs. Keep each `best.pt` together with its adjacent `tokenizer/` folder when moving checkpoints.

Training uses cross entropy and selects checkpoints by full-development-set Macro-F1, retaining the first checkpoint on a tie. Macro-F1 includes every class in the label mapping.
