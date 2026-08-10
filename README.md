# SQL-Verifier

HeroSQL is a Hierarchical Encoding and Representation Of SQL queries for semantic validation.

This repository contains:

- data preprocessing pipelines for building verification datasets from Text-to-SQL benchmarks,
- training code for neural verifier,
- inference code for evaluating trained checkpoints on individual datasets.

## Reproduction Overview

The standard workflow is:

1. Prepare the Python environment and Java SQL-plan service.
2. Download or place the required foundation models locally.
3. Prepare the raw datasets in the directory layout expected by this project.
4. Run the preprocessing script to generate candidate SQL, execute them, filter invalid examples, and build logical-plan graphs.
5. Optionally merge processed datasets into the training split.
6. Train the verifier with the training script.
7. Export the best checkpoint into the naming convention expected by the inference script.
8. Run inference and inspect the saved JSON results.

If you only want to evaluate with already prepared checkpoints and processed data, you can start from the training or inference sections directly.

## Requirements

### System

- Linux
- Python 3.10 or newer
- CUDA-capable GPU(s)
- Java 21+
- Maven 3.x

### Python dependencies

Core dependencies are defined in `requirements.txt` and include:

- `torch`, `pytorch-lightning`, `torch-geometric`
- `transformers`, `vllm`, `accelerate`
- `sqlglot`
- `jsonargparse`, `tensorboard`

## Environment Setup

The repository has been used with a Conda environment named `verifier`.

```bash
conda create -n verifier python=3.12 -y
conda activate verifier

pip install -e .
```


## Build the SQL Logical Plan Service

Logical-plan extraction depends on the Java service in `sqlplan/`. Preprocessing will fail if this service is not available.

Build it:

```bash
cd sqlplan
mvn clean package
```

Run it in a separate terminal before preprocessing:

```bash
cd sqlplan
java -jar target/sqlplan-1.0.0.jar
```

By default, the Python analyzer expects the service at `http://localhost:8080/plan/`.

## Model Preparation

The scripts are written to use local model paths. Update the paths in the shell scripts before running them.

The project has been used with:

- `Qwen/Qwen2.5-Coder-7B-Instruct` for candidate SQL generation,
- `Qwen/Qwen3-0.6B` or similar chat models for baseline judging,
- `Qwen/Qwen3-Embedding-0.6B`, `Qwen/Qwen3-Embedding-4B`, or `google/embeddinggemma-300m` for the verifier encoder.

If you use ModelScope, the following commands match the repository's original setup:

```bash
pip install modelscope

modelscope download --model Qwen/Qwen3-0.6B --local_dir /data/Qwen/Qwen3-0.6B
modelscope download --model Qwen/Qwen3-Embedding-0.6B --local_dir /data/Qwen/Qwen3-Embedding-0.6B
modelscope download --model google/embeddinggemma-300m --local_dir /data/google/embeddinggemma-300m
modelscope download --model google/gemma-3-270m-it --local_dir /data/google/gemma-3-270m-it
modelscope download --model Qwen/Qwen3-4B --local_dir /data/Qwen/Qwen3-4B
modelscope download --model Qwen/Qwen3-Embedding-4B --local_dir /data/Qwen/Qwen3-Embedding-4B
```

## Dataset Preparation

Download the benchmarks you plan to use from their official releases and place
the extracted files under `data/`:

| Benchmark | Download | Place under |
| --- | --- | --- |
| BIRD | [Official site](https://bird-bench.github.io/) | `data/bird/` |
| Spider | [Official site](https://yale-lily.github.io/spider) | `data/spider/` |
| CSpider | [Official repository](https://github.com/taolusi/chisp) | `data/cspider/` |
| EHRSQL | [Official repository](https://github.com/glee4810/ehrsql-2024) | `data/ehr/` |
| Spider 2.0 | [Official repository](https://github.com/xlang-ai/Spider2) | `data/spider2/` |
| AMBROSIA | [Official site](https://ambrosia-benchmark.github.io/) | `data/ambrosia/` |

For most benchmarks, arrange the downloaded annotations and databases by split:

```text
data/<dataset>/<mode>/<mode>.json
data/<dataset>/<mode>/<mode>_databases/<db_id>/<db_id>.sqlite
```

where `<mode>` is `train` or `dev`. The two exceptions are:

- `ehr` uses `data/ehr/mimic_iv.sqlite` as the database file.
- `spider2` expects databases under `data/spider2/databases/<db_id>.sqlite`.

## Script Conventions

All major workflows in this repository are driven by shell scripts under `scripts/`.

These scripts are templates, not parameter-free launchers. Before running them, open the script and update the variables at the top, such as:

- `CUDA_VISIBLE_DEVICES`
- `MODEL`
- `METHOD`
- `BATCH_SIZE`
- dataset loops like `for DATASET in ...`
- mode loops like `for MODE in train dev`

The commands below assume you run them from the repository root.


## Recommended End-to-End Reproduction Path

For a clean reproduction close to the current repository defaults:

1. Build and start the `sqlplan` service.
2. Download the benchmark data you plan to use and place it in the layout above.
3. Edit `scripts/data_generation.sh` to select the required benchmarks and splits.
4. Run `bash scripts/data_generation.sh`.
5. Run `python preprocess/merge_train.py` to create the `all` split.
6. Edit `scripts/train_model.sh` for your embedding model and hardware.
7. Run `bash scripts/train_model.sh`.
8. Copy the best checkpoint from `lightning_logs/` into `checkpoints/<method>/all_<embedding_model_basename>_<seed>.ckpt`.
9. Edit `scripts/infer_model.sh` to target the evaluation dataset(s).
10. Run `bash scripts/infer_model.sh`.
11. Optionally run `bash scripts/run_baseline.sh` for LLM baseline comparisons.

## Results and Artifacts

The main output locations are:

- `data/processed/`: verifier-ready datasets and logical-plan graphs
- `results/eval/`: intermediate preprocessing artifacts
- `results/<dataset>/...`: baseline or inference predictions
- `lightning_logs/`: TensorBoard logs and Lightning checkpoints
- `checkpoints/`: exported checkpoints used by the inference and app code

## Troubleshooting

### Preprocessing fails when generating SQL plans

Check that:

- the Java service in `sqlplan/` is running,
- port `8080` is reachable locally,
- the SQLite database paths inside your dataset JSON files are correct.

### Training starts but inference cannot find a checkpoint

This usually means the best checkpoint still lives only under `lightning_logs/`. Copy it into the expected `checkpoints/<method>/...` path described above.

### Baseline or training scripts use the wrong model path

The shell scripts use local absolute paths by default. Update the `MODEL=...` assignments before running them.

### The combined training dataset is missing

Run preprocessing for both `bird` and `spider`, then execute:

```bash
python preprocess/merge_train.py
```

### GPU memory is insufficient

Reduce `BATCH_SIZE` in the corresponding script and, if needed, restrict `CUDA_VISIBLE_DEVICES` to fewer GPUs.

## Development Notes

To run tests:

```bash
pytest
```

To lint the codebase with Ruff:

```bash
ruff check .
```

## License

This project is released under the Apache 2.0 License. See `LICENSE` for details.
