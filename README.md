# LaT: LLM-as-Trainer for Multi-Task Vehicle Routing Solvers

Official research code for **LaT**, a plug-and-play training paradigm that uses a pretrained large language model as an external trainer for multi-task neural vehicle routing solvers.

> Paper: *LaT: LLM-as-Trainer for Multi-Task Vehicle Routing Solvers*

Multi-task VRP solvers share parameters across tasks with different optimization difficulty. LaT periodically summarizes validation performance across all tasks and asks a frozen LLM to produce a stage-wise constraint guidance vector. The vector is combined with the active task constraints and injected into lightweight encoder side branches during subsequent policy optimization.

The LLM does not construct routes, receive gradients, or update solver parameters directly. After training, the final guidance vector is fixed and the LLM is removed, so evaluation requires no LLM API call.

## VRP tasks

The benchmark contains 16 variants formed from five elementary constraints:

- `C`: capacity
- `O`: open route
- `B`: backhaul
- `L`: route-length limit
- `TW`: time window

| Variant | C | O | B | L | TW | Split |
|---|:---:|:---:|:---:|:---:|:---:|---|
| CVRP | ✓ |  |  |  |  | Train |
| OVRP | ✓ | ✓ |  |  |  | Train |
| VRPB | ✓ |  | ✓ |  |  | Train |
| VRPL | ✓ |  |  | ✓ |  | Train |
| VRPTW | ✓ |  |  |  | ✓ | Train |
| OVRPTW | ✓ | ✓ |  |  | ✓ | Train |
| OVRPB | ✓ | ✓ | ✓ |  |  | Unseen |
| OVRPL | ✓ | ✓ |  | ✓ |  | Unseen |
| VRPBL | ✓ |  | ✓ | ✓ |  | Unseen |
| VRPBTW | ✓ |  | ✓ |  | ✓ | Unseen |
| VRPLTW | ✓ |  |  | ✓ | ✓ | Unseen |
| OVRPBL | ✓ | ✓ | ✓ | ✓ |  | Unseen |
| OVRPBTW | ✓ | ✓ | ✓ |  | ✓ | Unseen |
| OVRPLTW | ✓ | ✓ |  | ✓ | ✓ | Unseen |
| VRPBLTW | ✓ |  | ✓ | ✓ | ✓ | Unseen |
| OVRPBLTW | ✓ | ✓ | ✓ | ✓ | ✓ | Unseen |

`Train_ALL` jointly trains on the six training variants. `ALL` evaluates all 16 variants, including the ten unseen constraint combinations.


## Installation

Requirements:

- Python 3.8 or later
- PyTorch 1.12 or later
- Git LFS for packaged `.pkl` datasets and checkpoints

```bash
git clone <REPOSITORY_URL>
cd LaT
git lfs install
git lfs pull
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux or macOS:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU training, install the PyTorch build matching the local CUDA toolkit before installing the remaining dependencies.

## Verify the environment

```bash
python lat.py list
python lat.py doctor
```

## Reproduce paper training

The paper trains separate models for `N=50` and `N=100` with the following schedule:

| Setting | Value |
|---|---:|
| Epochs | 5,000 |
| Training instances per epoch | 20,000 |
| Batch size | 128 |
| Validation interval | 500 epochs |
| LLM guidance update interval | 500 epochs |
| Validation-history length | 5 records |
| External trainer | GLM-5.1 |

Set the LLM API key before training.

Windows PowerShell:

```powershell
$env:LLM_CONTROL_API_KEY="your-api-key"
```

Linux or macOS:

```bash
export LLM_CONTROL_API_KEY="your-api-key"
```

Example for 50-node LaT-POMO-MTL:

```bash
python train.py \
  --model_type MTL \
  --problem Train_ALL \
  --problem_size 50 \
  --pomo_size 50 \
  --epochs 5000 \
  --train_episodes 20000 \
  --train_batch_size 128 \
  --validation_interval 500 \
  --val_data_dir ./data_val \
  --control_update_interval 500 \
  --control_injection encoder_all \
  --llm_control \
  --llm_control_model glm-5.1 \
  --llm_control_base_url https://open.bigmodel.cn/api/paas/v4
```

Run the same configuration with `--problem_size 100 --pomo_size 100` for the 100-node setting.

Select another paper backbone with one of:

```bash
python train.py --model_type MOE       --problem Train_ALL --problem_size 50 --pomo_size 50
python train.py --model_type MOE_LIGHT --problem Train_ALL --problem_size 50 --pomo_size 50
python train.py --model_type CADA      --problem Train_ALL --problem_size 50 --pomo_size 50
python train.py --model_type RELD      --problem Train_ALL --problem_size 50 --pomo_size 50 --ffidt
```

MOE and MOE_LIGHT retain their expert-routing options. ReLD uses `--ffidt` by default. This repository packages the five main backbones (`MTL`, `MOE`, `MOE_LIGHT`, `CADA`, and `RELD`); `LaT-CCL` is obtained by adding the same `SideControlBranch` module to the official CCL encoder. Run `python train.py --help` for all architecture and optimization parameters.

Training outputs are written to:

```text
results/<model_type>/<run_id>/
```

LLM guidance updates require a valid endpoint and API key. API failures are retried according to `--llm_control_retries`; if the request still fails or the response is invalid, training stops with an error. No gap-based rule substitutes for the LLM. Before validation statistics are available, training uses the initial guidance vector.

For an offline run, `--no_llm_control` disables LLM updates and uses the fixed initial `--control_guidance` vector (all ones by default). This keeps the LaT side branch enabled. Use `--no_llm_control --no_control_branch` to train the original backbone without LaT.

## Evaluation

Evaluation does not require an LLM API key. Use a checkpoint trained with the matching backbone, architecture, and problem size.

```bash
python test.py \
  --model_type MTL \
  --checkpoint results/mtl/<run_id>/epoch-5000.pt \
  --problem ALL \
  --problem_size 50 \
  --pomo_size 50 \
  --test_episodes 1000 \
  --aug_factor 8
```

Other backbones:

```bash
python test.py --model_type MOE       --checkpoint results/moe/<run_id>/epoch-5000.pt
python test.py --model_type MOE_LIGHT --checkpoint results/moe_light/<run_id>/epoch-5000.pt
python test.py --model_type CADA      --checkpoint results/cada/<run_id>/epoch-5000.pt
python test.py --model_type RELD      --checkpoint results/reld/<run_id>/epoch-5000.pt
```

Checkpoint metadata is checked against the selected `--model_type`.

Run `python test.py --help` for custom datasets, augmentation, sampling, fine-tuning, and benchmark options.



## Data

The `data/` directory contains the test VRP instances, test reference solutions, CVRPLIB Set-X instances, and Solomon VRPTW instances. Validation instances used by LaT during training are disjoint from `data/` and placed under `--val_data_dir` (default `./data_val`, using the same per-variant subdirectory layout and offline reference-solution files).

Generate disjoint validation instances with:

```bash
python generate_data.py --problem ALL --problem_size 50 --num_samples 1000 --dir ./data_val --seed 2026 --no_cuda
```

Generated instances do not include the reference solutions required for relative-gap evaluation.



## License

See [LICENSE](LICENSE).
