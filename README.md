# LeanWAM: Learning Latent World Action Models from Frozen Video Models

[Paper](https://arxiv.org/abs/2611.31740v1) · [Project Page](https://shaolonl-16.github.io/leanwam/)

LeanWAM transfers frozen video priors into a compact policy through predictive tokens and world tokens. This repository provides **two-stage training on LIBERO**, **PyTorch and optional JAX inference**, and **LIBERO / LIBERO-Plus evaluation**.

[![LeanWAM overview: two-stage training with predictive tokens and world tokens](assets/overview.png)](assets/overview.pdf)

## Installation

Run all commands from the repository root:

```bash
git clone https://github.com/shaolonl-16/LeanWAM-code.git
cd LeanWAM-code

conda create -n leanwam python=3.10 -y
conda activate leanwam
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements/train.txt
pip install -e . --no-deps
cp configs/local.example.yaml local.yaml
export LEANWAM_LOCAL_CONFIG="$PWD/local.yaml"
```

Use `requirements/torch.txt` for inference only. DeepSpeed needs a compatible CUDA toolkit; Flash Attention is not required. Keep machine-specific paths and optional W&B settings in `local.yaml`, which is ignored by Git. Required unset fields produce a configuration error.

## Data and pretrained models

Download the four [IPEC-COMMUNITY LIBERO exports](https://huggingface.co/collections/IPEC-COMMUNITY/libero-benchmark-dataset) and prepare their modality metadata:

```bash
python -m leanwam.data.prepare --root data/LIBERO --download
```

Set `data.root` to the absolute path of `data/LIBERO`. It must contain `libero_{object,goal,spatial,10}_no_noops_1.0.0_lerobot/`, each with `meta/`, `data/` and `videos/`. These LeRobot v2.1 Parquet/MP4 exports already remove no-op actions; no additional conversion is needed. Omit `--download` to prepare existing exports.

Download the external pretrained models below and set their absolute paths in `local.yaml`. These are separate from the LeanWAM checkpoints produced by training.

| Model | Local path → config field | Used for |
|---|---|---|
| [DINOv3 ViT-L/16](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) | `weights/dinov3` → `assets.dino` | Both stages and inference |
| [VGGT-Ω](https://huggingface.co/facebook/VGGT-Omega) | `weights/vggt/vggt_omega_1b_512.pt` → `assets.vggt` | Stage 1 geometry targets |
| [Cosmos-Predict2.5-2B](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B) | `weights/cosmos` → `assets.cosmos` | Stage 1 and teacher caches |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | `weights/qwen` → `assets.qwen` | Stage 2 and inference |

```bash
hf download facebook/dinov3-vitl16-pretrain-lvd1689m --local-dir weights/dinov3
hf download facebook/VGGT-Omega vggt_omega_1b_512.pt --local-dir weights/vggt
hf download Qwen/Qwen3.5-0.8B --local-dir weights/qwen
hf download nvidia/Cosmos-Predict2.5-2B tokenizer.pth \
  base/post-trained/81edfebe-bd6a-4039-8c1d-737df1a790bf_ema_bf16.pt --local-dir weights/cosmos
```

Accept the model providers' access terms and authenticate with `hf auth login` where required. Cosmos includes the required VAE in `tokenizer.pth`; no separate Wan or text encoder download is needed.

## Training

Set `data.cache.stage1` and `data.cache.stage2` to the absolute paths of `cache/stage1` and `cache/stage2`. Generate Stage 1 features and start training on one GPU:

```bash
leanwam cache 1 --output cache/stage1 --write
accelerate launch --config_file configs/accelerate.yaml -m leanwam train 1
```

Set `assets.stage1_checkpoint` to the absolute path of `outputs/libero_stage1/final_model/pytorch_model.pt`. Generate the Stage 2 teacher targets and train the policy:

```bash
leanwam cache 2 --output cache/stage2 --stage1-cache cache/stage1 --write
accelerate launch --config_file configs/accelerate.yaml -m leanwam train 2
```

Cache generation resumes incomplete rows. Existing caches can be reused when their dataset, teacher and preprocessing manifests match.

Training defaults to one GPU. For multiple GPUs, add `--num_processes N` before `-m leanwam` (or edit `configs/accelerate.yaml`). For parallel cache generation, replace `leanwam cache` with `torchrun --standalone --nproc_per_node=N -m leanwam cache`. Adjust per-GPU batch size with `--set data.batch_size=...` to fit your GPU memory. With the default accumulation of 1, effective batch size is `data.batch_size × GPU count`; the paper used eight GPUs with batches of 256 / 1024 for Stage 1 / Stage 2.

Stage 1 initializes the frozen teacher for Stage 2. Stage 2 runs for **35 epochs** and saves to `outputs/libero_stage2/`.

## Inference

Set `assets.stage2_checkpoint` to your trained `.pt` file. Keep `config.yaml` and `dataset_statistics.json` in its training run directory alongside `checkpoints/` and `final_model/`.

```bash
# input.npz: uint8 RGB head/wrist images, scalar instruction string, float32 state[8]
leanwam infer --input input.npz --output outputs/actions.npy
leanwam serve --port 10095
```

PyTorch is the default backend. Optional acceleration settings are `inference.qwen_dino_parallel`, `cuda_graph`, `compile_action` and `compact_action_kv`; enable them in `local.yaml` or with `--set inference.<option>=true`.

<details>
<summary>Optional JAX backend</summary>

Use a separate Python 3.11 environment. The same checkpoint is converted in memory; no separate weight export is needed.

```bash
conda create -n leanwam-jax python=3.11 -y
conda activate leanwam-jax
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements/jax.txt
pip install -e . --no-deps
export XLA_PYTHON_CLIENT_PREALLOCATE=false
leanwam infer --backend jax --input input.npz --output outputs/actions_jax.npy
leanwam serve --backend jax --port 10095
```

For evaluation, set `evaluation.policy_python` to this environment's Python and add `--backend jax`. The first inference call compiles the model.

</details>

## Evaluation

Use a separate simulator environment for both benchmarks. Follow the official [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO#installtion) and [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus#%EF%B8%8F-installation) instructions for system dependencies and assets, then use the pinned setup below.

<details>
<summary>Simulator installation and path setup</summary>

```bash
conda create -n leanwam-sim python=3.10 -y
conda activate leanwam-sim
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements/benchmark.txt
pip install -e . --no-deps
export LEANWAM_ROOT="$PWD"
export LIBERO_HOME="$PWD/.local/benchmarks/LIBERO"
export LIBERO_PLUS_HOME="$PWD/.local/benchmarks/LIBERO-plus"
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_HOME"
git -C "$LIBERO_HOME" checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
git clone https://github.com/sylvestf/LIBERO-plus.git "$LIBERO_PLUS_HOME"
git -C "$LIBERO_PLUS_HOME" checkout 4976dc30028e805ff8094b55501d532c48fec182
# Download assets.zip from https://huggingface.co/datasets/Sylvest/LIBERO-plus
# and extract it into "$LIBERO_PLUS_HOME/libero/libero/" before continuing.
git -C "$LIBERO_PLUS_HOME" apply "$LEANWAM_ROOT/patches/libero_plus_numpy2.patch"
python -m leanwam.evaluation.configure --home "$LIBERO_HOME" --config .local/libero
python -m leanwam.evaluation.configure --home "$LIBERO_PLUS_HOME" --config .local/libero_plus
```

In `local.yaml`, set `evaluation.libero_home` / `libero_plus_home` to these checkouts, `libero_config` / `libero_plus_config` to the generated configuration directories, and `policy_python` / `benchmark_python` to the policy / simulator Python executables. Use absolute paths throughout.

</details>

Set `evaluation.checkpoint_dir` to your Stage 2 output directory. Evaluation defaults to **GPU 0**, running the four suites sequentially. Use `--gpus 0-3` (or `evaluation.gpus` in `local.yaml`) to evaluate on multiple GPUs.

```bash
conda activate leanwam
leanwam evaluate libero --output outputs/eval_libero
leanwam evaluate libero_plus --output outputs/eval_libero_plus
```

These defaults apply to both backends. Use `--checkpoint PATH` to select a checkpoint explicitly, `--set inference.execution_horizon=12` to change the execution length, and `--resume` to continue an interrupted evaluation. Results are saved in `summary.txt` and `summary.json`. Sampling is stochastic, so repeated evaluations can differ.

## Citation

```bibtex
@article{li2026leanwam,
  title   = {{LeanWAM}: Learning Latent World Action Models from Frozen Video Models},
  author  = {Li, Shaolong and Fu, Hongze and Chai, Joyce and Dai, Yinpei},
  journal = {arXiv preprint arXiv:2611.31740},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.31740}
}
```

## Acknowledgments and license

This implementation builds on StarVLA, EasyWAM and the pretrained models listed above. LeanWAM-specific code uses the [MIT License](LICENSE). Third-party code retains its own terms, including VGGT-Ω's noncommercial research license; see [third-party notices](LICENSES/NOTICE.md).
