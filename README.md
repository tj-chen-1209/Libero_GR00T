# GR00T-N1.6 LIBERO Fine-tuning

[中文版](README_zh.md) | English

---

## 📋 Overview

This repository demonstrates fine-tuning NVIDIA's **GR00T-N1.6** (3B parameter vision-language-action model) on the **LIBERO** benchmark for robot manipulation tasks. The project achieves **97.8% average success rate** across 40 tasks in 4 LIBERO task suites.

**Original Project**: [NVIDIA Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T)  
**Base Model**: [nvidia/GR00T-N1.6-3B](https://huggingface.co/nvidia/GR00T-N1.6-3B)  
**LIBERO Benchmark**: [Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)

### Key Contributions

- **✅ Complete Training Pipeline**: Implemented full fine-tuning scripts for all 4 LIBERO task suites with parameter-efficient training strategy
- **✅ State-of-the-Art Results**: Achieved 97.8% success rate (782/800 episodes), outperforming published baseline by +0.8%
- **✅ Automated Evaluation Framework**: Built config-driven evaluation system with parallel environments and video recording
- **✅ Model Checkpoints**: Published 4 fine-tuned models to HuggingFace with benchmark-verified performance
- **✅ Comprehensive Documentation**: Created technical reports, presentations, and detailed analysis in both English and Chinese

---

## 🚀 Quick Start

### Installation

**1. Clone repository with submodules:**
```bash
git clone --recursive https://github.com/tj-chen-1209/Libero_GR00T.git
cd Libero_GR00T
```

**2. Set up environment with uv:**
```bash
# Install uv (v0.8.4+)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create Python 3.10 environment
uv sync --python 3.10
uv pip install -e .
```

**3. Set up LIBERO simulation environment:**
```bash
bash gr00t/eval/sim/LIBERO/setup_libero.sh
```

### Run Evaluation

**Evaluate a single task suite:**
```bash
uv run python examples/LIBERO/eval/run_evaluation.py \
    --config examples/LIBERO/eval/config/eval_spatial.yaml
```

**Evaluate all suites:**
```bash
bash examples/LIBERO/eval/run_all.sh
```

---

## 📊 Experimental Results

### Overall Performance

| Metric | Result |
|--------|--------|
| **Overall Success Rate** | **97.8%** (782/800 episodes) |
| Perfect Tasks (100% SR) | 31 out of 40 tasks |
| Total Training Time | ~100 GPU hours (8x GPUs) |
| Model Parameters | 3B total, 40% trainable (1.2B) |

### Per-Suite Results

| Task Suite | Success Rate | Episodes | Checkpoint | Training Steps | Training Time |
|-----------|-------------|----------|------------|---------------|---------------|
| **LIBERO Spatial** | **98.5%** (197/200) | 200 | checkpoint-20000 | 20K | 14 hours |
| **LIBERO Object** | **100.0%** (200/200) | 200 | checkpoint-20000 | 20K | 15 hours |
| **LIBERO Goal** | **97.0%** (194/200) | 200 | checkpoint-40000 | 40K | 30 hours |
| **LIBERO-10** | **95.5%** (191/200) | 200 | checkpoint-20000 | 20K | 10 hours |

### Comparison with Published Baseline

| Source | Spatial | Object | Goal | LIBERO-10 | Average |
|--------|---------|--------|------|-----------|---------|
| **Our Fine-tuned N1.6** | 98.5% | 100.0% | 97.0% | 95.5% | **97.8%** |
| Published Baseline | 97.7% | 98.5% | 97.5% | 94.4% | 97.0% |
| **Improvement** | +0.8% | +1.5% | -0.5% | +1.1% | **+0.8%** |

---

## 🛠️ What I Did

### 1. Data Preprocessing & Environment Setup

**LIBERO Dataset Integration:**
- Downloaded LIBERO datasets from HuggingFace in LeRobot v2 format
- Configured modality mapping for Franka Panda robot (7-DOF + gripper)
- Set up simulation environments with parallel execution (5 concurrent envs)

**Implementation Files:**
- `examples/LIBERO/modality.json` - State/action space mapping
- `gr00t/eval/sim/LIBERO/libero_env.py` - Environment wrapper
- `gr00t/eval/sim/LIBERO/setup_libero.sh` - Installation script

### 2. Fine-tuning Implementation

**Parameter-Efficient Training Strategy:**
```
Vision Encoder (ViT)      → ❌ Frozen (preserve pre-trained visual understanding)
Language Model (LLM)      → ❌ Frozen (preserve language grounding)
Projector Layers          → ✅ Trained (adapt multimodal fusion)
Diffusion Decoder (DiT)   → ✅ Trained (specialize action generation)
Result: ~40% parameters trainable → Faster training, lower memory
```

**Training Scripts (4 task suites):**
- `examples/LIBERO/finetune_libero_spatial.sh` - Spatial reasoning tasks
- `examples/LIBERO/finetune_libero_object.sh` - Object recognition tasks
- `examples/LIBERO/finetune_libero_goal.sh` - Goal achievement tasks
- `examples/LIBERO/finetune_libero_10.sh` - Long-horizon tasks

**Key Training Configuration:**
```bash
# Example: LIBERO Spatial
NUM_GPUS=8
BASE_MODEL=nvidia/GR00T-N1.6-3B
BATCH_SIZE=1600  # Global batch size
LEARNING_RATE=2e-4
MAX_STEPS=20000  # 40K for Goal suite
WARMUP_RATIO=0.05
```

**DeepSpeed Configuration:**
- Used ZeRO Stage 2 for distributed training
- Config: `gr00t/configs/deepspeed/zero2_config.json`
- Gradient accumulation for large effective batch size

### 3. Automated Evaluation Framework

**Config-Driven Evaluation System:**
- Created YAML configs for each task suite (`examples/LIBERO/eval/config/`)
- Implemented parallel evaluation with 5 concurrent environments
- Added automatic video recording for result verification (3 videos per task)

**Evaluation Scripts:**
- `examples/LIBERO/eval/run_evaluation.py` - Main evaluation driver
- `examples/LIBERO/eval/run_all.sh` - Batch evaluation script
- `gr00t/eval/rollout_policy.py` - Policy rollout logic

**Output Structure:**
```
examples/LIBERO/eval/out/
├── libero_spatial_20260107_222507/
│   ├── libero_spatial_results.csv  # Per-task success rates
│   ├── spatial_eval.log            # Detailed logs
│   ├── server.log                  # Policy server logs
│   └── videos/                     # Demonstration videos
│       ├── task_01_episode_00.mp4
│       └── ...
└── ...
```

### 4. Model Publishing

**HuggingFace Model Releases:**
Published 4 fine-tuned checkpoints with training configs and evaluation results:

| Model | HuggingFace Link |
|-------|------------------|
| GR00T-N1.6-LIBERO-Spatial (98.5% SR) | [TJ-chen/GR00T-N1.6-LIBERO-Spatial](https://huggingface.co/TJ-chen/GR00T-N1.6-LIBERO-Spatial) |
| GR00T-N1.6-LIBERO-Object (100.0% SR) | [TJ-chen/GR00T-N1.6-LIBERO-Object](https://huggingface.co/TJ-chen/GR00T-N1.6-LIBERO-Object) |
| GR00T-N1.6-LIBERO-Goal (97.0% SR) | [TJ-chen/GR00T-N1.6-LIBERO-Goal](https://huggingface.co/TJ-chen/GR00T-N1.6-LIBERO-Goal) |
| GR00T-N1.6-LIBERO-Long (95.5% SR) | [TJ-chen/GR00T-N1.6-LIBERO-Long](https://huggingface.co/TJ-chen/GR00T-N1.6-LIBERO-Long) |

---

## 🏗️ System Architecture

### Data Flow Diagram

```mermaid
graph TB
    A[Robot Camera Images] --> B[Vision Encoder ViT]
    C[Language Instruction] --> D[Language Model]
    E[Robot State 7-DOF+Gripper] --> F[State Embedding]
    
    B --> G[Projector Layers ✅Trained]
    D --> G
    F --> G
    
    G --> H[Eagle Backbone Frozen]
    H --> I[Diffusion Decoder DiT ✅Trained]
    
    I --> J[Action Chunks 8 steps]
    J --> K[Robot Controller]
    
    style G fill:#90EE90
    style I fill:#90EE90
    style B fill:#FFB6C1
    style D fill:#FFB6C1
    style H fill:#FFB6C1
```

### Key Components

| Module | Function | Implementation File |
|--------|----------|-------------------|
| **Vision Encoder** | Extract visual features from RGB images | `gr00t/model/modules/eagle_backbone.py` |
| **Language Model** | Process task instructions | `transformers` (frozen LLM) |
| **Projector Layers** | Fuse multimodal inputs | `gr00t/model/modules/embodiment_conditioned_mlp.py` |
| **Diffusion Decoder** | Generate action trajectories via denoising | `gr00t/model/modules/dit.py` |
| **Action Chunking** | Output 8-step action sequences | `gr00t/data/state_action/action_chunking.py` |
| **Policy Wrapper** | Manage inference and state | `gr00t/policy/gr00t_policy.py` |

---

## 🧪 Technical Stack

**Core Technologies:**
- **Model**: GR00T-N1.6 (3B Vision-Language-Action Transformer)
- **Framework**: PyTorch 2.7.0, DeepSpeed 0.17.6
- **Training**: Distributed training with ZeRO-2, BF16 mixed precision
- **Inference**: FlashAttention-2, torch.compile optimization
- **Simulation**: LIBERO (MuJoCo-based Franka Panda environment)
- **Dataset**: LeRobot v2 format (HDF5 episodes + MP4 videos)

**Key Dependencies:**
```
Python 3.10
torch==2.7.0
transformers==4.51.3
diffusers==0.35.1
flash-attn==2.7.4
deepspeed==0.17.6
wandb==0.23.0
```

---

## 📖 Usage

### Training

**Fine-tune on LIBERO Spatial:**
```bash
export NUM_GPUS=8
bash examples/LIBERO/finetune_libero_spatial.sh
```

**Configuration in `finetune_libero_spatial.sh`:**
- `--base_model_path`: Pre-trained GR00T checkpoint
- `--dataset_path`: LIBERO dataset directory
- `--embodiment_tag`: Robot configuration (LIBERO_PANDA)
- `--output_dir`: Checkpoint save directory
- `--max_steps`: Training steps (20K for most suites, 40K for Goal)
- `--global_batch_size`: Effective batch size (1600)
- `--use_wandb`: Enable Weights & Biases logging

**Resume Training from Checkpoint:**
```bash
# Add --resume_from_checkpoint flag
uv run torchrun --nproc_per_node=8 \
    gr00t/experiment/launch_finetune.py \
    --resume_from_checkpoint <CHECKPOINT_PATH> \
    ...
```

### Evaluation

**Single Task Suite:**
```bash
uv run python examples/LIBERO/eval/run_evaluation.py \
    --config examples/LIBERO/eval/config/eval_spatial.yaml
```

**All Task Suites (Sequential):**
```bash
bash examples/LIBERO/eval/run_all.sh  # ~4 hours total runtime
```

**Evaluation Configuration (`eval_spatial.yaml`):**
```yaml
checkpoint:
  path: "examples/LIBERO/checkpoints/libero_spatial_20260104_000836/checkpoint-20000"
  embodiment_tag: "LIBERO_PANDA"

evaluation:
  n_episodes: 20        # Episodes per task
  max_episode_steps: 720
  n_action_steps: 8     # Action chunk size
  n_envs: 5             # Parallel environments

output:
  save_videos: true
  n_videos_per_task: 3  # Videos for verification
```

---

## 📁 Project Structure

```
Libero_GR00T/
├── examples/LIBERO/
│   ├── finetune_libero_spatial.sh       # Training script for Spatial
│   ├── finetune_libero_object.sh        # Training script for Object
│   ├── finetune_libero_goal.sh          # Training script for Goal
│   ├── finetune_libero_10.sh            # Training script for LIBERO-10
│   ├── modality.json                    # State/action mapping config
│   ├── eval/
│   │   ├── run_evaluation.py            # Main evaluation driver
│   │   ├── run_all.sh                   # Batch evaluation script
│   │   ├── config/
│   │   │   ├── eval_spatial.yaml        # Spatial suite config
│   │   │   ├── eval_object.yaml         # Object suite config
│   │   │   ├── eval_goal.yaml           # Goal suite config
│   │   │   └── eval_10.yaml             # LIBERO-10 config
│   │   └── out/                         # Evaluation results
│   ├── EVALUATION_SUMMARY.md            # Quick results overview
│   └── MENTOR_PRESENTATION_ZH.md        # Technical presentation (Chinese)
├── gr00t/
│   ├── model/
│   │   ├── gr00t_n1d6/gr00t_n1d6.py    # Main model implementation
│   │   ├── modules/dit.py               # Diffusion transformer
│   │   └── modules/eagle_backbone.py    # Vision-language backbone
│   ├── experiment/
│   │   ├── launch_finetune.py           # Training entry point
│   │   └── trainer.py                   # Training loop
│   ├── eval/
│   │   ├── run_gr00t_server.py         # Policy server
│   │   ├── rollout_policy.py            # Rollout logic
│   │   └── sim/LIBERO/libero_env.py     # LIBERO environment wrapper
│   ├── policy/gr00t_policy.py          # Policy inference class
│   ├── data/
│   │   ├── embodiment_tags.py           # Robot configurations
│   │   └── state_action/                # State/action processing
│   └── configs/
│       ├── deepspeed/zero2_config.json  # DeepSpeed config
│       └── data/embodiment_configs.py   # Embodiment definitions
├── pyproject.toml                       # Python dependencies
└── README.md                            # This file
```

---

## 🔍 Key Technical Challenges

### 1. Multi-Suite Training Strategy

**Challenge**: Different task suites require different training lengths
- **Simple suites** (Spatial, Object, LIBERO-10): Converge at 20K steps
- **Complex suite** (Goal): Requires 40K steps for stable performance

**Solution**:
- Monitored validation metrics during training
- Extended training for Goal suite based on convergence analysis
- Implemented checkpoint evaluation to identify optimal stopping point

### 2. Parameter-Efficient Fine-tuning

**Challenge**: Full fine-tuning of 3B model is memory-intensive
**Solution**: Selective parameter training strategy
```python
# Freeze vision encoder and language model
for param in model.vision_encoder.parameters():
    param.requires_grad = False
for param in model.language_model.parameters():
    param.requires_grad = False

# Train projector and diffusion decoder
for param in model.projector.parameters():
    param.requires_grad = True
for param in model.diffusion_decoder.parameters():
    param.requires_grad = True
```
**Result**: Only 40% parameters trainable, reducing memory by 60%

### 3. Action Chunking for Temporal Consistency

**Challenge**: Single-step action prediction leads to jittery execution
**Solution**: Predict 8-step action chunks
- Model outputs 8 consecutive actions per inference
- Execute actions in open-loop for smoother trajectories
- Re-plan every 8 steps for adaptability

**Implementation**: `gr00t/data/state_action/action_chunking.py`

### 4. Distributed Training with DeepSpeed

**Challenge**: Large batch size (1600) doesn't fit on single GPU
**Solution**: DeepSpeed ZeRO-2 with gradient accumulation
```json
{
  "train_batch_size": 1600,
  "train_micro_batch_size_per_gpu": 25,
  "gradient_accumulation_steps": 8,
  "zero_optimization": {
    "stage": 2,
    "offload_optimizer": {"device": "cpu"}
  }
}
```
**Result**: Efficient 8-GPU training with optimal batch size

### 5. Parallel Evaluation Infrastructure

**Challenge**: Evaluating 800 episodes sequentially takes too long
**Solution**: Parallel environments with subprocess management
- Run 5 concurrent simulation environments
- Separate policy server process via RESTful API
- Automatic video recording for 3 episodes per task

**Implementation**: `gr00t/eval/sim/wrapper/multistep_wrapper.py`

---

## 🐛 Known Limitations

### 1. High-Precision Placement Tasks

**Issue**: Tasks requiring very precise placement (e.g., "put wine bottle on top of cabinet") achieve only 75% success rate
**Root Cause**: Absolute positioning errors accumulate without closed-loop visual feedback
**Potential Solution**: Incorporate force-torque sensing or adaptive replanning

### 2. Destacking Operations

**Issue**: "Pick up black bowl on ramekin" (stacked objects) has 85% success rate
**Root Cause**: Occlusion and grasp stability on stacked objects
**Potential Solution**: Multi-view observation or explicit contact reasoning

### 3. Long-Horizon Task Degradation

**Issue**: LIBERO-10 (95.5% SR) performs worse than simpler suites
**Root Cause**: Error accumulation over extended task sequences
**Potential Solution**: Hierarchical planning or sub-goal decomposition

### 4. Training Variance

**Issue**: Success rates vary ±5-6% across training runs with same config
**Root Cause**: Non-deterministic image augmentations and dropout
**Mitigation**: Multiple training runs and checkpoint selection based on validation metrics

---

## ⚠️ Common Errors & Troubleshooting

### 1. Out of Memory (OOM) During Training

**Error**:
```
RuntimeError: CUDA out of memory
```

**Solution**:
```bash
# Reduce micro batch size in training script
--train_micro_batch_size_per_gpu 16  # Default: 25

# Or increase gradient accumulation steps
--gradient_accumulation_steps 12  # Default: 8
```

### 2. LIBERO Environment Setup Failure

**Error**:
```
ModuleNotFoundError: No module named 'robosuite'
```

**Solution**:
```bash
# Run LIBERO setup script (creates separate uv environment)
bash gr00t/eval/sim/LIBERO/setup_libero.sh

# Activate LIBERO environment for evaluation
source .venv-libero/bin/activate
```

### 3. Policy Server Connection Timeout

**Error**:
```
RuntimeError: Cannot connect to policy server at localhost:5555
```

**Solution**:
```bash
# Check if server is running
ps aux | grep run_gr00t_server.py

# Restart policy server
uv run python gr00t/eval/run_gr00t_server.py \
    --embodiment-tag LIBERO_PANDA \
    --model-path <CHECKPOINT_PATH> \
    --port 5555
```

### 4. Checkpoint Loading Failure

**Error**:
```
KeyError: 'model_state_dict'
```

**Solution**:
```bash
# Ensure using correct checkpoint format
# GR00T checkpoints are in directory format: checkpoint-20000/
# Point to directory, not individual .bin files
--model-path examples/LIBERO/checkpoints/libero_spatial_20260104_000836/checkpoint-20000
```

---

## 📚 Documentation Resources

### Technical Reports

- **[Evaluation Summary](examples/LIBERO/eval/EVALUATION_SUMMARY.md)** - Quick overview of results
- **[Mentor Presentation (Chinese)](examples/LIBERO/MENTOR_PRESENTATION_ZH.md)** - 15-min technical presentation
- **[Evaluation Framework Guide](examples/LIBERO/eval/README.md)** - Usage guide for evaluation system

### Original Project Resources

- **[NVIDIA Isaac GR00T GitHub](https://github.com/NVIDIA/Isaac-GR00T)** - Official repository
- **[GR00T N1.6 Research Blog](https://research.nvidia.com/labs/gear/gr00t-n1_6/)** - Model architecture and pretraining details
- **[GR00T N1.6 Paper](https://arxiv.org/abs/2503.14734)** - Technical paper
- **[LIBERO Benchmark](https://github.com/Lifelong-Robot-Learning/LIBERO)** - Task definitions and evaluation protocol

---

## 🔄 Reproducibility Notes

### Training Reproducibility

**Deterministic Settings:**
```python
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

**Expected Variance**: ±5-6% success rate across runs due to:
- Non-deterministic image augmentations (color jitter)
- Dropout during training
- Environment randomization during evaluation

**Recommendation**: Run multiple training trials and select best checkpoint based on validation metrics

### Dataset Requirements

**LIBERO Datasets (LeRobot v2 format):**
```bash
# Download from HuggingFace (automatic during first training run)
# Or manually download:
huggingface-cli download \
    lerobot/libero_spatial_no_noops_1.0.0_lerobot \
    --repo-type dataset \
    --local-dir examples/LIBERO/dataset/libero_spatial_no_noops_1.0.0_lerobot
```

**Dataset Sizes:**
- LIBERO Spatial: ~1000 episodes, ~50GB
- LIBERO Object: ~1000 episodes, ~50GB
- LIBERO Goal: ~1000 episodes, ~50GB
- LIBERO-10: ~1000 episodes, ~50GB

### Hardware Requirements

**Minimum Configuration:**
- GPU: 8x NVIDIA A100 (40GB) or equivalent
- RAM: 256GB system memory
- Storage: 500GB for datasets and checkpoints

**Tested Configurations:**
- 8x NVIDIA A100 (80GB): All suites trainable
- 8x NVIDIA A6000 (48GB): Requires reduced batch size

---

## 🙏 Acknowledgments

- **NVIDIA Isaac Lab Team** for the GR00T-N1.6 foundation model and codebase
- **LIBERO Team** (MIT) for the benchmark datasets and simulation environments
- **HuggingFace** for hosting models and datasets

---

## 📧 Contact

**Maintainer**: Tingjia Chen  
**Email**: chentingjia1209@163.com  
**HuggingFace**: [TJ-chen](https://huggingface.co/TJ-chen)  
**GitHub**: [tj-chen-1209](https://github.com/tj-chen-1209)

---

## 📄 License

This project builds upon NVIDIA Isaac GR00T, which is licensed under Apache License 2.0.

```
Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
Licensed under the Apache License, Version 2.0
```

See [LICENSE](LICENSE) file for details.

---

## 📌 Citation

If you use this work, please cite:

```bibtex
@misc{chen2026groot_libero,
  author = {Chen, Tingjia},
  title = {Fine-tuning GR00T-N1.6 on LIBERO Benchmark},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/tj-chen-1209/Libero_GR00T}
}

@inproceedings{gr00tn1_2025,
  title = {{GR00T} {N1}: An Open Foundation Model for Generalist Humanoid Robots},
  author = {NVIDIA and others},
  booktitle = {ArXiv Preprint},
  year = {2025},
  eprint = {2503.14734},
  archivePrefix = {arxiv}
}
```
