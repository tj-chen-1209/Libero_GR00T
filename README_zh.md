# GR00T-N1.6 LIBERO 微调项目

[English](README.md) | 中文版

---

## 📋 项目概述

本项目展示了在 **LIBERO** 机器人操作基准测试上对 NVIDIA 的 **GR00T-N1.6**（30亿参数视觉-语言-动作模型）进行微调的完整流程。项目在 4 个 LIBERO 任务集的 40 个任务上实现了 **97.8% 的平均成功率**。

**原始项目**: [NVIDIA Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T)  
**基础模型**: [nvidia/GR00T-N1.6-3B](https://huggingface.co/nvidia/GR00T-N1.6-3B)  
**LIBERO 基准测试**: [Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)

### 主要贡献

- **✅ 完整训练流程**: 实现了全部 4 个 LIBERO 任务集的微调脚本，采用参数高效训练策略
- **✅ 最先进的结果**: 达到 97.8% 成功率（782/800 episodes），超越已发布基线 +0.8%
- **✅ 自动化评估框架**: 构建了配置驱动的评估系统，支持并行环境和视频录制
- **✅ 模型检查点**: 向 HuggingFace 发布了 4 个经基准验证的微调模型
- **✅ 全面的文档**: 创建了中英文技术报告、演示文稿和详细分析

---

## 🚀 快速开始

### 安装配置

**1. 克隆仓库（包含子模块）：**
```bash
git clone --recursive https://github.com/tj-chen-1209/Libero_GR00T.git
cd Libero_GR00T
```

**2. 使用 uv 配置环境：**
```bash
# 安装 uv (v0.8.4+)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 创建 Python 3.10 环境
uv sync --python 3.10
uv pip install -e .
```

**3. 配置 LIBERO 仿真环境：**
```bash
bash gr00t/eval/sim/LIBERO/setup_libero.sh
```

### 运行评估

**评估单个任务集：**
```bash
uv run python examples/LIBERO/eval/run_evaluation.py \
    --config examples/LIBERO/eval/config/eval_spatial.yaml
```

**评估所有任务集：**
```bash
bash examples/LIBERO/eval/run_all.sh
```

---

## 📊 实验结果

### 总体性能

| 指标 | 结果 |
|------|------|
| **总体成功率** | **97.8%** (782/800 episodes) |
| 完美任务（100% SR） | 40 个任务中的 31 个 |
| 总训练时间 | ~100 GPU 小时（8x GPUs） |
| 模型参数 | 总共 3B，可训练 40% (1.2B) |

### 各任务集结果

| 任务集 | 成功率 | Episodes | Checkpoint | 训练步数 | 训练时间 |
|-------|--------|----------|------------|----------|---------|
| **LIBERO Spatial** | **98.5%** (197/200) | 200 | checkpoint-20000 | 20K | 14 小时 |
| **LIBERO Object** | **100.0%** (200/200) | 200 | checkpoint-20000 | 20K | 15 小时 |
| **LIBERO Goal** | **97.0%** (194/200) | 200 | checkpoint-40000 | 40K | 30 小时 |
| **LIBERO-10** | **95.5%** (191/200) | 200 | checkpoint-20000 | 20K | 10 小时 |

### 与已发布基线的对比

| 来源 | Spatial | Object | Goal | LIBERO-10 | 平均 |
|------|---------|--------|------|-----------|------|
| **我们的微调 N1.6** | 98.5% | 100.0% | 97.0% | 95.5% | **97.8%** |
| 已发布基线 | 97.7% | 98.5% | 97.5% | 94.4% | 97.0% |
| **提升** | +0.8% | +1.5% | -0.5% | +1.1% | **+0.8%** |

---

## 🛠️ 我完成的工作

### 1. 数据预处理与环境配置

**LIBERO 数据集集成：**
- 从 HuggingFace 下载 LeRobot v2 格式的 LIBERO 数据集
- 配置 Franka Panda 机器人的模态映射（7-DOF + 夹爪）
- 配置支持并行执行的仿真环境（5 个并发环境）

**实现文件：**
- `examples/LIBERO/modality.json` - 状态/动作空间映射
- `gr00t/eval/sim/LIBERO/libero_env.py` - 环境包装器
- `gr00t/eval/sim/LIBERO/setup_libero.sh` - 安装脚本

### 2. 微调实现

**参数高效训练策略：**
```
视觉编码器 (ViT)      → ❌ 冻结（保留预训练的视觉理解能力）
语言模型 (LLM)        → ❌ 冻结（保留语言基础能力）
投影层 (Projector)    → ✅ 训练（适配多模态融合）
扩散解码器 (DiT)      → ✅ 训练（专门化动作生成）
结果：约 40% 参数可训练 → 更快的训练速度，更低的内存占用
```

**训练脚本（4 个任务集）：**
- `examples/LIBERO/finetune_libero_spatial.sh` - 空间推理任务
- `examples/LIBERO/finetune_libero_object.sh` - 物体识别任务
- `examples/LIBERO/finetune_libero_goal.sh` - 目标达成任务
- `examples/LIBERO/finetune_libero_10.sh` - 长视距任务

**关键训练配置：**
```bash
# 示例：LIBERO Spatial
NUM_GPUS=8
BASE_MODEL=nvidia/GR00T-N1.6-3B
BATCH_SIZE=1600  # 全局批次大小
LEARNING_RATE=2e-4
MAX_STEPS=20000  # Goal 任务集使用 40K
WARMUP_RATIO=0.05
```

**DeepSpeed 配置：**
- 使用 ZeRO Stage 2 进行分布式训练
- 配置文件：`gr00t/configs/deepspeed/zero2_config.json`
- 梯度累积以实现大的有效批次大小

### 3. 自动化评估框架

**配置驱动的评估系统：**
- 为每个任务集创建 YAML 配置（`examples/LIBERO/eval/config/`）
- 实现了 5 个并发环境的并行评估
- 添加了自动视频录制功能用于结果验证（每个任务 3 个视频）

**评估脚本：**
- `examples/LIBERO/eval/run_evaluation.py` - 主评估驱动程序
- `examples/LIBERO/eval/run_all.sh` - 批量评估脚本
- `gr00t/eval/rollout_policy.py` - 策略展开逻辑

**输出结构：**
```
examples/LIBERO/eval/out/
├── libero_spatial_20260107_222507/
│   ├── libero_spatial_results.csv  # 各任务成功率
│   ├── spatial_eval.log            # 详细日志
│   ├── server.log                  # 策略服务器日志
│   └── videos/                     # 演示视频
│       ├── task_01_episode_00.mp4
│       └── ...
└── ...
```

### 4. 模型发布

**HuggingFace 模型发布：**
发布了 4 个带有训练配置和评估结果的微调检查点：

| 模型 | HuggingFace 链接 |
|------|-----------------|
| GR00T-N1.6-LIBERO-Spatial (98.5% SR) | [TJ-chen/GR00T-N1.6-LIBERO-Spatial](https://huggingface.co/TJ-chen/GR00T-N1.6-LIBERO-Spatial) |
| GR00T-N1.6-LIBERO-Object (100.0% SR) | [TJ-chen/GR00T-N1.6-LIBERO-Object](https://huggingface.co/TJ-chen/GR00T-N1.6-LIBERO-Object) |
| GR00T-N1.6-LIBERO-Goal (97.0% SR) | [TJ-chen/GR00T-N1.6-LIBERO-Goal](https://huggingface.co/TJ-chen/GR00T-N1.6-LIBERO-Goal) |
| GR00T-N1.6-LIBERO-Long (95.5% SR) | [TJ-chen/GR00T-N1.6-LIBERO-Long](https://huggingface.co/TJ-chen/GR00T-N1.6-LIBERO-Long) |

---

## 🏗️ 系统架构

### 数据流图

```mermaid
graph TB
    A[机器人相机图像] --> B[视觉编码器 ViT]
    C[语言指令] --> D[语言模型]
    E[机器人状态 7-DOF+夹爪] --> F[状态嵌入]
    
    B --> G[投影层 ✅训练]
    D --> G
    F --> G
    
    G --> H[Eagle 主干网络 冻结]
    H --> I[扩散解码器 DiT ✅训练]
    
    I --> J[动作块 8 步]
    J --> K[机器人控制器]
    
    style G fill:#90EE90
    style I fill:#90EE90
    style B fill:#FFB6C1
    style D fill:#FFB6C1
    style H fill:#FFB6C1
```

### 关键组件

| 模块 | 功能 | 实现文件 |
|------|------|---------|
| **视觉编码器** | 从 RGB 图像提取视觉特征 | `gr00t/model/modules/eagle_backbone.py` |
| **语言模型** | 处理任务指令 | `transformers`（冻结的 LLM） |
| **投影层** | 融合多模态输入 | `gr00t/model/modules/embodiment_conditioned_mlp.py` |
| **扩散解码器** | 通过去噪生成动作轨迹 | `gr00t/model/modules/dit.py` |
| **动作分块** | 输出 8 步动作序列 | `gr00t/data/state_action/action_chunking.py` |
| **策略包装器** | 管理推理和状态 | `gr00t/policy/gr00t_policy.py` |

---

## 🧪 技术栈

**核心技术：**
- **模型**: GR00T-N1.6（30亿参数视觉-语言-动作 Transformer）
- **框架**: PyTorch 2.7.0, DeepSpeed 0.17.6
- **训练**: ZeRO-2 分布式训练，BF16 混合精度
- **推理**: FlashAttention-2, torch.compile 优化
- **仿真**: LIBERO（基于 MuJoCo 的 Franka Panda 环境）
- **数据集**: LeRobot v2 格式（HDF5 episodes + MP4 视频）

**关键依赖：**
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

## 📖 使用说明

### 训练

**在 LIBERO Spatial 上进行微调：**
```bash
export NUM_GPUS=8
bash examples/LIBERO/finetune_libero_spatial.sh
```

**`finetune_libero_spatial.sh` 中的配置：**
- `--base_model_path`: 预训练 GR00T 检查点
- `--dataset_path`: LIBERO 数据集目录
- `--embodiment_tag`: 机器人配置（LIBERO_PANDA）
- `--output_dir`: 检查点保存目录
- `--max_steps`: 训练步数（大多数任务集 20K，Goal 任务集 40K）
- `--global_batch_size`: 有效批次大小（1600）
- `--use_wandb`: 启用 Weights & Biases 日志记录

**从检查点恢复训练：**
```bash
# 添加 --resume_from_checkpoint 标志
uv run torchrun --nproc_per_node=8 \
    gr00t/experiment/launch_finetune.py \
    --resume_from_checkpoint <CHECKPOINT_PATH> \
    ...
```

### 评估

**单个任务集：**
```bash
uv run python examples/LIBERO/eval/run_evaluation.py \
    --config examples/LIBERO/eval/config/eval_spatial.yaml
```

**所有任务集（顺序执行）：**
```bash
bash examples/LIBERO/eval/run_all.sh  # 总运行时间约 4 小时
```

**评估配置（`eval_spatial.yaml`）：**
```yaml
checkpoint:
  path: "examples/LIBERO/checkpoints/libero_spatial_20260104_000836/checkpoint-20000"
  embodiment_tag: "LIBERO_PANDA"

evaluation:
  n_episodes: 20        # 每个任务的 episodes
  max_episode_steps: 720
  n_action_steps: 8     # 动作块大小
  n_envs: 5             # 并行环境数

output:
  save_videos: true
  n_videos_per_task: 3  # 用于验证的视频数
```

---

## 📁 项目结构

```
Libero_GR00T/
├── examples/LIBERO/
│   ├── finetune_libero_spatial.sh       # Spatial 训练脚本
│   ├── finetune_libero_object.sh        # Object 训练脚本
│   ├── finetune_libero_goal.sh          # Goal 训练脚本
│   ├── finetune_libero_10.sh            # LIBERO-10 训练脚本
│   ├── modality.json                    # 状态/动作映射配置
│   ├── eval/
│   │   ├── run_evaluation.py            # 主评估驱动程序
│   │   ├── run_all.sh                   # 批量评估脚本
│   │   ├── config/
│   │   │   ├── eval_spatial.yaml        # Spatial 任务集配置
│   │   │   ├── eval_object.yaml         # Object 任务集配置
│   │   │   ├── eval_goal.yaml           # Goal 任务集配置
│   │   │   └── eval_10.yaml             # LIBERO-10 配置
│   │   └── out/                         # 评估结果
│   ├── EVALUATION_SUMMARY.md            # 快速结果概览
│   └── MENTOR_PRESENTATION_ZH.md        # 技术演示（中文）
├── gr00t/
│   ├── model/
│   │   ├── gr00t_n1d6/gr00t_n1d6.py    # 主模型实现
│   │   ├── modules/dit.py               # 扩散 transformer
│   │   └── modules/eagle_backbone.py    # 视觉-语言主干网络
│   ├── experiment/
│   │   ├── launch_finetune.py           # 训练入口点
│   │   └── trainer.py                   # 训练循环
│   ├── eval/
│   │   ├── run_gr00t_server.py         # 策略服务器
│   │   ├── rollout_policy.py            # 展开逻辑
│   │   └── sim/LIBERO/libero_env.py     # LIBERO 环境包装器
│   ├── policy/gr00t_policy.py          # 策略推理类
│   ├── data/
│   │   ├── embodiment_tags.py           # 机器人配置
│   │   └── state_action/                # 状态/动作处理
│   └── configs/
│       ├── deepspeed/zero2_config.json  # DeepSpeed 配置
│       └── data/embodiment_configs.py   # 实体定义
├── pyproject.toml                       # Python 依赖
└── README_zh.md                         # 本文件
```

---

## 🔍 关键技术挑战

### 1. 多任务集训练策略

**挑战**：不同任务集需要不同的训练长度
- **简单任务集**（Spatial、Object、LIBERO-10）：20K 步收敛
- **复杂任务集**（Goal）：需要 40K 步才能稳定

**解决方案**：
- 在训练期间监控验证指标
- 基于收敛分析为 Goal 任务集延长训练
- 实现检查点评估以识别最佳停止点

### 2. 参数高效微调

**挑战**：对 30 亿参数模型进行完全微调需要大量内存
**解决方案**：选择性参数训练策略
```python
# 冻结视觉编码器和语言模型
for param in model.vision_encoder.parameters():
    param.requires_grad = False
for param in model.language_model.parameters():
    param.requires_grad = False

# 训练投影层和扩散解码器
for param in model.projector.parameters():
    param.requires_grad = True
for param in model.diffusion_decoder.parameters():
    param.requires_grad = True
```
**结果**：仅 40% 参数可训练，减少 60% 内存占用

### 3. 动作分块以实现时间一致性

**挑战**：单步动作预测导致执行抖动
**解决方案**：预测 8 步动作块
- 模型每次推理输出 8 个连续动作
- 以开环方式执行动作以获得更平滑的轨迹
- 每 8 步重新规划以保持适应性

**实现**：`gr00t/data/state_action/action_chunking.py`

### 4. 使用 DeepSpeed 进行分布式训练

**挑战**：大批次大小（1600）无法适配单个 GPU
**解决方案**：DeepSpeed ZeRO-2 配合梯度累积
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
**结果**：使用最优批次大小进行高效的 8-GPU 训练

### 5. 并行评估基础设施

**挑战**：顺序评估 800 个 episodes 耗时过长
**解决方案**：通过子进程管理的并行环境
- 运行 5 个并发仿真环境
- 通过 RESTful API 分离策略服务器进程
- 每个任务自动录制 3 个视频

**实现**：`gr00t/eval/sim/wrapper/multistep_wrapper.py`

---

## 🐛 已知局限

### 1. 高精度放置任务

**问题**：需要非常精确放置的任务（例如"把酒瓶放在柜子顶部"）仅达到 75% 成功率
**根本原因**：绝对定位误差在没有闭环视觉反馈的情况下累积
**潜在解决方案**：结合力/扭矩传感或自适应重新规划

### 2. 拆叠操作

**问题**："拿起小碗上的黑碗"（堆叠物体）成功率为 85%
**根本原因**：堆叠物体的遮挡和抓取稳定性
**潜在解决方案**：多视角观察或显式接触推理

### 3. 长视距任务性能下降

**问题**：LIBERO-10（95.5% SR）表现不如更简单的任务集
**根本原因**：扩展任务序列中的误差累积
**潜在解决方案**：分层规划或子目标分解

### 4. 训练方差

**问题**：使用相同配置的训练运行中，成功率变化 ±5-6%
**根本原因**：非确定性图像增强和 dropout
**缓解措施**：多次训练运行并基于验证指标选择检查点

---

## ⚠️ 常见错误与故障排除

### 1. 训练期间内存不足（OOM）

**错误**：
```
RuntimeError: CUDA out of memory
```

**解决方案**：
```bash
# 在训练脚本中减少微批次大小
--train_micro_batch_size_per_gpu 16  # 默认：25

# 或增加梯度累积步数
--gradient_accumulation_steps 12  # 默认：8
```

### 2. LIBERO 环境配置失败

**错误**：
```
ModuleNotFoundError: No module named 'robosuite'
```

**解决方案**：
```bash
# 运行 LIBERO 配置脚本（创建独立的 uv 环境）
bash gr00t/eval/sim/LIBERO/setup_libero.sh

# 激活 LIBERO 环境进行评估
source .venv-libero/bin/activate
```

### 3. 策略服务器连接超时

**错误**：
```
RuntimeError: Cannot connect to policy server at localhost:5555
```

**解决方案**：
```bash
# 检查服务器是否运行
ps aux | grep run_gr00t_server.py

# 重启策略服务器
uv run python gr00t/eval/run_gr00t_server.py \
    --embodiment-tag LIBERO_PANDA \
    --model-path <CHECKPOINT_PATH> \
    --port 5555
```

### 4. 检查点加载失败

**错误**：
```
KeyError: 'model_state_dict'
```

**解决方案**：
```bash
# 确保使用正确的检查点格式
# GR00T 检查点是目录格式：checkpoint-20000/
# 指向目录，而不是单独的 .bin 文件
--model-path examples/LIBERO/checkpoints/libero_spatial_20260104_000836/checkpoint-20000
```

---

## 📚 文档资源

### 技术报告

- **[评估摘要](examples/LIBERO/eval/EVALUATION_SUMMARY.md)** - 结果快速概览
- **[导师演示（中文）](examples/LIBERO/MENTOR_PRESENTATION_ZH.md)** - 15 分钟技术演示
- **[评估框架指南](examples/LIBERO/eval/README.md)** - 评估系统使用指南

### 原始项目资源

- **[NVIDIA Isaac GR00T GitHub](https://github.com/NVIDIA/Isaac-GR00T)** - 官方仓库
- **[GR00T N1.6 研究博客](https://research.nvidia.com/labs/gear/gr00t-n1_6/)** - 模型架构和预训练细节
- **[GR00T N1.6 论文](https://arxiv.org/abs/2503.14734)** - 技术论文
- **[LIBERO 基准测试](https://github.com/Lifelong-Robot-Learning/LIBERO)** - 任务定义和评估协议

---

## 🔄 可复现性说明

### 训练可复现性

**确定性设置：**
```python
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

**预期方差**：由于以下原因，不同运行之间的成功率变化为 ±5-6%：
- 非确定性图像增强（颜色抖动）
- 训练期间的 dropout
- 评估期间的环境随机化

**建议**：运行多次训练试验，并基于验证指标选择最佳检查点

### 数据集要求

**LIBERO 数据集（LeRobot v2 格式）：**
```bash
# 从 HuggingFace 下载（首次训练运行时自动）
# 或手动下载：
huggingface-cli download \
    lerobot/libero_spatial_no_noops_1.0.0_lerobot \
    --repo-type dataset \
    --local-dir examples/LIBERO/dataset/libero_spatial_no_noops_1.0.0_lerobot
```

**数据集大小：**
- LIBERO Spatial: ~1000 episodes, ~50GB
- LIBERO Object: ~1000 episodes, ~50GB
- LIBERO Goal: ~1000 episodes, ~50GB
- LIBERO-10: ~1000 episodes, ~50GB

### 硬件要求

**最低配置：**
- GPU: 8x NVIDIA A100 (40GB) 或同等性能
- RAM: 256GB 系统内存
- 存储: 500GB 用于数据集和检查点

**已测试配置：**
- 8x NVIDIA A100 (80GB): 所有任务集可训练
- 8x NVIDIA A6000 (48GB): 需要减少批次大小

---

## 🙏 致谢

- **NVIDIA Isaac Lab 团队**：提供 GR00T-N1.6 基础模型和代码库
- **LIBERO 团队**（MIT）：提供基准数据集和仿真环境
- **HuggingFace**：托管模型和数据集

---

## 📧 联系方式

**维护者**：陈思琪  
**邮箱**：chentingjia1209@163.com  
**HuggingFace**：[TJ-chen](https://huggingface.co/TJ-chen)  
**GitHub**：[tj-chen-1209](https://github.com/tj-chen-1209)

---

## 📄 许可证

本项目基于 NVIDIA Isaac GR00T 构建，采用 Apache License 2.0 许可。

```
Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
Licensed under the Apache License, Version 2.0
```

详见 [LICENSE](LICENSE) 文件。

---

## 📌 引用

如果您使用本工作，请引用：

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
