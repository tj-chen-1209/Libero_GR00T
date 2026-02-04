# GR00T LIBERO 项目部署指南

本指南提供完整的环境配置、GitHub推送和Hugging Face模型上传流程。

---

## 📋 目录

1. [环境配置 (Docker)](#1-环境配置-docker)
2. [推送代码到GitHub](#2-推送代码到github)
3. [上传模型到Hugging Face](#3-上传模型到hugging-face)
4. [快速复现指南](#4-快速复现指南)

---

## 1. 环境配置 (Docker)

### 1.1 系统要求

- **操作系统**: Ubuntu 20.04+ / Linux
- **Docker**: 20.10+
- **NVIDIA GPU**: 支持CUDA 12.0+
- **NVIDIA Container Toolkit**: 已安装
- **磁盘空间**: 至少50GB可用空间

### 1.2 Docker环境构建

#### 安装Docker和NVIDIA Container Toolkit

```bash
# 安装Docker (如果未安装)
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# 安装NVIDIA Container Toolkit
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
    sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker

# 验证GPU访问
docker run --rm --gpus all nvidia/cuda:12.0.0-base-ubuntu22.04 nvidia-smi
```

#### 构建GR00T Docker镜像

```bash
cd /home/zhukefei/chensiqi/Libero_GR00T/docker
sudo bash build.sh
```

**构建内容**:
- 基础镜像: `nvcr.io/nvidia/pytorch:25.04-py3`
- Python 3.10
- PyTorch 2.7.0 + CUDA 12.4
- flash-attn 2.7.4
- 所有GR00T依赖 (见 `pyproject.toml`)

### 1.3 运行容器

#### 交互式开发模式 (推荐)

```bash
# 从docker目录运行，挂载本地代码
cd /home/zhukefei/chensiqi/Libero_GR00T/docker
sudo docker run -it --rm \
    --gpus all \
    --shm-size=32g \
    --network host \
    --ipc=host \
    -v $(pwd)/..:/workspace/gr00t \
    -v /share_data/chensiqi:/share_data/chensiqi \
    -e HF_HOME=/share_data/chensiqi/.cache/huggingface \
    -e WANDB_API_KEY="${WANDB_API_KEY}" \
    gr00t-dev /bin/bash
```

#### 训练模式

```bash
# 训练LIBERO Spatial
sudo bash docker/run_training.sh spatial

# 训练其他套件
sudo bash docker/run_training.sh goal
sudo bash docker/run_training.sh object
sudo bash docker/run_training.sh 10
```

### 1.4 核心依赖版本

| 包名 | 版本 | 用途 |
|------|------|------|
| Python | 3.10.* | 运行环境 |
| torch | 2.7.0 | 深度学习框架 |
| transformers | 4.51.3 | VLM基础 |
| diffusers | 0.35.1 | 扩散模型 |
| flash-attn | 2.7.4.post1 | 高效注意力 |
| deepspeed | 0.17.6 | 分布式训练 |
| wandb | 0.23.0 | 实验追踪 |
| peft | 0.17.1 | 参数高效微调 |

完整依赖见 [`pyproject.toml`](pyproject.toml)

---

## 2. 推送代码到GitHub

### 2.1 清理Git缓存 (解决git status卡住)

```bash
cd /home/zhukefei/chensiqi/Libero_GR00T

# 清理git缓存中的大文件
git rm -r --cached nvidia/ 2>/dev/null || true
git rm -r --cached .venv/ 2>/dev/null || true
git rm -r --cached wandb/ 2>/dev/null || true
git rm -r --cached gr00t/eval/sim/LIBERO/libero_uv/.venv/ 2>/dev/null || true
git rm -r --cached examples/LIBERO/libero_*_no_noops_*_lerobot/ 2>/dev/null || true

# 确保.gitignore生效
git add .gitignore
git status --short  # 使用--short避免卡住
```

### 2.2 提交并推送代码

```bash
# 添加修改的代码文件
git add gr00t/ examples/ scripts/ getting_started/
git add README.md CONTRIBUTING.md pyproject.toml
git add docker/ .github/

# 提交
git commit -m "Add LIBERO benchmark implementation with 97.8% success rate

- Fine-tuned GR00T-N1.6 on 4 LIBERO task suites (40 tasks)
- Achieved 97.8% overall success rate (782/800 episodes)
- LIBERO Object: 100.0%, Spatial: 98.5%, Goal: 97.0%, LIBERO-10: 95.5%
- Added automated evaluation framework
- Included technical reports and documentation"

# 推送到你的GitHub仓库
git push origin main
```

### 2.3 更新远程仓库配置 (如需要)

```bash
# 查看当前远程仓库
git remote -v

# 如果需要更换为自己的GitHub仓库
git remote set-url origin https://github.com/YOUR_USERNAME/Libero_GR00T.git

# 或者添加新的远程仓库
git remote add my-repo https://github.com/YOUR_USERNAME/Libero_GR00T.git
git push my-repo main
```

---

## 3. 上传模型到Hugging Face

### 3.1 准备Hugging Face账号

```bash
# 安装huggingface_hub (已包含在依赖中)
uv pip install huggingface_hub

# 登录Hugging Face
huggingface-cli login
# 输入你的HF token (从 https://huggingface.co/settings/tokens 获取)
```

### 3.2 上传训练好的模型

#### 方法1: 使用huggingface-cli (推荐)

```bash
# 找到你的checkpoint目录
CHECKPOINT_DIR="outputs/train/YYYY-MM-DD/HH-MM-SS_libero_*/checkpoints/XXXXX/pretrained_model"

# 上传到Hugging Face
huggingface-cli upload YOUR_USERNAME/GR00T-N1.6-LIBERO-Spatial $CHECKPOINT_DIR \
    --repo-type model \
    --commit-message "Add GR00T-N1.6 fine-tuned on LIBERO Spatial (98.5% SR)"
```

#### 方法2: 使用Python脚本

创建上传脚本 `scripts/upload_to_hf.py`:

```python
#!/usr/bin/env python3
"""
Upload GR00T checkpoint to Hugging Face Hub
Usage: uv run python scripts/upload_to_hf.py --checkpoint-path <PATH> --repo-id <REPO_ID>
"""
import argparse
from pathlib import Path
from huggingface_hub import HfApi, create_repo

def upload_model(checkpoint_path: str, repo_id: str, private: bool = False):
    """Upload model checkpoint to HuggingFace Hub"""
    api = HfApi()
    
    # Create repository
    print(f"Creating/updating repository: {repo_id}")
    create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    
    # Find pretrained_model directory
    checkpoint_path = Path(checkpoint_path)
    if (checkpoint_path / "pretrained_model").exists():
        upload_path = checkpoint_path / "pretrained_model"
    else:
        upload_path = checkpoint_path
    
    print(f"Uploading from: {upload_path}")
    
    # Upload folder
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(upload_path),
        commit_message="Upload GR00T-N1.6 fine-tuned checkpoint",
        allow_patterns=["*.safetensors", "*.json", "*.yaml", "*.md"],
        ignore_patterns=["*.tmp", "*.log", "*.pyc"],
    )
    
    print(f"✅ Model uploaded successfully!")
    print(f"🔗 View at: https://huggingface.co/{repo_id}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-path", type=str, required=True,
                       help="Path to checkpoint directory")
    parser.add_argument("--repo-id", type=str, required=True,
                       help="HuggingFace repo ID (username/repo-name)")
    parser.add_argument("--private", action="store_true",
                       help="Make repository private")
    args = parser.parse_args()
    
    upload_model(args.checkpoint_path, args.repo_id, args.private)
```

使用脚本:

```bash
chmod +x scripts/upload_to_hf.py

# 上传LIBERO Spatial模型
uv run python scripts/upload_to_hf.py \
    --checkpoint-path outputs/train/.../checkpoints/XXXXX \
    --repo-id YOUR_USERNAME/GR00T-N1.6-LIBERO-Spatial
```

### 3.3 上传所有4个LIBERO套件的模型

```bash
#!/bin/bash
# 批量上传所有LIBERO模型

HF_USERNAME="YOUR_USERNAME"

# LIBERO Spatial (98.5% SR)
uv run python scripts/upload_to_hf.py \
    --checkpoint-path outputs/train/.../libero_spatial/.../checkpoints/XXXXX \
    --repo-id $HF_USERNAME/GR00T-N1.6-LIBERO-Spatial

# LIBERO Object (100% SR)
uv run python scripts/upload_to_hf.py \
    --checkpoint-path outputs/train/.../libero_object/.../checkpoints/XXXXX \
    --repo-id $HF_USERNAME/GR00T-N1.6-LIBERO-Object

# LIBERO Goal (97.0% SR)
uv run python scripts/upload_to_hf.py \
    --checkpoint-path outputs/train/.../libero_goal/.../checkpoints/XXXXX \
    --repo-id $HF_USERNAME/GR00T-N1.6-LIBERO-Goal

# LIBERO-10 (95.5% SR)
uv run python scripts/upload_to_hf.py \
    --checkpoint-path outputs/train/.../libero_10/.../checkpoints/XXXXX \
    --repo-id $HF_USERNAME/GR00T-N1.6-LIBERO-10

echo "✅ All models uploaded!"
```

### 3.4 创建Model Card

在HuggingFace仓库中添加 `README.md` (会自动显示为Model Card):

```markdown
---
license: apache-2.0
tags:
- robotics
- vision-language-action
- gr00t
- libero
library_name: gr00t
---

# GR00T-N1.6 Fine-tuned on LIBERO Spatial

Fine-tuned from [nvidia/GR00T-N1.6-3B](https://huggingface.co/nvidia/GR00T-N1.6-3B) on LIBERO Spatial benchmark.

## Performance

- **Success Rate**: 98.5% (197/200 episodes)
- **Training Time**: ~10 hours on 8x H100 GPUs
- **Parameters Trained**: 40% (projector + diffusion decoder)

## Usage

```python
from gr00t.policy.policy import Gr00tPolicy

policy = Gr00tPolicy.from_pretrained(
    "YOUR_USERNAME/GR00T-N1.6-LIBERO-Spatial",
    device="cuda:0"
)
```

See [evaluation guide](https://github.com/YOUR_USERNAME/Libero_GR00T/tree/main/examples/LIBERO) for details.
```

---

## 4. 快速复现指南

### 4.1 从零开始复现

```bash
# 1. 克隆仓库
git clone https://github.com/YOUR_USERNAME/Libero_GR00T.git
cd Libero_GR00T

# 2. 构建Docker环境
cd docker
sudo bash build.sh

# 3. 下载基础模型和数据集
# (在容器内运行)
sudo docker run -it --rm --gpus all \
    -v $(pwd)/..:/workspace/gr00t \
    -v /share_data:/share_data \
    gr00t-dev /bin/bash

# 容器内:
cd /workspace/gr00t
uv run python scripts/download_base_model.py  # 下载GR00T-N1.6-3B
bash examples/LIBERO/scripts/download_libero_datasets.sh  # 下载LIBERO数据集

# 4. 训练模型
exit  # 退出容器
sudo bash docker/run_training.sh spatial  # 训练Spatial套件

# 5. 评估模型
# 见 examples/LIBERO/README.md
```

### 4.2 使用已训练模型

```bash
# 下载已训练模型
huggingface-cli download YOUR_USERNAME/GR00T-N1.6-LIBERO-Spatial \
    --local-dir ./models/libero_spatial

# 运行评估
uv run python examples/LIBERO/eval/run_evaluation.py \
    --config examples/LIBERO/eval/config/eval_spatial.yaml \
    --model-path ./models/libero_spatial
```

---

## 📊 实验结果总结

| 任务套件 | 成功率 | 任务数 | 完美任务数 (100% SR) |
|---------|-------|-------|---------------------|
| LIBERO Object | **100.0%** | 10 | 10/10 |
| LIBERO Spatial | **98.5%** | 10 | 8/10 |
| LIBERO Goal | **97.0%** | 10 | 7/10 |
| LIBERO-10 | **95.5%** | 10 | 6/10 |
| **Overall** | **97.8%** | **40** | **31/40** |

详见: [EVALUATION_REPORT.md](examples/LIBERO/EVALUATION_REPORT.md)

---

## 🛠️ 故障排除

### Git status 卡住

```bash
# 使用--short参数
git status --short

# 或清理缓存
git rm -r --cached nvidia/ .venv/
git add .gitignore
```

### Docker GPU不可用

```bash
# 检查NVIDIA Container Toolkit
nvidia-container-toolkit --version

# 重启Docker
sudo systemctl restart docker

# 测试GPU
docker run --rm --gpus all nvidia/cuda:12.0.0-base-ubuntu22.04 nvidia-smi
```

### 训练OOM

```bash
# 减小batch size
# 修改 examples/LIBERO/finetune_libero_*.sh 中的:
# --global-batch-size 32  -> 16
```

---

## 📚 相关文档

- [README.md](README.md) - 项目总览
- [LIBERO实验报告](examples/LIBERO/EVALUATION_REPORT.md)
- [技术报告](examples/LIBERO/GROOT_LIBERO_TECHNICAL_REPORT.md)
- [Docker设置](docker/README.md)
- [微调指南](getting_started/finetune_new_embodiment.md)

---

## 📧 联系方式

如有问题，请在GitHub提交Issue或联系维护者。

---

**License**: Apache 2.0  
**Citation**: 见主README的Citation部分

