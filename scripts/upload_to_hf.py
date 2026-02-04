#!/usr/bin/env python3
"""
Upload GR00T checkpoint to Hugging Face Hub

Usage:
    uv run python scripts/upload_to_hf.py \
        --checkpoint-path outputs/train/.../checkpoints/XXXXX \
        --repo-id YOUR_USERNAME/GR00T-N1.6-LIBERO-Spatial \
        [--private]

Requirements:
    - huggingface_hub installed
    - HF token configured (run: huggingface-cli login)
"""

import argparse
from pathlib import Path
from huggingface_hub import HfApi, create_repo
import json
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def find_pretrained_model_dir(checkpoint_path: Path) -> Path:
    """Find the pretrained_model directory in checkpoint path"""
    # Check if checkpoint_path itself is pretrained_model
    if checkpoint_path.name == "pretrained_model":
        return checkpoint_path
    
    # Check if pretrained_model exists as subdirectory
    pretrained_dir = checkpoint_path / "pretrained_model"
    if pretrained_dir.exists():
        return pretrained_dir
    
    # Otherwise use checkpoint_path directly
    return checkpoint_path


def validate_checkpoint(checkpoint_path: Path) -> bool:
    """Validate that checkpoint contains required files"""
    required_files = ["config.json"]
    
    missing_files = []
    for file in required_files:
        if not (checkpoint_path / file).exists():
            missing_files.append(file)
    
    if missing_files:
        logger.warning(f"Missing files in checkpoint: {missing_files}")
        return False
    
    # Check for model weights (either .safetensors or .bin)
    has_weights = (
        list(checkpoint_path.glob("*.safetensors")) or 
        list(checkpoint_path.glob("*.bin")) or
        list(checkpoint_path.glob("*.pth"))
    )
    
    if not has_weights:
        logger.warning("No model weight files found (.safetensors, .bin, or .pth)")
        return False
    
    return True


def create_model_card(repo_id: str, checkpoint_path: Path, task_info: str = None) -> str:
    """Generate a basic model card"""
    model_name = repo_id.split("/")[-1]
    
    card = f"""---
license: apache-2.0
tags:
- robotics
- vision-language-action
- gr00t
- libero
library_name: gr00t
---

# {model_name}

Fine-tuned from [nvidia/GR00T-N1.6-3B](https://huggingface.co/nvidia/GR00T-N1.6-3B).

"""
    
    if task_info:
        card += f"""## Task Information

{task_info}

"""
    
    card += """## Usage

```python
from gr00t.policy.policy import Gr00tPolicy

policy = Gr00tPolicy.from_pretrained(
    "{repo_id}",
    device="cuda:0"
)

# Run inference
action, info = policy.get_action(observation)
```

## Training Configuration

See `train_config.json` for full training details.

## Citation

```bibtex
@inproceedings{{gr00tn1_2025,
  title={{GR00T N1: An Open Foundation Model for Generalist Humanoid Robots}},
  author={{NVIDIA}},
  booktitle={{ArXiv Preprint}},
  year={{2025}},
}}
```

## License

Apache 2.0 - See [LICENSE](https://github.com/NVIDIA/Isaac-GR00T/blob/main/LICENSE)
""".format(repo_id=repo_id)
    
    return card


def upload_model(
    checkpoint_path: str, 
    repo_id: str, 
    private: bool = False,
    task_info: str = None,
    commit_message: str = None
):
    """Upload model checkpoint to HuggingFace Hub"""
    
    checkpoint_path = Path(checkpoint_path).resolve()
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint_path}")
    
    # Find pretrained_model directory
    upload_path = find_pretrained_model_dir(checkpoint_path)
    logger.info(f"Using checkpoint directory: {upload_path}")
    
    # Validate checkpoint
    if not validate_checkpoint(upload_path):
        logger.warning("Checkpoint validation failed, but continuing...")
    
    # Initialize HF API
    api = HfApi()
    
    # Create repository
    logger.info(f"Creating/updating repository: {repo_id}")
    try:
        repo_url = create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
        logger.info(f"Repository URL: {repo_url}")
    except Exception as e:
        logger.error(f"Failed to create repository: {e}")
        raise
    
    # Create model card if doesn't exist
    readme_path = upload_path / "README.md"
    if not readme_path.exists():
        logger.info("Creating model card...")
        model_card = create_model_card(repo_id, upload_path, task_info)
        readme_path.write_text(model_card)
    
    # Prepare commit message
    if commit_message is None:
        commit_message = f"Upload {repo_id.split('/')[-1]} checkpoint"
    
    # Upload folder
    logger.info(f"Uploading files from: {upload_path}")
    logger.info("This may take several minutes depending on file size...")
    
    try:
        upload_info = api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(upload_path),
            commit_message=commit_message,
            allow_patterns=[
                "*.safetensors", 
                "*.bin", 
                "*.pth",
                "*.json", 
                "*.yaml", 
                "*.yml",
                "*.md",
                "*.txt"
            ],
            ignore_patterns=[
                "*.tmp", 
                "*.log", 
                "*.pyc",
                "__pycache__/",
                "*.ckpt"
            ],
        )
        
        logger.info("✅ Model uploaded successfully!")
        logger.info(f"🔗 View at: https://huggingface.co/{repo_id}")
        logger.info(f"📝 Commit: {upload_info.commit_url}")
        
        return upload_info
        
    except Exception as e:
        logger.error(f"Failed to upload model: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(
        description="Upload GR00T checkpoint to Hugging Face Hub",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Upload LIBERO Spatial checkpoint
    python scripts/upload_to_hf.py \\
        --checkpoint-path outputs/train/.../checkpoints/010000 \\
        --repo-id username/GR00T-N1.6-LIBERO-Spatial \\
        --task-info "LIBERO Spatial benchmark: 98.5% success rate"
    
    # Upload private model
    python scripts/upload_to_hf.py \\
        --checkpoint-path path/to/checkpoint \\
        --repo-id username/my-model \\
        --private
        """
    )
    
    parser.add_argument(
        "--checkpoint-path", 
        type=str, 
        required=True,
        help="Path to checkpoint directory"
    )
    parser.add_argument(
        "--repo-id", 
        type=str, 
        required=True,
        help="HuggingFace repo ID (username/repo-name)"
    )
    parser.add_argument(
        "--private", 
        action="store_true",
        help="Make repository private"
    )
    parser.add_argument(
        "--task-info",
        type=str,
        default=None,
        help="Task information to include in model card"
    )
    parser.add_argument(
        "--commit-message",
        type=str,
        default=None,
        help="Custom commit message"
    )
    
    args = parser.parse_args()
    
    try:
        upload_model(
            checkpoint_path=args.checkpoint_path,
            repo_id=args.repo_id,
            private=args.private,
            task_info=args.task_info,
            commit_message=args.commit_message
        )
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        exit(1)


if __name__ == "__main__":
    main()

