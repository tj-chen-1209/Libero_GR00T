#!/bin/bash
# GR00T Docker Training Script for LIBERO Spatial
# Usage: sudo bash docker/run_training.sh [LIBERO_SUITE]
# Example: sudo bash docker/run_training.sh spatial
# Example: sudo bash docker/run_training.sh goal

set -e

IMAGE_NAME="gr00t-dev"
WORKSPACE_DIR="/home/chensiqi/chensiqi/Isaac-GR00T"
SHARE_DATA_DIR="/share_data/chensiqi"

# Get LIBERO suite from argument (default: spatial)
LIBERO_SUITE="${1:-spatial}"

# Check if image exists
if ! docker image inspect $IMAGE_NAME &>/dev/null; then
    echo "❌ Docker image '$IMAGE_NAME' not found!"
    echo "📦 Please build it first:"
    echo "   cd /home/chensiqi/chensiqi/Isaac-GR00T/docker"
    echo "   sudo bash build.sh"
    exit 1
fi

echo "🚀 Starting GR00T training in Docker container..."
echo "📂 Workspace: $WORKSPACE_DIR"
echo "📊 Share Data: $SHARE_DATA_DIR"
echo "🎯 LIBERO Suite: $LIBERO_SUITE"
echo ""

# Validate LIBERO suite
case $LIBERO_SUITE in
    spatial|goal|object|10)
        SCRIPT_NAME="finetune_libero_${LIBERO_SUITE}.sh"
        ;;
    *)
        echo "❌ Invalid LIBERO suite: $LIBERO_SUITE"
        echo "   Valid options: spatial, goal, object, 10"
        exit 1
        ;;
esac

# Run training with GPU support and volume mounts
docker run -it --rm \
    --gpus all \
    --shm-size=32g \
    --network host \
    --ipc=host \
    -v $WORKSPACE_DIR:/workspace/gr00t \
    -v $SHARE_DATA_DIR:/share_data/chensiqi \
    -w /workspace/gr00t \
    -e WANDB_API_KEY="${WANDB_API_KEY:-}" \
    -e HF_HOME=/share_data/chensiqi/.cache/huggingface \
    $IMAGE_NAME \
    bash -c "cd /workspace/gr00t && uv run bash examples/LIBERO/$SCRIPT_NAME"

echo ""
echo "✅ Training completed!"
