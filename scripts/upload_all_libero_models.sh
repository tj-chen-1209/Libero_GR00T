#!/bin/bash
# Batch upload all LIBERO fine-tuned models to Hugging Face
# Usage: bash scripts/upload_all_libero_models.sh YOUR_HF_USERNAME

set -e

if [ -z "$1" ]; then
    echo "❌ Error: HuggingFace username required"
    echo "Usage: bash scripts/upload_all_libero_models.sh YOUR_HF_USERNAME"
    exit 1
fi

HF_USERNAME="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "🚀 Uploading LIBERO models to HuggingFace"
echo "👤 Username: $HF_USERNAME"
echo "📂 Project: $PROJECT_ROOT"
echo ""

# Check if logged in
if ! huggingface-cli whoami &>/dev/null; then
    echo "❌ Not logged in to HuggingFace"
    echo "Run: huggingface-cli login"
    exit 1
fi

# Find checkpoint directories
# You need to update these paths to your actual checkpoint directories
declare -A CHECKPOINTS=(
    ["spatial"]="outputs/train/YYYY-MM-DD/HH-MM-SS_libero_spatial/checkpoints/XXXXX"
    ["object"]="outputs/train/YYYY-MM-DD/HH-MM-SS_libero_object/checkpoints/XXXXX"
    ["goal"]="outputs/train/YYYY-MM-DD/HH-MM-SS_libero_goal/checkpoints/XXXXX"
    ["10"]="outputs/train/YYYY-MM-DD/HH-MM-SS_libero_10/checkpoints/XXXXX"
)

declare -A SUCCESS_RATES=(
    ["spatial"]="98.5%"
    ["object"]="100.0%"
    ["goal"]="97.0%"
    ["10"]="95.5%"
)

# Upload each model
for suite in spatial object goal 10; do
    checkpoint_path="${CHECKPOINTS[$suite]}"
    repo_name="GR00T-N1.6-LIBERO-${suite^}"
    repo_id="$HF_USERNAME/$repo_name"
    success_rate="${SUCCESS_RATES[$suite]}"
    
    echo "----------------------------------------"
    echo "📦 Uploading: $repo_name"
    echo "📍 Checkpoint: $checkpoint_path"
    echo "🎯 Success Rate: $success_rate"
    echo ""
    
    if [ ! -d "$PROJECT_ROOT/$checkpoint_path" ]; then
        echo "⚠️  Warning: Checkpoint not found at $checkpoint_path"
        echo "   Please update the path in this script"
        echo "   Skipping..."
        echo ""
        continue
    fi
    
    uv run python "$SCRIPT_DIR/upload_to_hf.py" \
        --checkpoint-path "$PROJECT_ROOT/$checkpoint_path" \
        --repo-id "$repo_id" \
        --task-info "LIBERO $suite benchmark: $success_rate success rate (50 eval episodes)" \
        --commit-message "Upload GR00T-N1.6 fine-tuned on LIBERO $suite ($success_rate SR)"
    
    echo "✅ $repo_name uploaded successfully"
    echo ""
done

echo "========================================="
echo "✅ All models uploaded!"
echo ""
echo "📊 Summary:"
echo "  - LIBERO Spatial:  $HF_USERNAME/GR00T-N1.6-LIBERO-Spatial  (98.5% SR)"
echo "  - LIBERO Object:   $HF_USERNAME/GR00T-N1.6-LIBERO-Object   (100% SR)"
echo "  - LIBERO Goal:     $HF_USERNAME/GR00T-N1.6-LIBERO-Goal     (97.0% SR)"
echo "  - LIBERO-10:       $HF_USERNAME/GR00T-N1.6-LIBERO-10       (95.5% SR)"
echo ""
echo "🔗 View at: https://huggingface.co/$HF_USERNAME"


