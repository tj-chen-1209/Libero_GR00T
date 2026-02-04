#!/bin/bash
# Evaluate GR00T-N1.6 Basemodel (without fine-tuning) on LIBERO tasks
# This script tests the zero-shot/few-shot capability of the pretrained model

set -e

echo "=========================================="
echo "GR00T-N1.6 Basemodel Evaluation"
echo "=========================================="
echo ""
echo "This will evaluate the PRETRAINED model"
echo "WITHOUT any fine-tuning on LIBERO tasks"
echo ""

# Change to project root
cd /home/zhukefei/chensiqi/Libero_GR00T

# 1. Evaluate LIBERO Spatial with Basemodel
echo "============================================"
echo "1/2: Evaluating LIBERO Spatial (Basemodel)"
echo "============================================"
uv run python examples/LIBERO/eval/run_evaluation.py \
    --config examples/LIBERO/eval/config/eval_spatial_basemodel.yaml

echo ""
echo "Spatial evaluation completed!"
echo ""

# 2. Evaluate LIBERO Object with Basemodel
echo "============================================"
echo "2/2: Evaluating LIBERO Object (Basemodel)"
echo "============================================"
uv run python examples/LIBERO/eval/run_evaluation.py \
    --config examples/LIBERO/eval/config/eval_object_basemodel.yaml

echo ""
echo "Object evaluation completed!"
echo ""

# Summary
echo "=========================================="
echo "✓ All Basemodel Evaluations Complete!"
echo "=========================================="
echo ""
echo "Results saved to: examples/LIBERO/eval/out/"
echo ""
echo "Compare with fine-tuned results:"
echo "  Fine-tuned Spatial: 98.5% (197/200)"
echo "  Fine-tuned Object:  100.0% (200/200)"
echo ""



