#!/bin/bash
# Batch evaluation script for all LIBERO checkpoints

set -e

cd /home/chensiqi/chensiqi/Isaac-GR00T

echo "=========================================="
echo "LIBERO Batch Evaluation"
echo "=========================================="
echo ""

# Evaluate Spatial
echo "1/4: Evaluating LIBERO Spatial..."
uv run python examples/LIBERO/eval/run_evaluation.py \
    --config examples/LIBERO/eval/config/eval_spatial.yaml

echo ""
echo "Spatial evaluation completed!"
echo ""
sleep 5

# Evaluate Object
echo "2/4: Evaluating LIBERO Object..."
uv run python examples/LIBERO/eval/run_evaluation.py \
    --config examples/LIBERO/eval/config/eval_object.yaml

echo ""
echo "Object evaluation completed!"
echo ""
sleep 5

# Evaluate Goal
echo "3/4: Evaluating LIBERO Goal..."
uv run python examples/LIBERO/eval/run_evaluation.py \
    --config examples/LIBERO/eval/config/eval_goal.yaml

echo ""
echo "Goal evaluation completed!"
echo ""
sleep 5

# Evaluate LIBERO-10
echo "4/4: Evaluating LIBERO-10..."
uv run python examples/LIBERO/eval/run_evaluation.py \
    --config examples/LIBERO/eval/config/eval_10.yaml

echo ""
echo "LIBERO-10 evaluation completed!"
echo ""

echo "=========================================="
echo "All evaluations complete!"
echo "=========================================="
echo ""
echo "Results saved in: examples/LIBERO/eval/out/"
echo ""
echo "Check the CSV files in each timestamped subdirectory for detailed results."

