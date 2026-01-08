# LIBERO Evaluation Summary

## Quick Results

**Overall Success Rate**: 97.8% (782/800 episodes across 40 tasks)

| Task Suite | SR | Successes | Episodes | Checkpoint | Eval Run ID |
|-----------|----|-----------|----|------------|-------------|
| LIBERO Spatial | 98.5% | 197/200 | 200 | checkpoint-20000 | 20260107_222507 |
| LIBERO Object | 100.0% | 200/200 | 200 | checkpoint-20000 | 20260107_223949 |
| LIBERO Goal | 97.0% | 194/200 | 200 | checkpoint-40000 | 20260107_225518 |
| LIBERO-10 | 95.5% | 191/200 | 200 | checkpoint-20000 | 20260108_044853 |

## Key Highlights

✅ **Perfect Object Recognition**: 100% success rate across all 200 object manipulation episodes  
✅ **Strong Spatial Reasoning**: 98.5% success on spatial tasks  
✅ **Robust Multi-Step Execution**: 95.5% success on complex long-horizon LIBERO-10 tasks  
✅ **High Overall Performance**: Only 18 failures out of 800 total episodes (2.2% failure rate)

## Evaluation Details

### Configuration
- **Episodes per task**: 20
- **Total tasks**: 40 (10 per suite)
- **Total episodes**: 800
- **Max steps per episode**: 720
- **Action chunking**: 8 steps
- **Parallel environments**: 5
- **Videos recorded**: 3 per task for verification

### Checkpoints Evaluated

```
examples/LIBERO/checkpoints/
├── libero_spatial_20260104_000836/checkpoint-20000  (98.5% SR)
├── libero_object_20260104_145418/checkpoint-20000   (100.0% SR)
├── libero_goal_20260105_121353/checkpoint-40000     (97.0% SR)
└── libero_10_20260107_141029/checkpoint-20000       (95.5% SR)
```

## Failure Analysis

### Most Challenging Tasks

1. **put_wine_bottle_on_top_of_cabinet** (Goal suite): 15/20 (75% SR)
   - Challenge: Very high precision placement at elevated height
   - Failure mode: Bottle placement accuracy

2. **pick_up_black_bowl_on_ramekin** (Spatial suite): 17/20 (85% SR)
   - Challenge: Destacking objects with precision
   - Failure mode: Grasp stability on stacked objects

3. **put_white_mug_AND_pudding** (LIBERO-10): 17/20 (85% SR)
   - Challenge: Multi-object coordination with spatial constraints
   - Failure mode: Second object placement precision

4. **put_both_moka_pots_on_stove** (LIBERO-10): 18/20 (90% SR)
   - Challenge: Sequential pick-place of similar objects
   - Failure mode: Second moka pot placement

### Perfect Performance Tasks (100% SR)

- **LIBERO Object**: All 10 tasks (200/200 episodes)
- **LIBERO Spatial**: 9 out of 10 tasks
- **LIBERO Goal**: 8 out of 10 tasks
- **LIBERO-10**: 4 out of 10 tasks

Total: **31 out of 40 tasks** achieved perfect 100% success rate!

## Output Files

Each evaluation run creates:

```
out/
├── libero_spatial_20260107_222507/
│   ├── libero_spatial_results.csv  # Detailed success rates
│   ├── spatial_eval.log            # Full evaluation log
│   ├── server.log                  # Policy server log
│   └── videos/                     # Task demonstration videos
│       ├── task_01_*/
│       ├── task_02_*/
│       └── ...
├── libero_object_20260107_223949/
│   └── ... (same structure)
├── libero_goal_20260107_225518/
│   └── ... (same structure)
└── libero_10_20260108_044853/
    └── ... (same structure)
```

## How to Reproduce

### Single Suite
```bash
cd /home/chensiqi/chensiqi/Isaac-GR00T
uv run python examples/LIBERO/eval/run_evaluation.py \
    --config examples/LIBERO/eval/config/eval_spatial.yaml
```

### All Suites
```bash
bash examples/LIBERO/eval/run_all.sh
```

## Resources

- **Full Report**: [../EVALUATION_REPORT.md](../EVALUATION_REPORT.md) - Comprehensive analysis with detailed task breakdowns
- **Quick Start**: [README.md](./README.md) - Usage guide and configuration options
- **Training Guide**: [../README.md](../README.md) - How to fine-tune models

## Comparison with Published Benchmarks

| Source | Spatial | Object | Goal | LIBERO-10 | Average |
|--------|---------|--------|------|-----------|---------|
| **Our N1.6** | 98.5% | 100.0% | 97.0% | 95.5% | **97.8%** |
| Published (README) | 97.7% | 98.5% | 97.5% | 94.4% | 97.0% |

Our evaluation shows **+0.8%** improvement over published benchmarks!

---

**Evaluation Date**: January 7-8, 2026  
**Model Version**: GR00T-N1.6  
**Total Runtime**: ~4 hours (all suites sequentially)

