# LIBERO Evaluation Framework

Quick guide for running GR00T-N1.6 evaluations on the LIBERO benchmark.

## Quick Start

### Single Suite Evaluation

```bash
cd /home/chensiqi/chensiqi/Isaac-GR00T

# Run any suite
uv run python examples/LIBERO/eval/run_evaluation.py \
    --config examples/LIBERO/eval/config/eval_spatial.yaml
```

### Batch Evaluation (All Suites)

```bash
bash examples/LIBERO/eval/run_all.sh
```

## Available Task Suites

| Suite | Config File | Tasks | Checkpoint |
|-------|------------|-------|------------|
| **LIBERO Spatial** | `eval_spatial.yaml` | 10 | checkpoint-20000 |
| **LIBERO Object** | `eval_object.yaml` | 10 | checkpoint-20000 |
| **LIBERO Goal** | `eval_goal.yaml` | 10 | checkpoint-40000 |
| **LIBERO-10** | `eval_10.yaml` | 10 | checkpoint-20000 |

## Configuration

Each YAML config file contains:

```yaml
checkpoint:
  path: "examples/LIBERO/checkpoints/<suite>_<date>/checkpoint-<N>"
  
server:
  gpu_ids: "0"  # Which GPU(s) to use
  
evaluation:
  n_episodes: 20      # Episodes per task
  n_envs: 5          # Parallel environments
  n_action_steps: 8  # Action chunking
  
output:
  save_videos: true       # Record videos
  n_videos_per_task: 3   # Videos per task (0 = all)
```

## Command-Line Overrides

```bash
uv run python examples/LIBERO/eval/run_evaluation.py \
    --config examples/LIBERO/eval/config/eval_spatial.yaml \
    --n_episodes 10 \
    --n_envs 3 \
    --gpu_ids "1" \
    --n_videos_per_task 5
```

## Output Structure

```
out/
└── libero_spatial_20260107_233410/
    ├── libero_spatial_results.csv  # Success rates
    ├── spatial_eval.log            # Detailed logs
    └── videos/                     # Task videos
        ├── task_01_<name>/
        │   ├── <uuid>_s1.mp4       # Success
        │   └── <uuid>_s0.mp4       # Failure
        └── task_02_<name>/
            └── ...
```

## Results Summary

### Latest Evaluation Results (Jan 7-8, 2026)

| Suite | Success Rate | Episodes | Evaluation Run |
|-------|--------------|----------|----------------|
| **LIBERO Spatial** | 98.5% (197/200) | 200 | 20260107_222507 |
| **LIBERO Object** | 100.0% (200/200) | 200 | 20260107_223949 |
| **LIBERO Goal** | 97.0% (194/200) | 200 | 20260107_225518 |
| **LIBERO-10** | 95.5% (191/200) | 200 | 20260108_044853 |
| **Overall** | **97.8% (782/800)** | **800** | - |

See [EVALUATION_REPORT.md](../EVALUATION_REPORT.md) for detailed analysis.

## Troubleshooting

### GPU Memory Issues

Reduce parallel environments:
```bash
--n_envs 3  # or --n_envs 1
```

### Server Already Running

Kill existing server:
```bash
pkill -f "gr00t.infer.server.policy_server"
```

### Video Storage Issues

Disable video recording:
```yaml
output:
  save_videos: false
```

Or limit videos per task:
```yaml
output:
  n_videos_per_task: 1  # Save only 1 video per task
```

## Architecture

```
┌─────────────────┐
│  Policy Server  │  ← Loads checkpoint, serves predictions
│  (GPU)          │
└────────┬────────┘
         │ gRPC
         │
┌────────▼────────┐
│ Rollout Client  │  ← Runs simulations, collects results
│ (5 parallel     │
│  environments)  │
└─────────────────┘
```

## Files

- `run_evaluation.py` - Main evaluation script
- `run_all.sh` - Batch evaluation script
- `config/` - YAML configuration files
- `out/` - Output directory (CSV, logs, videos)

## Support

For detailed documentation, see:
- [EVALUATION_REPORT.md](../EVALUATION_REPORT.md) - Full evaluation report
- [README.md](../README.md) - Main LIBERO training guide

