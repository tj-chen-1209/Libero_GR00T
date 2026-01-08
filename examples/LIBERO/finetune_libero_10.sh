set -x -e

# 设置临时目录到大容量分区
export TMPDIR=/share_data/chensiqi/tmp
mkdir -p $TMPDIR

export NUM_GPUS=8

# Generate timestamp for unique checkpoint directory
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

uv run torchrun --nproc_per_node=$NUM_GPUS --master_port=29500 \
    gr00t/experiment/launch_finetune.py \
    --base_model_path nvidia/GR00T-N1.6-3B \
    --dataset_path examples/LIBERO/dataset/libero_10_no_noops_1.0.0_lerobot/ \
    --embodiment_tag LIBERO_PANDA \
    --num_gpus $NUM_GPUS \
    --output_dir examples/LIBERO/checkpoints/libero_10_${TIMESTAMP} \
    --save_steps 1000 \
    --save_total_limit 10 \
    --max_steps 100000 \
    --warmup_ratio 0.05 \
    --weight_decay 1e-5 \
    --learning_rate 2e-4 \
    --use_wandb \
    --global_batch_size 1600 \
    --color_jitter_params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
    --dataloader_num_workers 4 \
    --state_dropout_prob 0.8
