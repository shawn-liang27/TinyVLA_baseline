#!/usr/bin/env bash
#==================== SLURM HEADER ====================#
#SBATCH -J tinyvla_train_on_libero                # Job name (appears in squeue)
#SBATCH -o tinyvla_train_on_libero.o%j            # Stdout/stderr file; %j = JobID
#SBATCH -t 02:00:00              # Walltime limit (HH:MM:SS)
#SBATCH -N 1                     # Number of nodes
#SBATCH -n 1                     # Number of tasks (processes)
#SBATCH -A gxd234_1              # Account to charge (PI/course account)
#SBATCH --mem=16G                # Total RAM on the node for this job
#SBATCH --cpus-per-task=4        # CPU threads available to your task
#======================================================#

set -euo pipefail

# ---------- 0) Environment (modules + conda) ----------
# cd to ./TinyVLA
cd "$SLURM_SUBMIT_DIR"
export LD_LIBRARY_PATH="" 
unset PYTHONPATH 
module purge
module load Miniconda3/23.10.0-1
module load MuJoCo/2.1.1-GCCcore-11.2.0
module load CMake/3.29.3-GCCcore-13.3.0
module load CUDA/12.8.0 
source "/usr/local/easybuild_allnodes/software/Miniconda3/23.10.0-1/etc/profile.d/conda.sh" 
conda activate "$HOME/.conda/envs/tinyvla"

export PATH="$CONDA_PREFIX/bin:$PATH"
hash -r

echo "[DEBUG] CONDA_PREFIX=$CONDA_PREFIX"
echo "[DEBUG] which python: $(which python)"

# ---------- 1) Stage to PFSDIR scratch ----------
echo "PFSDIR: $PFSDIR, SLURM_JOB_ID: $SLURM_JOB_ID"
JOB_SCRATCH="$PFSDIR/${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_SCRATCH"
echo "[INFO] Staging to $JOB_SCRATCH"

cp -r \
  "$SLURM_SUBMIT_DIR" \
  "$SLURM_SUBMIT_DIR/../Llava-Pythia-1.3B" \
  "$JOB_SCRATCH"/

cd "$JOB_SCRATCH"

# ---------- 2) Run (CPU-only) ----------
# detailed usage of each parameter can be found in train_tinyvla.py
# PARAMS NEEDS TO DEFINE
# --pretrain_image_size
# --model_name_or_path
# --task_name
# --output_dir
# --action_head_type
# --logging_dir

PY="$HOME/.conda/envs/tinyvla/bin/python"
OUTDIR="/scratch/pbsjobs/schrodinger/sgl57/$SLURM_JOB_ID/tinyvla_llava_pythia_lora"
mkdir -p "$OUTDIR"
SCRIPT="./TinyVLA/train_tinyvla_libero.py"
PRETRAINED_IMAGE_SIZE=128
TASK_NAME="train_libero_90"
PRETRAINED_MODEL_PATH="./Llava-Pythia-1.3B"
ACTION_HEAD=droid_diffusion

ARGS=(
  # ActionArguments
  --action_head_type $ACTION_HEAD
  --action_dim 7
  --state_dim 9
  --chunk_size 16

  # ModelArguments
  --model_name_or_path $PRETRAINED_MODEL_PATH
  --version "v0"
  --mm_use_im_start_end false
  --mm_use_im_patch_token true
  --concat "None"

  # DataArguments
  --lazy_preprocess false
  --is_multimodal true
  --image_aspect_ratio "square"
  --task_name $TASK_NAME
  --skip_mirrored_data true

  # TrainingArguments (yours + HF defaults)
  --output_dir $OUTDIR
  --freeze_vision_tower true
  --freeze_backbone true
  --tune_mm_mlp_adapter true
  --logging_dir "$OUTDIR/log"
  --logging_strategy "steps"
  --logging_steps 10
  --per_device_train_batch_size 8

  --save_steps 100
  --num_train_epochs 3
  --max_steps 10000
  --seed 0
  
  # Pretrain
  --pretrain_image_size $PRETRAINED_IMAGE_SIZE

  # Validation
  --do_eval false
  --evaluation_strategy "steps"
  --eval_steps 200
  --dataloader_pin_memory false
  --per_device_eval_batch_size 8

  # LoRA
  --lora_enable true
  --lora_module "vit llm"
  --lora_r 64
  --lora_task_type "CAUSAL_LM"
  --lora_alpha 256
  --lora_dropout 0.05
  --lora_weight_path ""
  --lora_bias "none"
  --non_lora_lr 2e-5
  --group_by_modality_length false

  # Default
  # --optim "adamw_torch"
  # --adam_beta1 0.9
  # --adam_beta2 0.98
  # --adam_epsilon 1e-7
  # --remove_unused_columns false
  # --tune_mm_mlp_adapter false
  # --model_max_length 2048
  # --double_quant true
  # --quant_type "nf4"
  # --bits 16
  # --load_pretrain false
)

$PY "$SCRIPT" "${ARGS[@]}"

# ----- stage back results to submit dir -----
for dir in "$OUTDIR"/*/ ; do
    # 检查文件夹名称是否包含'checkpoint'
    if [[ "$(basename "$dir")" == *"checkpoint"* ]]; then
        cp llava-pythia/preprocessor_config.json $dir
    fi
done

echo "[INFO] Copying results back to: $OUTDIR/../"
cp -ru . "$OUTDIR/../"
echo "[DONE] Job $SLURM_JOB_ID finished."
