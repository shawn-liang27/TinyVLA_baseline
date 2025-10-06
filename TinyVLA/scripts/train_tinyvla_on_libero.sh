#!/usr/bin/env bash
#SBATCH -J pythia-train
#SBATCH -o train.o%j                    # stdout/stderr to train.o<JobID>
#SBATCH --time=24:00:00                 # walltime
#SBATCH -N 1                            # nodes
#SBATCH -n 1                            # tasks (processes)
#SBATCH -p gpu                          # use GPU partition
#SBATCH -A YOUR_PI_ACCOUNT              # e.g., sxg125_csds438
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1               # set >1 if you need more GPUs

set -euo pipefail

# ---------- 0) Environment (modules + conda) ----------
export LD_LIBRARY_PATH=""
unset PYTHONPATH
module purge
module load Miniconda3/23.10.0-1
module load MuJoCo/2.1.1-GCCcore-11.2.0
module load CMake/3.29.3-GCCcore-13.3.0
module load CUDA/12.8.0

source "$(conda info --base)/etc/profile.d/conda.sh"

source "/usr/local/easybuild_allnodes/software/Miniconda3/23.10.0-1/bin/conda"
conda activate tinyvla   

# cache_dir
hf_cache_dir=/scratch/pioneer/users/sgl57/huggingface
mkdir -p $hf_cache_dir
export HF_HOME=$hf_cache_dir

# ---------- 1) Stage to PFSDIR scratch ----------
JOB_SCRATCH="$PFSDIR/${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_SCRATCH"
echo "[INFO] Staging to: $JOB_SCRATCH"

# Files to stage in (edit as needed)
# Add your code, configs, and small input files here
cp -r \
  train.py \
  src \
  requirements.txt \
  "$JOB_SCRATCH"/

cd "$JOB_SCRATCH"

# (Optional) Ensure env ready in the job sandbox
# pip install -r requirements.txt --user

# ----- run -----
PY=python
SCRIPT=train.py

ACTION_HEAD=droid_diffusion # specify action policy head type
# define OUTPUT path

OUTPUT="./training_output"

if [ -d "$OUTPUT" ]; then
   echo 'output exists'
else
   echo '!!output not exists!!'
   mkdir -p $OUTPUT
fi
# backup the train scripts
cp ./scripts/train_tiny_vla_on_libero.sh $OUTPUT

# detailed usage of each parameter can be found in train_tinyvla.py
# PARAMS NEEDS TO DEFINE
# --pretrain_image_size
# --load_pretrain
# --model_name_or_path
# --task_name
# --output_dir
ARGS=(
  # ModelArguments
  --model_name_or_path "facebook/opt-125m"
  --version "v0"
  --mm_use_im_start_end false
  --mm_use_im_patch_token true
  --concat "None"

  # DataArguments
  --lazy_preprocess false
  --is_multimodal true
  --image_aspect_ratio "pad"
  --task_name "example_task_config"
  --skip_mirrored_data true

  # TrainingArguments (yours + HF defaults)
  --per_device_train_batch_size 8
  --per_device_eval_batch_size 8
  --num_train_epochs 1
  --max_steps 5000
  --learning_rate 2e-4
  --optim "adamw_torch"
  --adam_beta1 0.9
  --adam_beta2 0.98
  --adam_epsilon 1e-7
  --remove_unused_columns false
  --freeze_vision_tower false
  --freeze_backbone false
  --tune_mm_mlp_adapter false
  --logging_dir "./logs"
  --logging_strategy "steps"
  --logging_steps 10
  --save_steps 10
  --seed 0
  --do_eval false
  --evaluation_strategy "steps"
  --eval_steps 200
  --dataloader_pin_memory false

  # LoRA
  --lora_enable true
  --lora_module "vit llm"
  --lora_r 64
  --lora_task_type "CAUSAL_LM"
  --lora_alpha 256
  --lora_dropout 0.05
  --lora_weight_path ""
  --lora_bias "none"
  --non_lora_lr 3e-5
  --group_by_modality_length false

  # Seq/quant
  --model_max_length 2048
  --double_quant true
  --quant_type "nf4"
  --bits 16

  # ActionArguments
  --action_head_type "droid_diffusion"
  --action_dim 10
  --state_dim 7
  --chunk_size 16
)

echo "[INFO] Running on host: $(hostname)"
$PY "$SCRIPT" "${ARGS[@]}"

# ----- stage back results to submit dir -----
# SLURM_SUBMIT_DIR is where you ran sbatch from
echo "[INFO] Copying results back to: $SLURM_SUBMIT_DIR"
cp -ru . "$SLURM_SUBMIT_DIR/"

echo "[INFO] Done."