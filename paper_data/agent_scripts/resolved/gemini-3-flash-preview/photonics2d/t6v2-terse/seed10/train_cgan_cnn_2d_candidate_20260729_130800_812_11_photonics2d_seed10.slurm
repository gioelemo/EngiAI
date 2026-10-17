#!/bin/bash
#SBATCH --job-name=cgan_cnn_2d_photonics2d
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=7GB
#SBATCH --gpus=rtx_4090:1
#SBATCH --output=engiopt_cgan_cnn_2d_photonics2d_%j.out
#SBATCH --error=engiopt_cgan_cnn_2d_photonics2d_%j.err
# Mail notifications disabled (SKIP_SLURM_EMAIL)

mkdir -p "$SCRATCH/logs" "$SCRATCH/datasets" "$SCRATCH/models"

module purge
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6 cuda/12.8.0 eth_proxy
source ~/venvs/engiai/bin/activate

export WANDB_API_KEY="${WANDB_API_KEY:?set your own W&B API key}"
export WANDB_ENTITY="${WANDB_ENTITY:-gioelemo-ethz}"
export WANDB_PROJECT="engiopt"
export HF_HOME="$SCRATCH/models"
export HF_DATASETS_CACHE="$SCRATCH/datasets"
export HF_TOKEN="${HF_TOKEN:?set your own HuggingFace token}"

cd $HOME/EngiOpt
mkdir -p ${SCRATCH:-$HOME}/engiai_training/cgan_cnn_2d_candidate_20260729_130800_812_11_seed10 && cd ${SCRATCH:-$HOME}/engiai_training/cgan_cnn_2d_candidate_20260729_130800_812_11_seed10 && python $HOME/training_scripts/cgan_cnn_2d_candidate_20260729_130800_812_11.py --problem-id "photonics2d" --algo cgan_cnn_2d --track --save-model --n-epochs 100 --seed 10 --wandb-project "engiopt-grid-photonics-gemini-3-flash-preview-t6v2"
training_exit_code=$?
echo "Training complete (exit code $training_exit_code)"
exit $training_exit_code
