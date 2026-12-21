#!/bin/bash
#SBATCH --job-name=budyko_da
#SBATCH --output=/bighome/hdagne1/Bayesian_DA_Budyko_modeling/logs/pipeline_%j.out
#SBATCH --error=/bighome/hdagne1/Bayesian_DA_Budyko_modeling/logs/pipeline_%j.err
#SBATCH --partition=main
#SBATCH --qos=main
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G

source ~/.bashrc
conda activate BUDYKO-dev

cd /bighome/hdagne1/Bayesian_DA_Budyko_modeling
echo "start=$(date)  cpus=$SLURM_CPUS_PER_TASK"
python -u run.py
RC=$?
echo "done rc=$RC end=$(date)"
exit $RC