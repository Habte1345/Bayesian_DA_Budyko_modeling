#!/bin/bash
#SBATCH --job-name=BudykoDA
#SBATCH --partition=main
#SBATCH --qos=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/BudykoDA_%j.out
#SBATCH --error=logs/BudykoDA_%j.err

cd /bighome/hdagne1/Bayesian_DA_Budyko_modeling

eval "$(conda shell.bash hook)"
conda activate BUDYKO-dev

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

for ET in BASE_HBV BASE_HBV_KE BASE_GR2M BASE_MANABE; do
    python -u scripts/calibration.py --et $ET
    python -u scripts/calibration_global.py --et $ET
done






# #!/bin/bash
# #SBATCH --job-name=BudykoDA
# #SBATCH --partition=main
# #SBATCH --qos=main
# #SBATCH --nodes=1
# #SBATCH --ntasks=1
# #SBATCH --cpus-per-task=128
# #SBATCH --mem=128G
# #SBATCH --time=08:00:00
# #SBATCH --output=logs/BudykoDA_%j.out
# #SBATCH --error=logs/BudykoDA_%j.err

# cd /bighome/hdagne1/Bayesian_DA_Budyko_modeling

# eval "$(conda shell.bash hook)"
# conda activate BUDYKO-dev

# export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# python -u run_budyko_da_model.py --baseflow false --phm true --tune true --simulate true

# #python -u run_budyko_da_model.py --lambda false --phm true --tune true --simulate true