#!/bin/bash
#PBS -N TC_ET_ML
#PBS -A UIUC0059
#PBS -q casper
#PBS -l select=1:ncpus=16:ompthreads=16:mem=64GB
#PBS -l walltime=12:00:00
#PBS -j oe

###Run 04_ML.ipynb (structure, training data, and feature exclusion tests) as a batch job.
###Needs data/processed/features/ from 03_extract_features.py.
###Writes the executed notebook to 04_ML_executed.ipynb and tables to data/processed/ml_results/.
###Submit from the project folder on a Casper login node: qsub run_04_ML.sh

module load ncarenv
source /glade/u/home/smhenry/miniconda3/etc/profile.d/conda.sh
conda activate cs441

# Random forests use every CPU (n_jobs=-1); PyTorch uses NCPUS threads for the MLP.
export OMP_NUM_THREADS=${NCPUS}
export PYTHONWARNINGS="ignore::FutureWarning"

cd "$PBS_O_WORKDIR"
echo "Started $(date) on $(hostname) with NCPUS=${NCPUS}"
jupyter nbconvert --to notebook --execute 04_ML.ipynb --output 04_ML_executed.ipynb \
    --ExecutePreprocessor.timeout=-1
echo "Finished $(date)"
