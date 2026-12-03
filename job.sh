#!/bin/bash
#PBS -N TC_ET_features
#PBS -A UIUC0059
#PBS -q casper
#PBS -l select=1:ncpus=16:ompthreads=16:mem=64GB
#PBS -l walltime=08:00:00
#PBS -j oe

###Extract IBTrACS and ERA5 features for the ET samples (03_extract_features.py).
###Needs data/raw/Ibtracks/ibtracs.ALL.list.v04r01.csv and the four sample lists from
###02_build_dataset.py in data/processed/ (train, train_all, val, test).
###Writes data/processed/features/{split}_features.csv and {split}_summary.csv.
###Reads ERA5 from /glade/campaign/collections/gdex/data/d633000.
###Submit from the project folder on a Casper login node: qsub run_03_extract_features.sh

module load ncarenv
source /glade/u/home/smhenry/miniconda3/etc/profile.d/conda.sh
conda activate analysis

# The script starts NCPUS workers. PBS sets NCPUS from ompthreads, so keep
# ompthreads equal to ncpus in the select line above.
# One thread per worker keeps NumPy from oversubscribing the CPUs.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONWARNINGS="ignore::FutureWarning"

cd "$PBS_O_WORKDIR"
echo "Started $(date) on $(hostname) with NCPUS=${NCPUS}"
python -u 03_extract_features.py
echo "Finished $(date)"