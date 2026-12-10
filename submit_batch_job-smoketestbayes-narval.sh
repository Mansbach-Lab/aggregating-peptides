#!/bin/bash
#SBATCH --job-name=testbayes 	 # adjust this for yourself 
#SBATCH --account=ctb-rmansbac   # adjust this to match the accounting group you are using to submit jobs
#SBATCH --time=0-02:30:00        # adjust this to match the walltime of your job
#SBATCH --cpus-per-task=1        # number of cpus needed
#SBATCH --gpus=a100_1g.5gb:1            # gpus needed
#SBATCH --mem=20G                # adjust this according to the memory you need
#SBATCH --output=slurm-stbayes-OpenCL-08.out

# replace USER and EXPERIMENT_NAME with what you want
WDIR=/scratch/rmansbac/TEST_AGGREGATES/aggregating-peptides

paramsFile="params-bo-design.json"

TEMPDIR=$WDIR/tempSTBO01
echo "wdir="$WDIR
echo "paramsFile="$paramsFile
echo "inputFile="$inputFile

module load StdEnv/2023 gcc/12.3 openmpi/4.1.5 cuda/12.6
module load python/3.11
module load vmd/1.9.4a57
module load gromacs/2026.1 openmm/8.5.2

virtualenv --no-download $TEMPDIR
source $TEMPDIR/bin/activate
pip install --no-index --upgrade pip
pip install --no-index --force-reinstall pbr~=7.1 vermouth
cd /home/rmansbac/software/martini_openmm
pip install --no-index .
cd /home/rmansbac/software/PeptideBuilder
pip install --no-index Biopython
pip install --no-index .
cd /home/rmansbac/software/peptides.py
pip install --no-index .
cd /home/rmansbac/software/compare-latent-spaces-amps
pip install --no-index transformers
pip install --no-index comet-ml
pip install --no-index pytorch-metric-learning
pip install --no-index .
cd /home/rmansbac/software/aggregation-software/aggregating-peptides
#pip install --no-index -r narval-reqs.txt
pip install --no-index -e .
pip install --no-index MDAnalysis
pip install --no-index parmed
pip install --no-index mdtraj
pip install --no-index scikit-learn
pip install --no-index torch
pip install --no-index insane
pip install --no-index botorch

#cd $WDIR

echo "starting single bayesopt smoke test job"
python scripts/main_driver.py --wdir $WDIR --params_file $paramsFile --use_bayes_optimization --smoke_test
rm -r $TEMPDIR
