#!/bin/bash

# Job array: one 100-core job per Mach number, run in parallel (sbatch supersonic_detail_run.sh)
#SBATCH --job-name=supersonic_detail_run
#SBATCH --account=def-jphickey
#SBATCH --time=1-00:00:00
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=100
#SBATCH --cpus-per-task=1
#SBATCH --mem=150G
#SBATCH --output=supersonic_detail_run_%a.log
#SBATCH --open-mode=append
#SBATCH --mail-user=kprahaask@gmail.com
#SBATCH --mail-type=END,FAIL,TIME_LIMIT_90

# Cases: one entry per array index
MACHS=(1.1 1.2 1.3 1.4 1.5)
ALPHAS=(-0.63 -0.63 -0.39 -0.14 0.07)
BETAS=(0 0 0 0 0)
ALTITUDES=(11000 11000 12333 13667 15000)     # [m]
P_BACKS=(plug plug plug plug plug)
CG_X=0.68     # [m]
INIT_FROM=none     # freestream + duct start with the back pressure ramped in; restarting from another Mach number crashes

i=$SLURM_ARRAY_TASK_ID

module load StdEnv/2023
module load gcc/12.3
module load openmpi/4.1.5
module load paraview/5.11.2
module load python/3.11.5
module load openfoam/v2312

virtualenv --no-download $SLURM_TMPDIR/env
source $SLURM_TMPDIR/env/bin/activate
pip install --no-index --upgrade pip
pip install --find-links=$SCRATCH/pyfoam_wheel --no-index PyFoam matplotlib

export SQUEUE_FORMAT='%i","%j","%t","%M","%L","%D","%C","%m","%b","%R'
export UCX_VFS_ENABLE=n

python3 supersonic_detail_run.py --mach ${MACHS[$i]} --alpha ${ALPHAS[$i]} --beta ${BETAS[$i]} \
                                 --altitude ${ALTITUDES[$i]} --cg-x $CG_X --p-back ${P_BACKS[$i]} --init-from $INIT_FROM
