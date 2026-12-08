#!/bin/bash

# One optimization round: collect -> surrogate.py -> optimize.py -> dse.py add -> sbatch the new designs
#   sbatch surrogate_round.sh                       (5 rounds, each queued after the previous dse array)
#   sbatch --export=ALL,ROUNDS_LEFT=3 surrogate_round.sh   (3 rounds)
#   sbatch --dependency=afterany:<dse array job id> surrogate_round.sh

#SBATCH --job-name=dse_round
#SBATCH --account=def-jphickey
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=dse/logs/round_%j.log
#SBATCH --open-mode=append

if squeue -u "$USER" --name=dse -h | grep -q .; then
    echo "dse array still in the queue, no round started"
    exit 1
fi

ROUNDS_LEFT=${ROUNDS_LEFT:-5}

module load StdEnv/2023
module load python/3.11.5

virtualenv --no-download "$SLURM_TMPDIR/env"
PY="$SLURM_TMPDIR/env/bin/python"
"$PY" -m pip install --no-index --upgrade pip
"$PY" -m pip install --no-index numpy scipy scikit-learn joblib matplotlib

set -e -o pipefail
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

OUT=../0-results/1-optimization/dse-results
mkdir -p dse/rounds "$OUT"
N=$(find dse/rounds -maxdepth 1 -type d -name 'round_*' | wc -l)
ROUND=dse/rounds/round_$(printf %02d $((N + 1)))
mkdir "$ROUND"
echo "=== $ROUND"

"$PY" dse.py collect | tee "$ROUND/collect.txt"
cp dse_results/results.csv "$OUT/dse_results.csv"
cp dse_results/results.csv "$ROUND/results.csv"

"$PY" surrogate.py | tee "$ROUND/surrogate.txt"
cp "$OUT/surrogates.joblib" "$OUT/surrogate_cv.png" "$ROUND/"

"$PY" optimize.py | tee "$ROUND/optimize.txt"
cp candidates.csv "$ROUND/"
"$PY" dse.py add candidates.csv | tee -a "$ROUND/optimize.txt"

IDS=$(tail -n +2 candidates.csv | cut -d, -f1 | paste -sd,)
module --force purge
module load StdEnv/2023
JOB=$(sbatch --parsable --array="$IDS" dse_run.sh)

echo "Submitted designs $IDS as job $JOB" | tee -a "$ROUND/optimize.txt"

if [ "$ROUNDS_LEFT" -gt 1 ]; then
    NEXT=$(sbatch --parsable --dependency=afterany:$JOB --export=ALL,ROUNDS_LEFT=$((ROUNDS_LEFT - 1)) "$SLURM_SUBMIT_DIR/surrogate_round.sh")
    echo "Queued next round as job $NEXT ($((ROUNDS_LEFT - 1)) after this one)" | tee -a "$ROUND/optimize.txt"
else
    echo "Final round done"
fi
