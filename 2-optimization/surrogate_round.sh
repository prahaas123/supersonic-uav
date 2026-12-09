#!/bin/bash

# One optimization round: collect -> surrogate.py -> stop if all 3 GP CV R2 >= R2_TARGET -> optimize -> sbatch
#   sbatch surrogate_round.sh                                     (run until R2 >= 0.985, max 10 rounds)
#   sbatch --export=ALL,R2_TARGET=0.985,ROUNDS_LEFT=0 surrogate_round.sh   (no round cap)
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

R2_TARGET=${R2_TARGET:-0.985}
ROUNDS_LEFT=${ROUNDS_LEFT:-10}   # safety cap (0 = unlimited)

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

set +e
"$PY" - "$ROUND/surrogate.txt" "$R2_TARGET" <<'EOF'
import re, sys
vals = [float(m) for m in re.findall(r"GP\s+R2\s+([0-9.eE+-]+)", open(sys.argv[1]).read())]
assert len(vals) == 3, f"expected 3 GP R2 values, got {vals}"
target = float(sys.argv[2])
print(f"GP CV R2: {vals} (min {min(vals):.4f}, target {target:.4f})")
sys.exit(0 if all(v >= target for v in vals) else 2)
EOF
RC=$?
set -e
if [ "$RC" -eq 0 ]; then
    echo "Target R2 ($R2_TARGET) reached for all 3 metrics; stopping."
    exit 0
elif [ "$RC" -ne 2 ]; then
    exit "$RC"
fi

"$PY" optimize.py | tee "$ROUND/optimize.txt"
cp candidates.csv "$ROUND/"
"$PY" dse.py add candidates.csv | tee -a "$ROUND/optimize.txt"

IDS=$(tail -n +2 candidates.csv | cut -d, -f1 | paste -sd,)
module --force purge
module load StdEnv/2023
JOB=$(sbatch --parsable --array="$IDS" dse_run.sh)

echo "Submitted designs $IDS as job $JOB" | tee -a "$ROUND/optimize.txt"

if [ "$ROUNDS_LEFT" -eq 0 ] || [ "$ROUNDS_LEFT" -gt 1 ]; then
    NEXT_LEFT=$((ROUNDS_LEFT == 0 ? 0 : ROUNDS_LEFT - 1))
    NEXT=$(sbatch --parsable --dependency=afterany:$JOB --export=ALL,R2_TARGET=$R2_TARGET,ROUNDS_LEFT=$NEXT_LEFT "$SLURM_SUBMIT_DIR/surrogate_round.sh")
    echo "Queued next round as job $NEXT (target R2 >= $R2_TARGET, rounds left: $NEXT_LEFT)" | tee -a "$ROUND/optimize.txt"
else
    echo "Max rounds cap reached before R2 >= $R2_TARGET; final array job $JOB submitted" | tee -a "$ROUND/optimize.txt"
fi
