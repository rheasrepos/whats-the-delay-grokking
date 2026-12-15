#!/bin/bash
#SBATCH --job-name=v12_ct
#SBATCH --array=0-29
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm_%x_%A_%a.out
# Stage 4 (GPU): rule-16 cut-then-train for one base run = 8 continuations (2 starts x restart / wu_val / wout_val / wu_2K).
# Same loop as run_v8.sh / run_v10.sh; cut_train_plan.py prints the commands. Resumable (finished runs are skipped).
source slurm/config.sh; v12_env; v12_decode $SLURM_ARRAY_TASK_ID
name=$V12_NAME
# Rule 4 guard: a base run without a clean grok, or whose reference checkpoint precedes it, gets no continuations.
ok=$(python - <<PY
import numpy as np, os, re
d = "runs/$name"; ok = os.path.exists(d + "/laser.npz")
if ok:
    L = np.load(d + "/laser.npz"); tc = L["base_acc/tc"] >= 0.95
    ok = bool(tc.any()) and int(L["ref_step"]) > int(L["step"][np.argmax(tc)])
ok = ok and any(re.match(r"\| %s \| ref " % re.escape("$name"), l) for l in open("notes/v12_key_check.md"))
print("yes" if ok else "no")
PY
)
[ "$ok" = "yes" ] || { echo "$name: no valid reference checkpoint (rule 4); no continuations. Counts as 'not negative' in rule 17."; exit 0; }
export KEY_MD=notes/v12_key_check.md CT_BASES="$name:$V12_WD:$V12_S" CT_EXTRA="--d_model $V12_D --d_mlp $((4 * V12_D))"
python src/cut_train_plan.py | while IFS='|' read -r run cmd; do
  run=$(echo $run)
  [ -f runs/$run/metrics.npz ] && continue
  echo "[$(date)] $run"
  $cmd > logs/$run.log 2>&1 || echo "$run FAILED"
done
echo "[$(date)] done $name"
