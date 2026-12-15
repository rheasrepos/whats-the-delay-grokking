# v12 width sweep: settings for NYU's Torch cluster. FILL IN the two values marked TODO.
# Nothing here changes the analysis; it only tells SLURM how to run.
# Torch rules (services.rt.nyu.edu, "Submitting jobs on Torch", read Nov 16): every job needs --account; do NOT name a
# partition; ask for a GPU with --gres=gpu:1 and choose its type with --constraint.
export V12_ACCOUNT="TODO_account"            # torch_pr_XXX_XXXXX; run `my_slurm_accounts` on Torch to see yours
export V12_GPU_CONSTRAINT="TODO_constraint"  # GPU type, e.g. 'h200|l40s'. The A100 string is on the Torch spec sheet
                                             # (not confirmed here). Set to "" to accept any GPU type.

# Sweep definition (rule 17 in notes/pipeline.md). Do not edit after the first job is submitted.
V12_WIDTHS=(32 64 128 256 512)   # d_model; d_mlp = 4 * d_model; 1 layer, 4 heads
V12_WDS=(1 3)
V12_SEEDS=(0 1 2)
V12_STEPS=60000
# array index 0..29 -> (width, wd, seed) and the run name w<d>_wd<wd>_s<seed>
v12_decode() {
  local i=$1
  V12_D=${V12_WIDTHS[$((i / 6))]}; V12_WD=${V12_WDS[$(((i % 6) / 3))]}; V12_S=${V12_SEEDS[$((i % 3))]}
  V12_NAME=w${V12_D}_wd${V12_WD}_s${V12_S}
}
# Called at the top of every job: go to the project folder and activate the environment.
v12_env() {
  cd "$SLURM_SUBMIT_DIR"                      # submit from the project folder (the one that holds src/ and runs/)
  source .venv/bin/activate                  # TODO if the cluster uses conda/singularity instead, replace this line
  export MPLBACKEND=Agg                      # no display on compute nodes
  export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
  mkdir -p logs runs notes figures
}
