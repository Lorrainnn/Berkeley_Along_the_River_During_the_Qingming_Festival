#!/bin/bash
# Submit with explicit account, QoS, GPU, CPU, memory, and time arguments.
# Arguments: code checkout, environment root, data workspace, prepared experiment root.
set -euo pipefail
code_root=${1:?Code checkout required}
environment_root=${2:?Environment root required}
data_root=${3:?Data workspace required}
experiment_root=${4:?Prepared experiment root required}
cd "$code_root"
source "$environment_root/bin/activate"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
test -f "$experiment_root/inputs.json"
mkdir -p "$experiment_root/logs"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv \
  > "$experiment_root/logs/gpu-${SLURM_JOB_ID}.csv"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 5 \
  > "$experiment_root/logs/usage-${SLURM_JOB_ID}.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
base_revision=$(python -c \
  'import json, sys; print(json.load(open(sys.argv[1]))["models"]["base_revision"])' \
  "$experiment_root/baseline.json")
python scripts/audit_prompt_tokens.py \
  --audit "$experiment_root/prompt_audit.json" \
  --model stabilityai/stable-diffusion-xl-base-1.0 \
  --cache-dir "$data_root/.cache/huggingface" \
  --revision "$base_revision" \
  --output "$experiment_root/tokens-${SLURM_JOB_ID}.json"
# For a one-render pilot, export VARIANTS=baseline and REGIONS=greek.
for variant in ${VARIANTS:-baseline compact}; do
  case "$variant" in baseline|style_only|compact|compact_negative) ;; *) exit 2 ;; esac
  for region in ${REGIONS:-greek crowd}; do
    case "$region" in
      greek) segments=(2 3 4) ;;
      crowd) segments=(5 6 7) ;;
      *) exit 2 ;;
    esac
    /usr/bin/time -v -o "$experiment_root/logs/$region-$variant-time.txt" \
      python scripts/render_scroll.py \
      --config "$experiment_root/$variant.json" \
      --workspace "$data_root" --segments "${segments[@]}" \
      --output "$experiment_root/renders/$region-$variant" --execute
  done
done
