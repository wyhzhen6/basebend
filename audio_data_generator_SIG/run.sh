#!/usr/bin/env bash
#SBATCH --job-name=audio_gen
#SBATCH --output=audio_gen.%j.out
#SBATCH --error=audio_gen.%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
##SBATCH --mem=64G

SCRIPT_DIR="/home3/yihao/Research/basebend/audio_data_generator_SIG"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_PATH="${CONFIG_PATH:-$SCRIPT_DIR/synthesizer_config-basebend.yaml}"

if [[ -f "$HOME/.bashrc" ]]; then
    # Needed on the cluster so `conda activate` is available in non-interactive shells.
    source "$HOME/.bashrc"
fi

set -euo pipefail

if command -v conda >/dev/null 2>&1; then
    conda activate audio_data_generator
fi

# Default run: train/val generation using the basebend preset.
# Extra CLI flags are forwarded, for example:
#   bash run.sh --test_mode
#   bash run.sh --max_samples 100 --output_dir /tmp/audio_gen_debug
"$PYTHON_BIN" "$SCRIPT_DIR/generate_data.py" \
    --sig_config "$CONFIG_PATH" \
    "$@"

# Test generation
# bash run.sh --test_mode
