#!/usr/bin/env bash
# ============================================================================
# run_axolotl.sh — Launch Axolotl QLoRA fine-tuning for LLaMA 3.1 8B
# ============================================================================
# Prerequisites:
#   1. Python ≥ 3.10 with a working CUDA environment
#   2. Axolotl installed:   pip install axolotl[flash-attn]
#   3. HuggingFace login:   huggingface-cli login
#   4. data/custom_dataset.jsonl present
#      (generate it with: python data/prepare_axolotl_data.py)
# ============================================================================
set -euo pipefail

# Resolve paths relative to repo root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

CONFIG="$REPO_ROOT/config/axolotl_llama3_1_8b_qlora.yml"
DATASET="$REPO_ROOT/data/custom_dataset.jsonl"

# ── Sanity checks ──────────────────────────────────────────────────────────
if [[ ! -f "$CONFIG" ]]; then
    echo "❌  Config file not found: $CONFIG"
    exit 1
fi

if [[ ! -f "$DATASET" ]]; then
    echo "⚠️   Dataset not found. Generating sample data …"
    python "$REPO_ROOT/data/prepare_axolotl_data.py"
fi

echo "──────────────────────────────────────────────────────────"
echo " Axolotl QLoRA — LLaMA 3.1 8B"
echo " Config : $CONFIG"
echo " Dataset: $DATASET"
echo "──────────────────────────────────────────────────────────"

# ── (Optional) Pre-process / tokenise the dataset ──────────────────────────
# Uncomment the next line to pre-tokenise before training. This is useful
# when you want to validate the data or run on spot instances.
# accelerate launch -m axolotl.cli.preprocess "$CONFIG"

# ── Launch training ────────────────────────────────────────────────────────
accelerate launch -m axolotl.cli.train "$CONFIG"

echo ""
echo "✅  Training complete. Adapter saved to ./outputs/llama31-8b-qlora"
