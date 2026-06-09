# LLM Fine-Tuning Toolkit

> **QLoRA fine-tuning with Axolotl** + **DPO training from scratch** — two
> practical recipes for aligning and customising large language models.

---

## 📂 Repository Structure

```
.
├── axolotl_llama3_1_8b_qlora.yml   # Axolotl config for LLaMA 3.1 8B QLoRA
├── prepare_axolotl_data.py          # Generate sample Alpaca-format dataset
├── run_axolotl.sh                   # One-command Axolotl launcher
├── dpo_from_scratch.py              # DPO training loop implemented from scratch
├── custom_dataset.jsonl             # Sample instruction-tuning dataset (generated)
└── README.md
```

---

## 1 — QLoRA Fine-Tuning with Axolotl

Fine-tune **Meta LLaMA 3.1 8B Instruct** using **QLoRA** (4-bit NF4
quantisation + LoRA adapters) via the
[Axolotl](https://github.com/axolotl-ai-cloud/axolotl) framework.

### Key Configuration

| Parameter | Value |
|-----------|-------|
| Quantisation | 4-bit NF4 (double quant) |
| LoRA rank (r) | 32 |
| LoRA alpha | 64 |
| Target modules | All `nn.Linear` layers |
| Sequence length | 2048 |
| Effective batch size | 16 (micro 2 × grad accum 8) |
| Learning rate | 2 × 10⁻⁴ (cosine schedule) |
| Precision | bf16 + tf32 |

### Quick Start

```bash
# 1. Install Axolotl (requires CUDA)
pip install axolotl[flash-attn]

# 2. Log in to Hugging Face (for gated model access)
huggingface-cli login

# 3. Generate the sample dataset
python prepare_axolotl_data.py

# 4. Launch training
./run_axolotl.sh
# — or directly —
accelerate launch -m axolotl.cli.train axolotl_llama3_1_8b_qlora.yml
```

### Using Your Own Data

Replace the examples in `prepare_axolotl_data.py` (or provide your own
`custom_dataset.jsonl`) following the **Alpaca** format:

```json
{
  "instruction": "Summarise the paragraph.",
  "input": "The Amazon rainforest …",
  "output": "The Amazon rainforest is …"
}
```

---

## 2 — DPO Training From Scratch

A self-contained PyTorch implementation of **Direct Preference Optimization**
([Rafailov et al., NeurIPS 2023](https://arxiv.org/abs/2305.18290)).

No dependency on TRL — the DPO loss is computed explicitly:

```
L_DPO = −𝔼[ log σ( β · (log π_θ(y_w|x) − log π_ref(y_w|x))
                    − β · (log π_θ(y_l|x) − log π_ref(y_l|x)) ) ]
```

### What's Inside

- **Toy preference dataset** — 8 (prompt, chosen, rejected) triples
- **Policy model (π_θ)** — GPT-2 (small, trainable)
- **Reference model (π_ref)** — frozen deep copy of initial policy
- **Explicit DPO loss** — log-probability computation, label masking, reward margins
- **Full training loop** — AdamW, gradient clipping, per-step logging

### Quick Start

```bash
# Create a virtual environment
python3 -m venv .venv && source .venv/bin/activate

# Install dependencies
pip install torch transformers

# Run DPO training
python dpo_from_scratch.py
```

### Expected Output

The training runs 5 epochs on CPU (takes ~2–5 minutes). You should see:
- **Loss** dropping from ~0.69 → near 0
- **Reward margin** (chosen − rejected) increasing from 0 → positive values

```
step    1 │ loss = 0.6730 │ reward margin = +0.0337
step    5 │ loss = 0.4502 │ reward margin = +0.4621
step   10 │ loss = 0.1503 │ reward margin = +1.6538
step   20 │ loss = 0.0116 │ reward margin = +4.4494
✅  DPO training complete!
```

This confirms the policy model is learning to prefer chosen responses over
rejected ones.

---

## Requirements

| Dependency | Version | Purpose |
|------------|---------|---------|
| Python | ≥ 3.10 | Runtime |
| PyTorch | ≥ 2.0 | DPO training |
| Transformers | ≥ 4.40 | Model loading (GPT-2 / LLaMA) |
| Axolotl | latest | QLoRA fine-tuning framework |
| CUDA | ≥ 12.1 | GPU training (Axolotl) |

> **Note**: The DPO script runs on CPU. Axolotl QLoRA training requires a
> CUDA-capable GPU (≥ 24 GB VRAM recommended for 8B models).

---

## References

- [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) — Streamlined LLM fine-tuning
- [QLoRA](https://arxiv.org/abs/2305.14314) — Dettmers et al., 2023
- [DPO](https://arxiv.org/abs/2305.18290) — Rafailov et al., NeurIPS 2023
- [LoRA](https://arxiv.org/abs/2106.09685) — Hu et al., 2021

## License

MIT
