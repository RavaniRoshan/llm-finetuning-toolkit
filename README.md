<p align="center">
  <img src="https://img.icons8.com/3d-fluency/94/artificial-intelligence.png" width="80" alt="LLM Fine-Tuning Toolkit Logo"/>
</p>

<h1 align="center">LLM Fine-Tuning Toolkit</h1>

<p align="center">
  <strong>Production-ready recipes for fine-tuning and aligning large language models</strong>
</p>

<p align="center">
  <em>QLoRA fine-tuning via Axolotl&nbsp;&nbsp;·&nbsp;&nbsp;DPO training from scratch in PyTorch</em>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-≥3.10-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"></a>&nbsp;
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-≥2.0-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"></a>&nbsp;
  <a href="https://huggingface.co/docs/transformers"><img src="https://img.shields.io/badge/🤗_Transformers-≥4.40-FFD21E?style=for-the-badge" alt="Transformers"></a>&nbsp;
  <a href="https://github.com/RavaniRoshan/llm-finetuning-toolkit/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License"></a>&nbsp;
  <a href="https://github.com/RavaniRoshan/llm-finetuning-toolkit/stargazers"><img src="https://img.shields.io/github/stars/RavaniRoshan/llm-finetuning-toolkit?style=for-the-badge&color=yellow" alt="Stars"></a>
</p>

---

## 🎯 Why This Toolkit?

Most tutorials for LLM fine-tuning are either *too abstract* or *buried inside
massive libraries*. This repo gives you **two self-contained, runnable recipes**
that you can study, customise, and ship:

| What | Why it matters |
|------|----------------|
| **Axolotl QLoRA config** | Fine-tune LLaMA 3.1 8B on a **single 24 GB GPU** — change one YAML file, run one command |
| **DPO from scratch** | Understand *exactly* how preference alignment works — no TRL black box, just 300 lines of PyTorch |

> **Zero to fine-tuned model in under 5 minutes** (DPO on CPU) or **one command** (Axolotl on GPU).

---

## 📑 Table of Contents

- [Key Features](#-key-features)
- [Architecture](#-architecture)
- [Benchmark — DPO Training](#-benchmark--dpo-training)
- [Quick Start](#-quick-start)
- [Detailed Usage](#-detailed-usage)
  - [Axolotl QLoRA Fine-Tuning](#1--axolotl-qlora-fine-tuning)
  - [DPO Training From Scratch](#2--dpo-training-from-scratch)
- [Project Structure](#-project-structure)
- [Supported Methods & Models](#-supported-methods--models)
- [Hardware Requirements](#-hardware-requirements)
- [References & Further Reading](#-references--further-reading)
- [Contributing](#-contributing)
- [Citation](#-citation)
- [License](#-license)

---

## ✨ Key Features

- 🤖 **Agentic Data Engine** — Synthesizes complex ReAct tool-calling trajectories and DPO preference pairs for function-calling alignment
- ⚡ **Native Agent Runtime** — Built-in `@tool` python decorators, auto-generated JSON schemas, and a local executor loop
- 🌐 **Web UI & API** — Premium Gradio chat interface and OpenAI-compatible FastAPI server for drop-in deployment
- 🔧 **QLoRA fine-tuning** — 4-bit NF4 quantisation + LoRA adapters on LLaMA 3.1 8B via [Axolotl](https://github.com/axolotl-ai-cloud/axolotl)
- 📐 **DPO from first principles** — explicit loss computation matching the [original paper](https://arxiv.org/abs/2305.18290), no TRL dependency
- 📊 **Per-step logging** — loss, reward margins, and implicit rewards printed every step
- 🗂️ **Mock capabilities** — Test your agent offline via mock tools (`calculator`, `get_weather`) without burning LLM credits

---

## 🏗️ Architecture

### Training Pipeline Overview

```mermaid
flowchart LR
    subgraph DATA["📦 Data Preparation"]
        D1["prepare_axolotl_data.py"]
        D2["custom_dataset.jsonl"]
        D1 --> D2
    end

    subgraph QLORA["🔧 QLoRA Fine-Tuning"]
        Q1["axolotl_llama3_1_8b_qlora.yml"]
        Q2["LLaMA 3.1 8B\n(4-bit NF4)"]
        Q3["LoRA Adapters\n(r=32, α=64)"]
        Q1 --> Q2 --> Q3
    end

    subgraph DPO["📐 DPO Training"]
        P1["Preference\nDataset"]
        P2["Policy Model\nπ_θ (GPT-2)"]
        P3["Reference Model\nπ_ref (frozen)"]
        P4["DPO Loss\n−log σ(β·Δ)"]
        P1 --> P2
        P1 --> P3
        P2 --> P4
        P3 --> P4
    end

    D2 --> Q1
    P4 -->|"backprop"| P2

    style DATA fill:#1a1a2e,stroke:#e94560,color:#eee
    style QLORA fill:#1a1a2e,stroke:#0f3460,color:#eee
    style DPO fill:#1a1a2e,stroke:#533483,color:#eee
```

### DPO Loss Function

The DPO objective directly optimises the policy using preference pairs — no
reward model needed:

```
L_DPO = −𝔼[ log σ( β · [ log π_θ(y_w|x) − log π_ref(y_w|x) ]
                      − β · [ log π_θ(y_l|x) − log π_ref(y_l|x) ] ) ]
```

| Symbol | Meaning |
|--------|---------|
| `π_θ` | Policy model (trainable) |
| `π_ref` | Reference model (frozen copy of initial π_θ) |
| `y_w` | Chosen (preferred) response |
| `y_l` | Rejected response |
| `β` | KL-penalty coefficient (default: 0.1) |

---

## 📊 Benchmark — DPO Training

Results from running `dpo_from_scratch.py` on CPU (GPT-2, 8 preference pairs,
5 epochs):

| Epoch | Avg Loss | Avg Reward Margin | Trend |
|:-----:|:--------:|:-----------------:|:-----:|
| 1 | 1.069 | −0.502 | 🔴 |
| 2 | 0.626 | +0.191 | 🟡 |
| 3 | 0.236 | +1.600 | 🟢 |
| 4 | 0.131 | +2.367 | 🟢 |
| **5** | **0.084** | **+3.032** | ✅ |

<details>
<summary><strong>📋 Full per-step training log</strong></summary>

```
step    1 │ loss = 0.5346 │ reward margin = +0.3558
step    2 │ loss = 1.8980 │ reward margin = -1.7099
step    3 │ loss = 1.3037 │ reward margin = -0.9865
step    4 │ loss = 0.5415 │ reward margin = +0.3339
step    5 │ loss = 0.6268 │ reward margin = +0.1645
step    6 │ loss = 0.4650 │ reward margin = +0.5375
step    7 │ loss = 0.8785 │ reward margin = -0.3364
step    8 │ loss = 0.5335 │ reward margin = +0.3990
step    9 │ loss = 0.0701 │ reward margin = +2.6223
step   10 │ loss = 0.4667 │ reward margin = +0.7310
step   11 │ loss = 0.1667 │ reward margin = +1.7171
step   12 │ loss = 0.2394 │ reward margin = +1.3296
step   13 │ loss = 0.0825 │ reward margin = +2.4539
step   14 │ loss = 0.3374 │ reward margin = +0.9262
step   15 │ loss = 0.0618 │ reward margin = +2.9623
step   16 │ loss = 0.0431 │ reward margin = +3.1262
step   17 │ loss = 0.0328 │ reward margin = +3.5013
step   18 │ loss = 0.1320 │ reward margin = +2.2228
step   19 │ loss = 0.0116 │ reward margin = +4.4494
step   20 │ loss = 0.1594 │ reward margin = +1.9560
✅  DPO training complete!
```

</details>

> **Key takeaway:** Loss decreased **12.7×** (1.069 → 0.084) and reward margin
> flipped from **−0.50 to +3.03**, confirming the policy successfully learned to
> prefer chosen responses.

---

## ⚡ Quick Start

### Web UI (Gradio Playground)

Interact with your fine-tuned ReAct Agent through a premium web interface.

```bash
git clone https://github.com/RavaniRoshan/llm-finetuning-toolkit.git
cd llm-finetuning-toolkit
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python serve/ui.py
```
*Navigate to `http://localhost:7860` in your browser.*

### API Server (OpenAI-Compatible)

Launch a standard `/v1/chat/completions` REST API to serve your agent.

```bash
python serve/api.py
```
*Server runs on `http://localhost:8000`. You can point any standard LLM tooling to this endpoint.*

### DPO (runs on CPU — no GPU needed)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch transformers
python training/dpo_from_scratch.py
```

### Axolotl QLoRA (requires CUDA GPU)

```bash
pip install axolotl[flash-attn]
huggingface-cli login
python data/prepare_axolotl_data.py
./training/run_axolotl.sh
```

---

## 🛠️ Detailed Usage

### 1 — Axolotl QLoRA Fine-Tuning

Fine-tune **Meta LLaMA 3.1 8B Instruct** using **QLoRA** (4-bit NF4
quantisation + LoRA adapters) via the
[Axolotl](https://github.com/axolotl-ai-cloud/axolotl) framework.

#### Configuration at a Glance

| Parameter | Value | Notes |
|-----------|-------|-------|
| Quantisation | 4-bit NF4 | Double quant enabled for extra VRAM savings |
| LoRA rank (`r`) | 32 | Higher rank → more capacity |
| LoRA alpha (`α`) | 64 | Scaling factor (2× rank) |
| Target modules | All `nn.Linear` | Full coverage of attention + MLP layers |
| Sequence length | 2048 | With sample packing enabled |
| Effective batch size | 16 | micro=2 × grad_accum=8 |
| Learning rate | 2 × 10⁻⁴ | Cosine schedule with 5% warmup |
| Precision | bf16 + tf32 | Mixed precision for speed |
| Gradient checkpointing | ✅ | Saves ~40% VRAM at ~20% speed cost |
| Flash Attention 2 | ✅ | Requires Ampere+ GPU |

#### Using Your Own Data

Replace the sample data with your own `custom_dataset.jsonl` in **Alpaca** format:

```json
{
  "instruction": "Summarise the paragraph.",
  "input": "The Amazon rainforest spans nine countries …",
  "output": "The Amazon rainforest is the world's largest tropical rainforest …"
}
```

> **Tip:** Set `type: sharegpt` in the YAML config if you prefer the
> multi-turn conversation format instead.

---

### 2 — DPO Training From Scratch

A self-contained PyTorch implementation of **Direct Preference Optimization**
([Rafailov et al., NeurIPS 2023](https://arxiv.org/abs/2305.18290)) — zero
dependency on TRL or any alignment library.

#### What's Inside

| Component | Implementation |
|-----------|---------------|
| **Dataset** | 8 hand-crafted (prompt, chosen, rejected) triples |
| **Policy model (π_θ)** | GPT-2 (124M params, trainable) |
| **Reference model (π_ref)** | Frozen `deepcopy` of initial policy |
| **Log-prob computation** | Per-token log-softmax with label masking (−100 for prompt tokens) |
| **DPO loss** | Explicit `−log σ(β · Δ)` — matches the paper exactly |
| **Optimiser** | AdamW with gradient clipping (max norm = 1.0) |
| **Logging** | Per-step: loss, reward margin, implicit rewards (chosen & rejected) |

#### Configurable Hyperparameters

Edit the constants at the top of `dpo_from_scratch.py`:

```python
MODEL_NAME = "gpt2"       # swap for any HF causal-LM
BETA       = 0.1          # KL penalty coefficient
LR         = 1e-5         # learning rate
EPOCHS     = 5            # training epochs
MAX_LEN    = 128           # max sequence length
BATCH_SIZE = 2            # micro-batch size
```

---

## 📂 Project Structure

```
llm-finetuning-toolkit/
├── config/
│   └── axolotl_llama3_1_8b_qlora.yml   # 🔧 Axolotl training configuration
├── data/
│   ├── prepare_axolotl_data.py         # 📦 Legacy Alpaca dataset generator
│   ├── agent_data_synthesizer.py       # 🤖 [NEW] ReAct tool-use data synthesizer
│   ├── agent_sft_dataset.jsonl         # 🗂️ Generated tool-calling SFT dataset
│   └── agent_dpo_dataset.jsonl         # 🗂️ Generated tool-calling DPO dataset
├── runtime/
│   ├── tools.py                        # 🛠️ Local tool registry & schemas
│   └── agent_executor.py               # ⚡ Native ReAct execution loop
├── serve/
│   ├── api.py                          # 🌐 [NEW] OpenAI-compatible FastAPI backend
│   └── ui.py                           # 🎨 [NEW] Premium Gradio Chat Playground
├── training/
│   ├── run_axolotl.sh                  # 🚀 One-command Axolotl launcher
│   └── dpo_from_scratch.py             # 📐 From-scratch DPO training loop
├── demo_agent.py                       # 🎮 Unified end-to-end agent demo
├── requirements.txt                    # 📦 Python dependencies
├── .gitignore                          # Git exclusions
└── README.md                           # You are here
```

---

## 📋 Supported Methods & Models

### Training Methods

| Method | Type | Script | GPU Required |
|--------|------|--------|:------------:|
| **Web UI** | Gradio Dashboard | `serve/ui.py` | ❌ |
| **API Backend** | FastAPI Server | `serve/api.py` | ❌ |
| **Agentic Synthesis** | Tool-use generation | `data/agent_data_synthesizer.py` | ❌ |
| **Agent Runtime** | Local execution loop | `runtime/agent_executor.py` | ❌ |
| **QLoRA** (4-bit + LoRA) | Supervised Fine-Tuning | `config/axolotl_llama3_1_8b_qlora.yml` | ✅ |
| **DPO** (Direct Preference Optimization) | Preference Alignment | `training/dpo_from_scratch.py` | ❌ (CPU OK) |

### Model Compatibility

| Model | QLoRA | DPO | Notes |
|-------|:-----:|:---:|-------|
| **LLaMA 3.1 8B** | ✅ | ✅ | Primary target; config tuned for this model |
| **LLaMA 3.1 70B** | ✅ | ⚠️ | QLoRA works; DPO needs multi-GPU |
| **Mistral 7B** | ✅ | ✅ | Change `base_model` in YAML |
| **GPT-2** | — | ✅ | Default for DPO demo (runs on CPU) |
| **Any HF CausalLM** | ✅ | ✅ | Swap `base_model` / `MODEL_NAME` |

---

## 💻 Hardware Requirements

| Component | QLoRA (Axolotl) | DPO (from scratch) |
|-----------|:---------------:|:-------------------:|
| **GPU** | NVIDIA ≥ 24 GB VRAM (A100, RTX 4090, etc.) | Not required |
| **CPU** | 8+ cores recommended | Any modern CPU |
| **RAM** | ≥ 32 GB | ≥ 8 GB |
| **Disk** | ~20 GB (model + checkpoints) | ~2 GB (GPT-2 weights) |
| **CUDA** | ≥ 12.1 | — |
| **Estimated time** | ~1–3 hrs (8B, 3 epochs) | **~2 min** (CPU) |

---

## 📚 References & Further Reading

### Papers

| Paper | Year | Link |
|-------|:----:|:----:|
| **DPO** — Direct Preference Optimization | 2023 | [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) |
| **QLoRA** — Efficient Fine-Tuning of Quantised LLMs | 2023 | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) |
| **LoRA** — Low-Rank Adaptation of Large Language Models | 2021 | [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) |

### Tools & Frameworks

| Project | Description |
|---------|-------------|
| [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) | Streamlined LLM fine-tuning framework |
| [Hugging Face TRL](https://github.com/huggingface/trl) | Transformer Reinforcement Learning library |
| [Unsloth](https://github.com/unslothai/unsloth) | 2× faster fine-tuning with 70% less VRAM |
| [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | Unified fine-tuning for 100+ models |

---

## 🤝 Contributing

Contributions are welcome! Whether it's a bug fix, new training recipe, or
documentation improvement:

1. 🍴 **Fork** the repository
2. 🌿 **Create** a feature branch (`git checkout -b feat/amazing-feature`)
3. ✅ **Commit** your changes (`git commit -m 'feat: add amazing feature'`)
4. 📤 **Push** to the branch (`git push origin feat/amazing-feature`)
5. 🔁 **Open** a Pull Request

- 🐛 Report bugs via [GitHub Issues](https://github.com/RavaniRoshan/llm-finetuning-toolkit/issues)
- 💡 Request features via [GitHub Discussions](https://github.com/RavaniRoshan/llm-finetuning-toolkit/discussions)

---

## 📝 Citation

If you find this toolkit useful in your research or projects, please consider
citing:

```bibtex
@software{ravani2025llmfinetuning,
    title   = {LLM Fine-Tuning Toolkit: QLoRA + DPO From Scratch},
    author  = {Ravani, Roshan},
    year    = {2025},
    url     = {https://github.com/RavaniRoshan/llm-finetuning-toolkit},
    note    = {Production-ready recipes for fine-tuning and aligning LLMs}
}
```

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE)
file for details.

---

<p align="center">
  <sub>Built with ❤️ for the open-source AI/ML community</sub>
</p>
