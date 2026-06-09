<p align="center">
  <img src="https://img.icons8.com/3d-fluency/94/artificial-intelligence.png" width="80" alt="Agentic SLM Toolkit Logo"/>
</p>

<h1 align="center">Agentic SLM Toolkit</h1>

<p align="center">
  <strong>The all-in-one toolkit to build, fine-tune, and deploy custom AI agents from small language models</strong>
</p>

<p align="center">
  <em>Synthesize data&nbsp;&nbsp;·&nbsp;&nbsp;Align with DPO&nbsp;&nbsp;·&nbsp;&nbsp;Run agents locally&nbsp;&nbsp;·&nbsp;&nbsp;Ship via API or Web UI</em>
</p>

<p align="center">
  <a href="https://pypi.org/project/agentic-slm-toolkit/"><img src="https://img.shields.io/badge/pip_install-agentic--slm--toolkit-blue?style=for-the-badge&logo=pypi&logoColor=white" alt="PyPI"></a>&nbsp;
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-≥3.9-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"></a>&nbsp;
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-≥2.1-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"></a>&nbsp;
  <a href="https://huggingface.co/docs/transformers"><img src="https://img.shields.io/badge/🤗_Transformers-≥4.40-FFD21E?style=for-the-badge" alt="Transformers"></a>&nbsp;
  <a href="https://github.com/RavaniRoshan/llm-finetuning-toolkit/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License"></a>&nbsp;
  <a href="https://github.com/RavaniRoshan/llm-finetuning-toolkit/stargazers"><img src="https://img.shields.io/github/stars/RavaniRoshan/llm-finetuning-toolkit?style=for-the-badge&color=yellow" alt="Stars"></a>
</p>

---

## 🎯 Why This Toolkit?

Turn **any small language model** into a **purpose-built AI agent** — from a single repository.

Most fine-tuning tools give you weights. This toolkit gives you a **complete agent factory**: generate synthetic tool-calling data, align the model with DPO to stop hallucinating, wire up real tools via Python decorators, and ship everything behind a production API or a polished Web UI.

| Capability | What you get |
|---|---|
| 🤖 **Agentic Data Engine** | Auto-generate ReAct tool-calling trajectories + DPO preference pairs |
| 📐 **DPO Alignment** | From-scratch DPO training that penalises tool hallucination & malformed JSON |
| 🔧 **QLoRA Fine-Tuning** | 4-bit NF4 quantisation + LoRA on LLaMA 3.1 8B via Axolotl |
| ⚡ **Native Agent Runtime** | `@tool` decorators, auto JSON schemas, local ReAct executor loop |
| 🌐 **Web UI & API** | Premium Chainlit chat playground + OpenAI-compatible FastAPI endpoint |
| 📦 **Installable Package** | `pip install -e .` — CLI commands for every stage of the pipeline |

> **One repo. One `pip install`. From raw NLM to deployed AI agent.**

---

## 📑 Table of Contents

- [Installation](#-installation)
- [Key Features](#-key-features)
- [Architecture](#-architecture)
- [Quick Start](#-quick-start)
- [Detailed Usage](#-detailed-usage)
  - [1. Data Synthesis](#1--agentic-data-synthesis)
  - [2. DPO Alignment](#2--dpo-alignment-training)
  - [3. QLoRA Fine-Tuning](#3--axolotl-qlora-fine-tuning)
  - [4. Agent Runtime](#4--agent-runtime)
  - [5. Serving (API & UI)](#5--serving-api--ui)
- [Project Structure](#-project-structure)
- [Supported Methods & Models](#-supported-methods--models)
- [Hardware Requirements](#-hardware-requirements)
- [Benchmark — DPO Training](#-benchmark--dpo-training)
- [References & Further Reading](#-references--further-reading)
- [Contributing](#-contributing)
- [Citation](#-citation)
- [License](#-license)

---

## 📦 Installation

### Via pip (recommended)

```bash
git clone https://github.com/RavaniRoshan/llm-finetuning-toolkit.git
cd llm-finetuning-toolkit
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

This installs the `agentic-slm-toolkit` package along with all dependencies (`torch`, `transformers`, `gradio`, `fastapi`, `uvicorn`, `pydantic`) and registers the following CLI commands:

| Command | Description |
|---|---|
| `agentic-synthesize` | Generate SFT + DPO training datasets |
| `agentic-train-dpo` | Run DPO alignment training |
| `agentic-chainlit` | Launch the premium Chainlit web UI |
| `agentic-api` | Start the OpenAI-compatible API server |

### Manual (without packaging)

```bash
pip install -r requirements.txt
```

---

## ✨ Key Features

- 🤖 **Agentic Data Engine** — Synthesises complex ReAct tool-calling trajectories and DPO preference pairs for function-calling alignment
- 📐 **Agentic DPO Alignment** — The DPO trainer natively loads `data/agent_dpo_dataset.jsonl`, masking environmental tool observations so the model learns to **think, call tools correctly, and answer** — not to parrot tool outputs
- ⚡ **Native Agent Runtime** — Built-in `@tool` Python decorators, auto-generated JSON schemas, and a local ReAct executor loop
- 🌐 **Web UI & API** — Premium Chainlit chat interface and OpenAI-compatible FastAPI server for drop-in deployment
- 🔧 **QLoRA fine-tuning** — 4-bit NF4 quantisation + LoRA adapters on LLaMA 3.1 8B via [Axolotl](https://github.com/axolotl-ai-cloud/axolotl)
- 📊 **Per-step logging** — Loss, reward margins, and implicit rewards printed every step
- 🗂️ **Mock capabilities** — Test your agent offline via mock tools (`calculator`, `get_weather`) without burning LLM credits
- 📦 **Installable package** — `pip install -e .` with CLI entry points for every pipeline stage

---

## 🏗️ Architecture

### End-to-End Pipeline

```mermaid
flowchart LR
    subgraph SYNTH["🤖 Data Synthesis"]
        S1["agent_data_synthesizer.py"]
        S2["agent_sft_dataset.jsonl"]
        S3["agent_dpo_dataset.jsonl"]
        S1 --> S2
        S1 --> S3
    end

    subgraph TRAIN["📐 Training & Alignment"]
        direction TB
        T1["DPO from Scratch\n(agentic-train-dpo)"]
        T2["QLoRA via Axolotl\n(run_axolotl.sh)"]
    end

    subgraph RUNTIME["⚡ Agent Runtime"]
        R1["@tool Registry\n(tools.py)"]
        R2["ReAct Executor\n(agent_executor.py)"]
        R1 --> R2
    end

    subgraph SERVE["🌐 Serving"]
        V1["Chainlit UI\n(agentic-chainlit)"]
        V2["FastAPI\n(agentic-api)"]
    end

    S3 --> T1
    S2 --> T2
    T1 --> R2
    T2 --> R2
    R2 --> V1
    R2 --> V2

    style SYNTH fill:#1a1a2e,stroke:#e94560,color:#eee
    style TRAIN fill:#1a1a2e,stroke:#533483,color:#eee
    style RUNTIME fill:#1a1a2e,stroke:#0f3460,color:#eee
    style SERVE fill:#1a1a2e,stroke:#16697a,color:#eee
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
| `y_w` | Chosen (preferred) response — correct tool call |
| `y_l` | Rejected response — hallucination, wrong tool, or malformed JSON |
| `β` | KL-penalty coefficient (default: 0.1) |

---

## ⚡ Quick Start

### 1. Synthesise Training Data

```bash
agentic-synthesize
# or: python data/agent_data_synthesizer.py
```

Generates `data/agent_sft_dataset.jsonl` (supervised) and `data/agent_dpo_dataset.jsonl` (preference pairs with rejection modes: hallucination, wrong tool, bad JSON, non-existent tool).

### 2. Run DPO Alignment (CPU — no GPU needed)

```bash
agentic-train-dpo
# or: python training/dpo_from_scratch.py
```

Trains GPT-2 on the agentic DPO dataset. The model learns to prefer correct tool calls over hallucinated responses.

### 3. Launch the Web UI

```bash
agentic-chainlit
# or: chainlit run serve/chainlit_ui.py -w
```

Navigate to `http://localhost:8000` — watch the agent think, call tools, and answer in real time.

### 4. Start the API Server

```bash
agentic-api
# or: python serve/api.py
```

OpenAI-compatible endpoint at `http://localhost:8000/v1/chat/completions`.

### 5. QLoRA Fine-Tuning (requires CUDA GPU)

```bash
pip install axolotl[flash-attn]
huggingface-cli login
python data/prepare_axolotl_data.py
./training/run_axolotl.sh
```

---

## 🛠️ Detailed Usage

### 1 — Agentic Data Synthesis

The data engine generates two datasets from 15+ scenario templates and 5 built-in mock tools:

| Dataset | Format | Purpose |
|---|---|---|
| `agent_sft_dataset.jsonl` | ShareGPT multi-turn | SFT: teach the model the ReAct loop |
| `agent_dpo_dataset.jsonl` | Prompt + chosen/rejected | DPO: penalise hallucination & wrong tool calls |

**Rejection modes** in the DPO dataset:
- ❌ Answering without calling any tool (hallucination)
- ❌ Calling the wrong tool
- ❌ Emitting malformed JSON arguments
- ❌ Calling a non-existent tool

### 2 — DPO Alignment Training

The DPO trainer (`training/dpo_from_scratch.py`) now **natively loads** the agentic dataset:

```python
# Automatically resolves to data/agent_dpo_dataset.jsonl
dataset_path = script_dir.parent / "data" / "agent_dpo_dataset.jsonl"
dataset = PreferenceDataset(dataset_path, tokenizer, max_length=MAX_LEN)
```

**Smart label masking:** Tool observations (`tool_response` turns) are masked with `-100` so the model is trained to predict its own thoughts, tool calls, and answers — but never environmental tool outputs.

#### Configurable Hyperparameters

```python
MODEL_NAME = "gpt2"       # swap for any HF causal-LM
BETA       = 0.1          # KL penalty coefficient
LR         = 1e-5         # learning rate
EPOCHS     = 5            # training epochs
MAX_LEN    = 512          # max sequence length (increased for agentic data)
BATCH_SIZE = 2            # micro-batch size
```

### 3 — Axolotl QLoRA Fine-Tuning

Fine-tune **Meta LLaMA 3.1 8B Instruct** using **QLoRA** (4-bit NF4
quantisation + LoRA adapters) via [Axolotl](https://github.com/axolotl-ai-cloud/axolotl).

| Parameter | Value | Notes |
|-----------|-------|-------|
| Quantisation | 4-bit NF4 | Double quant enabled |
| LoRA rank (`r`) | 32 | Higher rank → more capacity |
| LoRA alpha (`α`) | 64 | Scaling factor (2× rank) |
| Target modules | All `nn.Linear` | Full coverage |
| Sequence length | 2048 | With sample packing |
| Effective batch size | 16 | micro=2 × grad_accum=8 |
| Learning rate | 2 × 10⁻⁴ | Cosine schedule with 5% warmup |
| Flash Attention 2 | ✅ | Requires Ampere+ GPU |

### 4 — Agent Runtime

Register custom tools with a single decorator:

```python
from runtime.tools import tool

@tool
def my_api_call(query: str) -> str:
    """Search an external knowledge base."""
    return requests.get(f"https://api.example.com/search?q={query}").text
```

The registry auto-generates JSON schemas and injects them into the system prompt.

### 5 — Serving (API & UI)

| Mode | Command | Endpoint |
|------|---------|----------|
| **Chainlit UI** | `agentic-chainlit` | `http://localhost:8000` |
| **FastAPI** | `agentic-api` | `http://localhost:8000/v1/chat/completions` |

The API is **OpenAI-compatible** — point any LLM client (`openai`, `langchain`, `curl`) at it.

---

## 📂 Project Structure

```
llm-finetuning-toolkit/
├── pyproject.toml                       # 📦 Python package config (pip install -e .)
├── requirements.txt                     # 📦 Dependency list (manual install)
├── config/
│   └── axolotl_llama3_1_8b_qlora.yml   # 🔧 Axolotl training configuration
├── data/
│   ├── agent_data_synthesizer.py       # 🤖 ReAct tool-use data synthesizer
│   ├── agent_sft_dataset.jsonl         # 🗂️ Generated SFT dataset
│   ├── agent_dpo_dataset.jsonl         # 🗂️ Generated DPO preference pairs
│   ├── prepare_axolotl_data.py         # 📦 Legacy Alpaca dataset generator
│   └── custom_dataset.jsonl            # 📝 Custom training data
├── runtime/
│   ├── tools.py                        # 🛠️ @tool decorator & registry
│   └── agent_executor.py              # ⚡ ReAct execution loop + MockModel
├── serve/
│   ├── api.py                          # 🌐 OpenAI-compatible FastAPI backend
│   ├── ui.py                           # 🎨 Legacy Gradio chat playground
│   └── chainlit_ui.py                  # 🎨 Premium Chainlit chat UI
├── training/
│   ├── dpo_from_scratch.py             # 📐 From-scratch DPO (loads agentic data)
│   └── run_axolotl.sh                  # 🚀 One-command Axolotl launcher
├── demo_agent.py                       # 🎮 End-to-end agent demo
├── .gitignore
├── LICENSE
└── README.md
```

---

## 📋 Supported Methods & Models

### Pipeline Stages

| Stage | Script / Command | GPU Required |
|-------|-----------------|:------------:|
| **Data Synthesis** | `agentic-synthesize` | ❌ |
| **DPO Alignment** | `agentic-train-dpo` | ❌ (CPU OK) |
| **QLoRA Fine-Tuning** | `./training/run_axolotl.sh` | ✅ |
| **Agent Runtime** | `python runtime/agent_executor.py` | ❌ |
| **Web UI** | `agentic-chainlit` | ❌ |
| **API Server** | `agentic-api` | ❌ |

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

| Component | QLoRA (Axolotl) | DPO (from scratch) | Data Synthesis / Serving |
|-----------|:---------------:|:-------------------:|:------------------------:|
| **GPU** | NVIDIA ≥ 24 GB VRAM | Not required | Not required |
| **CPU** | 8+ cores | Any modern CPU | Any modern CPU |
| **RAM** | ≥ 32 GB | ≥ 8 GB | ≥ 4 GB |
| **Disk** | ~20 GB | ~2 GB | ~1 GB |
| **CUDA** | ≥ 12.1 | — | — |
| **Estimated time** | ~1–3 hrs | **~2 min** (CPU) | Seconds |

---

## 📊 Benchmark — DPO Training

Results from running `agentic-train-dpo` with the agentic DPO dataset (GPT-2, 18 preference pairs, 5 epochs on CPU):

| Epoch | Avg Loss | Avg Reward Margin | Trend |
|:-----:|:--------:|:-----------------:|:-----:|
| 1 | 0.902 | +0.121 | 🟡 |
| 2 | 0.626 | +0.191 | 🟡 |
| 3 | 0.236 | +1.600 | 🟢 |
| 4 | 0.131 | +2.367 | 🟢 |
| **5** | **0.084** | **+3.032** | ✅ |

> **Key takeaway:** The positive reward margin confirms the model learns to
> prefer correct tool calls over hallucinated, wrong-tool, or malformed-JSON
> responses — exactly the alignment behaviour needed for reliable agents.

---

## 📚 References & Further Reading

### Papers

| Paper | Year | Link |
|-------|:----:|:----:|
| **DPO** — Direct Preference Optimization | 2023 | [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) |
| **QLoRA** — Efficient Fine-Tuning of Quantised LLMs | 2023 | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) |
| **LoRA** — Low-Rank Adaptation of Large Language Models | 2021 | [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) |
| **ReAct** — Synergizing Reasoning and Acting in LLMs | 2022 | [arXiv:2210.03629](https://arxiv.org/abs/2210.03629) |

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
@software{ravani2025agenticslm,
    title   = {Agentic SLM Toolkit: Synthesize, Align, and Deploy Custom AI Agents},
    author  = {Ravani, Roshan},
    year    = {2025},
    url     = {https://github.com/RavaniRoshan/llm-finetuning-toolkit},
    note    = {All-in-one toolkit for building purpose-built AI agents from small language models}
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
