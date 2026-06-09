#!/usr/bin/env python3
"""
dpo_from_scratch.py
===================
A **from-scratch** implementation of Direct Preference Optimization (DPO)
using PyTorch and Hugging Face Transformers.

Reference paper:
    Rafailov et al., "Direct Preference Optimization:
    Your Language Model Is Secretly a Reward Model", NeurIPS 2023.

Overview
--------
* **Policy model (π_θ)** : a GPT-2 model whose weights we update.
* **Reference model (π_ref)** : a *frozen* copy of the initial policy.
* **Dataset** : a toy preference dataset of (prompt, chosen, rejected) triples.
* **Loss** : the DPO objective computed explicitly — no TRL dependency.

    L_DPO = -E[ log σ( β · (log π_θ(y_w|x) - log π_ref(y_w|x))
                       - β · (log π_θ(y_l|x) - log π_ref(y_l|x)) ) ]

Run
---
    pip install torch transformers
    python dpo_from_scratch.py
"""

from __future__ import annotations

import copy
import json
import textwrap
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  1. CONFIGURATION                                                      ║
# ╚══════════════════════════════════════════════════════════════════════════╝

MODEL_NAME: str = "gpt2"          # small enough to train on CPU / single GPU
BETA: float = 0.1                 # KL penalty coefficient
LR: float = 1e-5                  # learning rate
EPOCHS: int = 5                   # training epochs
MAX_LEN: int = 512                # max token length per sequence
BATCH_SIZE: int = 2               # micro-batch size
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  2. TOY PREFERENCE DATASET                                             ║
# ╚══════════════════════════════════════════════════════════════════════════╝

# Each entry: (prompt, chosen_response, rejected_response)
RAW_PREFERENCES: list[tuple[str, str, str]] = [
    (
        "Explain gravity in simple terms.",
        "Gravity is the force that pulls objects toward each other. The Earth's gravity keeps us on the ground and causes things to fall when dropped.",
        "Gravity is a quantum field theoretic phenomenon arising from the curvature of spacetime manifolds as described by Einstein's field equations in general relativity.",
    ),
    (
        "How do I make scrambled eggs?",
        "Crack two eggs into a bowl, whisk them with a pinch of salt, pour into a buttered pan over medium heat, and gently stir until just set. Serve immediately.",
        "Eggs are a staple food product derived from avian species, primarily Gallus gallus domesticus.",
    ),
    (
        "What is Python?",
        "Python is a popular, beginner-friendly programming language known for its clean syntax. It is widely used in web development, data science, and automation.",
        "Python is named after Monty Python. It was created in 1991. Guido van Rossum made it. It uses indentation.",
    ),
    (
        "Tell me a fun fact about space.",
        "A day on Venus is longer than a year on Venus! It takes Venus 243 Earth days to rotate once but only 225 Earth days to orbit the Sun.",
        "Space is big. Really, really big. It has stars and planets and other things floating around in it.",
    ),
    (
        "What is machine learning?",
        "Machine learning is a subset of AI where algorithms learn patterns from data to make predictions or decisions without being explicitly programmed for each case.",
        "Machine learning is when computers learn things. It uses data. There are many types. It is very complex and hard to explain.",
    ),
    (
        "Why is the sky blue?",
        "Sunlight is made of many colours. When it enters the atmosphere, shorter blue wavelengths scatter more than other colours because of tiny air molecules — so we see blue overhead.",
        "The sky is blue due to Rayleigh scattering of electromagnetic radiation in the 450–495 nm wavelength range by diatomic nitrogen and oxygen molecules.",
    ),
    (
        "How does a car engine work?",
        "A car engine converts fuel into motion through a cycle: it draws in air and fuel, compresses the mixture, ignites it with a spark, and uses the resulting expansion to push pistons that turn the wheels.",
        "Internal combustion engines utilise the Otto thermodynamic cycle, involving isentropic compression, isochoric heat addition, isentropic expansion, and isochoric heat rejection.",
    ),
    (
        "Recommend a good book.",
        "I'd recommend 'Atomic Habits' by James Clear. It is a practical guide to building good habits and breaking bad ones, full of actionable strategies backed by science.",
        "Books are good. You should read more. There are many genres. Fiction is one. Non-fiction is another. Libraries have books.",
    ),
]


class PreferenceDataset(Dataset):
    """PyTorch Dataset wrapping preference pairs from agent_dpo_dataset.jsonl."""

    def __init__(
        self,
        filepath: str | Path | None,
        tokenizer: AutoTokenizer,
        max_length: int = MAX_LEN,
    ) -> None:
        self.examples: list[dict] = []
        self.tokenizer = tokenizer
        self.max_length = max_length

        if filepath and Path(filepath).exists():
            print(f"Loading Agentic DPO dataset from {filepath} ...")
            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.examples.append(json.loads(line))
        else:
            print("Warning: DPO dataset file not found. Using fallback toy preferences.")
            for p, c, r in RAW_PREFERENCES:
                self.examples.append({
                    "prompt": [{"role": "user", "value": p}],
                    "chosen": [{"role": "assistant", "value": c}],
                    "rejected": [{"role": "assistant", "value": r}]
                })

    def __len__(self) -> int:
        return len(self.examples)

    def _format_turn(self, turn: dict) -> str:
        role = turn["role"]
        val = turn.get("value") or turn.get("content") or ""
        if role == "system":
            return f"<system>\n{val}\n</system>\n"
        elif role == "user":
            return f"<user>\n{val}\n</user>\n"
        elif role == "thought":
            return f"<thought>{val}</thought>\n"
        elif role == "tool_call":
            return f"<tool_call>{val}</tool_call>\n"
        elif role == "tool_response" or role == "observation":
            return f"<observation>{val}</observation>\n"
        elif role == "assistant":
            return f"<answer>{val}</answer>\n"
        return f"{val}\n"

    def _tokenize(self, prompt_turns: list[dict], response_turns: list[dict]) -> dict[str, torch.Tensor]:
        input_ids = []
        labels = []

        if self.tokenizer.bos_token_id is not None:
            input_ids.append(self.tokenizer.bos_token_id)
            labels.append(-100)

        # Tokenise prompt turns
        for turn in prompt_turns:
            formatted = self._format_turn(turn)
            ids = self.tokenizer.encode(formatted, add_special_tokens=False)
            input_ids.extend(ids)
            labels.extend([-100] * len(ids))

        # Tokenise response turns
        for turn in response_turns:
            formatted = self._format_turn(turn)
            ids = self.tokenizer.encode(formatted, add_special_tokens=False)
            input_ids.extend(ids)
            if turn["role"] in ("tool_response", "observation"):
                # Mask environmental tool observations so the model is not trained to predict them
                labels.extend([-100] * len(ids))
            else:
                # Train on agent's thoughts, tool calls, and answers
                labels.extend(ids)

        # Truncate
        if len(input_ids) > self.max_length:
            input_ids = input_ids[:self.max_length]
            labels = labels[:self.max_length]

        attention_mask = [1] * len(input_ids)

        # Pad
        pad_len = self.max_length - len(input_ids)
        input_ids += [self.tokenizer.pad_token_id] * pad_len
        attention_mask += [0] * pad_len
        labels += [-100] * pad_len

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ex = self.examples[idx]
        chosen = self._tokenize(ex["prompt"], ex["chosen"])
        rejected = self._tokenize(ex["prompt"], ex["rejected"])

        return {
            "chosen_input_ids": chosen["input_ids"],
            "chosen_attention_mask": chosen["attention_mask"],
            "chosen_labels": chosen["labels"],
            "rejected_input_ids": rejected["input_ids"],
            "rejected_attention_mask": rejected["attention_mask"],
            "rejected_labels": rejected["labels"],
        }


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  3. LOG-PROBABILITY HELPERS                                            ║
# ╚══════════════════════════════════════════════════════════════════════════╝


def compute_log_probs(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,        # (B, T)
    attention_mask: torch.Tensor,    # (B, T)
    labels: torch.Tensor,           # (B, T) — with -100 for masked positions
) -> torch.Tensor:
    """Return per-example *sum* of log-probabilities over the response tokens.

    We sum (not average) because DPO works with total log-probability of the
    response given the prompt: log π(y|x) = Σ_t log π(y_t | x, y_{<t}).
    """
    with torch.no_grad() if not model.training else torch.enable_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # (B, T, V)

    # Shift so token t predicts token t+1
    shift_logits = logits[:, :-1, :].contiguous()   # (B, T-1, V)
    shift_labels = labels[:, 1:].contiguous()        # (B, T-1)

    # Per-token log-probabilities
    log_probs = F.log_softmax(shift_logits, dim=-1)  # (B, T-1, V)
    token_log_probs = log_probs.gather(
        dim=-1, index=shift_labels.clamp(min=0).unsqueeze(-1)
    ).squeeze(-1)  # (B, T-1)

    # Mask out prompt and padding tokens (where label == -100)
    mask = (shift_labels != -100).float()
    per_example_log_prob = (token_log_probs * mask).sum(dim=-1)  # (B,)

    return per_example_log_prob


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  4. DPO LOSS                                                           ║
# ╚══════════════════════════════════════════════════════════════════════════╝


def dpo_loss(
    policy_chosen_logps: torch.Tensor,     # (B,)
    policy_rejected_logps: torch.Tensor,   # (B,)
    ref_chosen_logps: torch.Tensor,        # (B,)
    ref_rejected_logps: torch.Tensor,      # (B,)
    beta: float = BETA,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the DPO loss as defined in the original paper.

    L = -E[ log σ( β · [ (log π_θ(y_w|x) - log π_ref(y_w|x))
                        - (log π_θ(y_l|x) - log π_ref(y_l|x)) ] ) ]

    Returns
    -------
    loss     : scalar — mean DPO loss over the batch
    rewards_chosen   : (B,) — implicit reward for chosen completions
    rewards_rejected : (B,) — implicit reward for rejected completions
    """
    # Implicit reward:  r(x, y) = β · (log π_θ(y|x) - log π_ref(y|x))
    rewards_chosen = beta * (policy_chosen_logps - ref_chosen_logps)
    rewards_rejected = beta * (policy_rejected_logps - ref_rejected_logps)

    # DPO loss = -log σ(reward_chosen - reward_rejected)
    logits = rewards_chosen - rewards_rejected              # (B,)
    loss = -F.logsigmoid(logits).mean()

    return loss, rewards_chosen.detach(), rewards_rejected.detach()


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  5. TRAINING LOOP                                                      ║
# ╚══════════════════════════════════════════════════════════════════════════╝


def main() -> None:
    print(textwrap.dedent(f"""\
        ╔══════════════════════════════════════════════════════════╗
        ║  DPO Training — From Scratch                            ║
        ╠══════════════════════════════════════════════════════════╣
        ║  Model      : {MODEL_NAME:<40s}  ║
        ║  Device     : {DEVICE:<40s}  ║
        ║  β (beta)   : {BETA:<40}  ║
        ║  LR         : {LR:<40}  ║
        ║  Epochs     : {EPOCHS:<40}  ║
        ║  Batch size : {BATCH_SIZE:<40}  ║
        ╚══════════════════════════════════════════════════════════╝
    """))

    # ── Tokenizer ──────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Models ─────────────────────────────────────────────────────────────
    print("Loading policy model …")
    policy_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(DEVICE)
    policy_model.config.pad_token_id = tokenizer.pad_token_id

    print("Creating frozen reference model (deep copy) …")
    ref_model = copy.deepcopy(policy_model)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False

    # ── Dataset & Dataloader ───────────────────────────────────────────────
    script_dir = Path(__file__).resolve().parent
    dataset_path = script_dir.parent / "data" / "agent_dpo_dataset.jsonl"
    dataset = PreferenceDataset(dataset_path, tokenizer, max_length=MAX_LEN)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    print(f"Dataset size : {len(dataset)} preference pairs")
    print(f"Batches/epoch: {len(dataloader)}")

    # ── Optimizer ──────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=LR)

    # ── Training ───────────────────────────────────────────────────────────
    global_step = 0
    for epoch in range(1, EPOCHS + 1):
        policy_model.train()
        epoch_loss = 0.0
        epoch_reward_margin = 0.0

        for batch in dataloader:
            # Move batch to device
            chosen_ids = batch["chosen_input_ids"].to(DEVICE)
            chosen_mask = batch["chosen_attention_mask"].to(DEVICE)
            chosen_labels = batch["chosen_labels"].to(DEVICE)
            rejected_ids = batch["rejected_input_ids"].to(DEVICE)
            rejected_mask = batch["rejected_attention_mask"].to(DEVICE)
            rejected_labels = batch["rejected_labels"].to(DEVICE)

            # ── Forward: policy model ──────────────────────────────────────
            policy_chosen_logps = compute_log_probs(
                policy_model, chosen_ids, chosen_mask, chosen_labels
            )
            policy_rejected_logps = compute_log_probs(
                policy_model, rejected_ids, rejected_mask, rejected_labels
            )

            # ── Forward: reference model (no grad) ─────────────────────────
            with torch.no_grad():
                ref_chosen_logps = compute_log_probs(
                    ref_model, chosen_ids, chosen_mask, chosen_labels
                )
                ref_rejected_logps = compute_log_probs(
                    ref_model, rejected_ids, rejected_mask, rejected_labels
                )

            # ── DPO loss ───────────────────────────────────────────────────
            loss, rew_chosen, rew_rejected = dpo_loss(
                policy_chosen_logps,
                policy_rejected_logps,
                ref_chosen_logps,
                ref_rejected_logps,
                beta=BETA,
            )

            # ── Backward & step ────────────────────────────────────────────
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_norm=1.0)
            optimizer.step()

            # ── Logging ────────────────────────────────────────────────────
            global_step += 1
            margin = (rew_chosen - rew_rejected).mean().item()
            epoch_loss += loss.item()
            epoch_reward_margin += margin

            print(
                f"  step {global_step:>4d} │ "
                f"loss = {loss.item():.4f} │ "
                f"reward margin = {margin:+.4f} │ "
                f"r_chosen = {rew_chosen.mean().item():+.4f}  "
                f"r_rejected = {rew_rejected.mean().item():+.4f}"
            )

        # ── Epoch summary ─────────────────────────────────────────────────
        n_batches = len(dataloader)
        avg_loss = epoch_loss / n_batches
        avg_margin = epoch_reward_margin / n_batches
        print(
            f"\n{'─'*60}\n"
            f"  Epoch {epoch}/{EPOCHS} │ "
            f"avg loss = {avg_loss:.4f} │ "
            f"avg reward margin = {avg_margin:+.4f}\n"
            f"{'─'*60}\n"
        )

    # ── Summary ────────────────────────────────────────────────────────────
    print("✅  DPO training complete!")
    print(
        "The policy model has been updated to prefer 'chosen' responses "
        "over 'rejected' ones, as indicated by the increasing reward margin."
    )


if __name__ == "__main__":
    main()
