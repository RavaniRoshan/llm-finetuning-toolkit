#!/usr/bin/env python3
"""Agentic SLM Toolkit — Chainlit Chat UI.

A premium, ChatGPT-like interface for interacting with the ReAct agent.
Each reasoning step (thought → tool call → observation → answer) is rendered
as an expandable Chainlit Step, giving full observability into the agent's
decision-making process.

Usage::

    chainlit run serve/chainlit_ui.py -w
    # or via the CLI entry point:
    agentic-chainlit
"""

from __future__ import annotations

import json
import re
import sys
import os

import chainlit as cl

# ---------------------------------------------------------------------------
# Add repo root to path so we can import runtime modules
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from runtime.agent_executor import MockModel, scenarios  # noqa: E402
from runtime.tools import registry  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers — parse the XML-tagged model output
# ---------------------------------------------------------------------------

def _parse_thought(text: str) -> str | None:
    m = re.search(r"<thought>(.*?)</thought>", text, re.DOTALL)
    return m.group(1).strip() if m else None


def _parse_tool_call(text: str) -> dict | None:
    m = re.search(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            return None
    return None


def _parse_answer(text: str) -> str | None:
    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return m.group(1).strip() if m else None


# ---------------------------------------------------------------------------
# Chainlit lifecycle hooks
# ---------------------------------------------------------------------------

@cl.on_chat_start
async def on_start():
    """Initialise session state and send a welcome message."""
    # Store a fresh MockModel per session so state doesn't leak
    cl.user_session.set("model", MockModel(scenarios))

    # Build a tools overview for the welcome message
    tool_lines = []
    for schema in registry.schemas.values():
        params = ", ".join(
            f"`{p}`" for p in schema["parameters"].get("properties", {})
        )
        tool_lines.append(f"- **{schema['name']}**({params}) — {schema['description']}")
    tools_md = "\n".join(tool_lines)

    await cl.Message(
        content=(
            "## 🤖 Agentic SLM Toolkit\n\n"
            "Welcome! I'm a **ReAct agent** that can reason step-by-step "
            "and call tools to answer your questions.\n\n"
            "### 🛠️ Available Tools\n"
            f"{tools_md}\n\n"
            "---\n"
            "*Try asking:*\n"
            + "\n".join(f"- {q}" for q in scenarios.keys())
        ),
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    """Run the ReAct agent loop, rendering each step as a Chainlit Step."""
    model: MockModel = cl.user_session.get("model")
    # Reset the model state for a fresh conversation
    model.state = {q: 0 for q in model.scenarios}

    messages = [
        {"role": "system", "content": registry.to_system_prompt()},
        {"role": "user", "content": message.content},
    ]

    max_iterations = 10
    iteration = 0

    while iteration < max_iterations:
        # ── Get model response ─────────────────────────────────────────
        response_text = model(messages)
        messages.append({"role": "assistant", "content": response_text})

        # ── Parse: Thought ─────────────────────────────────────────────
        thought = _parse_thought(response_text)
        if thought:
            async with cl.Step(name="💭 Reasoning", type="llm") as step:
                step.output = thought

        # ── Parse: Tool Call ───────────────────────────────────────────
        tool_data = _parse_tool_call(response_text)
        if tool_data:
            tool_name = tool_data.get("name", "unknown")
            tool_args = tool_data.get("arguments", {})

            async with cl.Step(
                name=f"🔧 {tool_name}",
                type="tool",
            ) as step:
                step.input = json.dumps(tool_args, indent=2)

                # Execute the tool
                result = registry.execute(tool_name, tool_args)
                step.output = result

            # Feed the observation back to the model
            messages.append({
                "role": "tool_response",
                "content": f"<observation>{result}</observation>",
            })

        # ── Parse: Final Answer ────────────────────────────────────────
        else:
            answer = _parse_answer(response_text)
            if answer:
                await cl.Message(content=answer).send()
            else:
                # No tags found — treat entire response as a direct answer
                await cl.Message(content=response_text.strip()).send()
            break

        iteration += 1

    if iteration >= max_iterations:
        await cl.Message(
            content="⚠️ The agent reached the maximum number of reasoning steps without a final answer."
        ).send()

def main():
    import subprocess
    import sys
    # Run chainlit via subprocess to ensure it binds to the current directory
    subprocess.run([sys.executable, "-m", "chainlit", "run", __file__, "-w"])

if __name__ == "__main__":
    main()
