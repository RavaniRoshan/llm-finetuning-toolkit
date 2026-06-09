#!/usr/bin/env python3
"""Agentic Data Synthesizer — Synthetic Training Data for ReAct-Style Tool Use.

This module generates two flavours of training data that teach small language
models (SLMs) to follow a **ReAct loop** (Thought → Tool Call → Observation →
Answer):

1. **SFT (Supervised Fine-Tuning)** data in ShareGPT multi-turn format.
2. **DPO (Direct Preference Optimisation)** preference pairs where the
   *chosen* response correctly uses a tool and the *rejected* response
   exhibits a randomly-selected failure mode (hallucination, wrong tool,
   malformed JSON, or calling a non-existent tool).

The script is fully self-contained — it relies only on Python's standard
library (``json``, ``random``, ``dataclasses``, ``pathlib``, ``datetime``,
``typing``).

Usage::

    python3 data/agent_data_synthesizer.py

Outputs are written to ``data/agent_sft_dataset.jsonl`` and
``data/agent_dpo_dataset.jsonl`` relative to the repository root.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

# ---------------------------------------------------------------------------
# Reproducibility seed — change to get a different random dataset.
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# System prompt injected into every SFT / DPO example.
# ---------------------------------------------------------------------------
SYSTEM_PROMPT: str = (
    "You are a helpful AI assistant with access to external tools. "
    "When a user asks a question that requires real-time or external data, "
    "you MUST use the appropriate tool by emitting a JSON tool call.\n\n"
    "## Available Tools\n"
    "{tool_descriptions}\n\n"
    "## Response Protocol\n"
    "1. **Think** — reason about which tool to call and why.\n"
    "2. **Tool Call** — emit a JSON object: {{\"name\": \"<tool>\", \"arguments\": {{...}}}}\n"
    "3. **Observe** — read the tool response.\n"
    "4. **Answer** — synthesise a clear, natural-language answer for the user.\n\n"
    "Never fabricate data that a tool could provide. Always call the tool first."
)


# ╔═════════════════════════════════════════════════════════════════════════╗
# ║                        1. TOOL SCHEMA DEFINITION                      ║
# ╚═════════════════════════════════════════════════════════════════════════╝

@dataclass
class ToolParameter:
    """Describes a single parameter accepted by a tool.

    Attributes:
        type: JSON-Schema type string (e.g. ``"string"``, ``"number"``).
        description: Human-readable explanation of the parameter.
        required: Whether the caller **must** supply this parameter.
    """

    type: str
    description: str
    required: bool = True


@dataclass
class ToolSchema:
    """Schema for an external tool available to the language model.

    Attributes:
        name: Machine-readable tool identifier (snake_case).
        description: One-line human-readable summary of what the tool does.
        parameters: Mapping of *param_name* → :class:`ToolParameter`.
        mock_response: A callable that accepts keyword arguments matching
            ``parameters`` and returns a JSON-serialisable dict representing
            the tool's output.
    """

    name: str
    description: str
    parameters: Dict[str, ToolParameter]
    mock_response: Callable[..., Dict[str, Any]]

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def describe(self) -> str:
        """Return a markdown-style description suitable for a system prompt."""
        params_str = ", ".join(
            f"{pname}: {pinfo.type}"
            + (" (required)" if pinfo.required else " (optional)")
            for pname, pinfo in self.parameters.items()
        )
        return f"- **{self.name}**({params_str}): {self.description}"

    def param_spec(self) -> Dict[str, Dict[str, Any]]:
        """Return the parameter spec as a plain dict (for JSON serialisation)."""
        return {
            pname: {
                "type": pinfo.type,
                "description": pinfo.description,
                "required": pinfo.required,
            }
            for pname, pinfo in self.parameters.items()
        }


# ╔═════════════════════════════════════════════════════════════════════════╗
# ║                       2. BUILT-IN EXAMPLE TOOLS                       ║
# ╚═════════════════════════════════════════════════════════════════════════╝

def _mock_get_weather(*, city: str) -> Dict[str, Any]:
    """Return deterministic but plausible weather data for *city*."""
    # Use a simple hash so the same city always gets the same weather.
    h = sum(ord(c) for c in city.lower())
    conditions = ["Sunny", "Partly Cloudy", "Cloudy", "Rainy", "Snowy", "Windy", "Foggy"]
    temp = 15 + (h % 25)  # 15 – 39 °C
    humidity = 30 + (h % 50)  # 30 – 79 %
    return {
        "city": city,
        "temperature_celsius": temp,
        "condition": conditions[h % len(conditions)],
        "humidity_percent": humidity,
        "wind_speed_kmh": 5 + (h % 30),
        "forecast": "Expect similar conditions for the next 24 hours.",
    }


def _mock_calculate(*, expression: str) -> Dict[str, Any]:
    """Safely evaluate a mathematical *expression* (no exec / eval abuse).

    Only allows digits, basic operators, parentheses, decimal points, and a
    handful of ``math`` functions (sqrt, sin, cos, tan, log, pi, e).
    """
    # White-list safe characters and names.
    safe_names: Dict[str, Any] = {
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "pi": math.pi,
        "e": math.e,
        "abs": abs,
        "pow": pow,
        "round": round,
    }
    allowed_chars = set("0123456789+-*/().%, ")
    sanitised = expression
    for name in safe_names:
        sanitised = sanitised.replace(name, "")
    if not all(c in allowed_chars for c in sanitised):
        return {"expression": expression, "error": "Invalid characters in expression."}
    try:
        result = eval(expression, {"__builtins__": {}}, safe_names)  # noqa: S307
        return {"expression": expression, "result": result}
    except Exception as exc:  # noqa: BLE001
        return {"expression": expression, "error": str(exc)}


def _mock_search_web(*, query: str) -> Dict[str, Any]:
    """Return fabricated web search results for *query*."""
    h = sum(ord(c) for c in query.lower())
    snippets = [
        f"According to recent reports, {query} has been trending online.",
        f"Experts suggest that {query} is an important topic in 2025.",
        f"A comprehensive guide to {query} was published last week.",
    ]
    return {
        "query": query,
        "results": [
            {
                "title": f"Everything You Need to Know About {query.title()}",
                "url": f"https://example.com/article/{h % 9999}",
                "snippet": snippets[0],
            },
            {
                "title": f"{query.title()} — Latest Updates",
                "url": f"https://example.com/news/{(h + 1) % 9999}",
                "snippet": snippets[1],
            },
            {
                "title": f"A Deep Dive into {query.title()}",
                "url": f"https://example.com/blog/{(h + 2) % 9999}",
                "snippet": snippets[2],
            },
        ],
        "total_results": 1_000 + (h % 50_000),
    }


def _mock_get_stock_price(*, ticker: str) -> Dict[str, Any]:
    """Return fabricated stock market data for *ticker*."""
    h = sum(ord(c) for c in ticker.upper())
    price = round(50 + (h % 450) + random.random() * 10, 2)
    change_pct = round(-5 + (h % 10) + random.random(), 2)
    return {
        "ticker": ticker.upper(),
        "price_usd": price,
        "change_percent": change_pct,
        "volume": 1_000_000 + (h * 12345) % 50_000_000,
        "market_cap_billion_usd": round(price * (10 + h % 90), 2),
        "exchange": "NASDAQ" if h % 2 == 0 else "NYSE",
    }


def _mock_send_email(*, to: str, subject: str, body: str) -> Dict[str, Any]:
    """Return a mock email-send confirmation."""
    return {
        "status": "sent",
        "message_id": f"msg-{abs(hash(to + subject)) % 999999:06d}",
        "to": to,
        "subject": subject,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def build_default_tools() -> List[ToolSchema]:
    """Construct and return the five built-in example tools.

    Returns:
        A list of :class:`ToolSchema` instances ready for data generation.
    """
    tools: List[ToolSchema] = [
        ToolSchema(
            name="get_weather",
            description="Get current weather information for a given city.",
            parameters={
                "city": ToolParameter(
                    type="string",
                    description="The city name to look up weather for.",
                ),
            },
            mock_response=_mock_get_weather,
        ),
        ToolSchema(
            name="calculate",
            description="Evaluate a mathematical expression and return the result.",
            parameters={
                "expression": ToolParameter(
                    type="string",
                    description="A mathematical expression to evaluate (e.g. '2 + 2 * 3').",
                ),
            },
            mock_response=_mock_calculate,
        ),
        ToolSchema(
            name="search_web",
            description="Search the web for information on a given query.",
            parameters={
                "query": ToolParameter(
                    type="string",
                    description="The search query string.",
                ),
            },
            mock_response=_mock_search_web,
        ),
        ToolSchema(
            name="get_stock_price",
            description="Get the current stock price and market data for a ticker symbol.",
            parameters={
                "ticker": ToolParameter(
                    type="string",
                    description="The stock ticker symbol (e.g. 'AAPL', 'GOOGL').",
                ),
            },
            mock_response=_mock_get_stock_price,
        ),
        ToolSchema(
            name="send_email",
            description="Send an email to a recipient with a given subject and body.",
            parameters={
                "to": ToolParameter(
                    type="string",
                    description="The recipient email address.",
                ),
                "subject": ToolParameter(
                    type="string",
                    description="The email subject line.",
                ),
                "body": ToolParameter(
                    type="string",
                    description="The full body text of the email.",
                ),
            },
            mock_response=_mock_send_email,
        ),
    ]
    return tools


# ╔═════════════════════════════════════════════════════════════════════════╗
# ║                       3. SCENARIO TEMPLATES                           ║
# ╚═════════════════════════════════════════════════════════════════════════╝

@dataclass
class ScenarioTemplate:
    """A single user-scenario template mapping a question to a tool invocation.

    Attributes:
        user_query: The natural-language question the user asks.
        tool_name: Name of the correct tool to invoke.
        arguments: Keyword arguments to pass to the tool.
        thought_before: The model's *thought* before making the tool call.
        thought_after_template: A Python format-string that will be
            ``.format(**tool_result)`` to produce the model's *thought* after
            observing the tool response.  Use ``{result}`` as a catch-all
            placeholder that receives the full JSON string when formatting is
            not straightforward.
        answer_template: A Python format-string that produces the final
            user-facing answer.  Same placeholder rules as
            ``thought_after_template``.
    """

    user_query: str
    tool_name: str
    arguments: Dict[str, Any]
    thought_before: str
    thought_after_template: str
    answer_template: str


def build_default_scenarios() -> List[ScenarioTemplate]:
    """Return 18 diverse scenario templates covering all five tools.

    The templates use ``{result}`` as a generic placeholder that will be
    replaced with the stringified tool response at generation time.

    Returns:
        A list of :class:`ScenarioTemplate` instances.
    """
    scenarios: List[ScenarioTemplate] = [
        # ---- get_weather (4 scenarios) ------------------------------------
        ScenarioTemplate(
            user_query="What's the weather like in Tokyo right now?",
            tool_name="get_weather",
            arguments={"city": "Tokyo"},
            thought_before=(
                "The user wants current weather information for Tokyo. "
                "I should use the get_weather tool with city='Tokyo'."
            ),
            thought_after_template=(
                "The weather data shows it's {temperature_celsius}°C and "
                "{condition} in Tokyo with {humidity_percent}% humidity."
            ),
            answer_template=(
                "The current weather in Tokyo is {temperature_celsius}°C and "
                "{condition}. Humidity is at {humidity_percent}% with wind "
                "speeds of {wind_speed_kmh} km/h. {forecast}"
            ),
        ),
        ScenarioTemplate(
            user_query="Do I need an umbrella in London today?",
            tool_name="get_weather",
            arguments={"city": "London"},
            thought_before=(
                "The user is asking about rain in London. I'll check the "
                "weather using get_weather to see the current conditions."
            ),
            thought_after_template=(
                "London's weather is {condition} at {temperature_celsius}°C. "
                "I can advise the user on whether to bring an umbrella."
            ),
            answer_template=(
                "The weather in London is currently {condition} at "
                "{temperature_celsius}°C. "
                "Based on the conditions, I'd recommend checking the latest "
                "forecast before heading out. Humidity is {humidity_percent}%."
            ),
        ),
        ScenarioTemplate(
            user_query="How hot is it in Dubai?",
            tool_name="get_weather",
            arguments={"city": "Dubai"},
            thought_before=(
                "The user wants to know the temperature in Dubai. I'll call "
                "get_weather with city='Dubai'."
            ),
            thought_after_template=(
                "Dubai is at {temperature_celsius}°C with {condition} skies."
            ),
            answer_template=(
                "It's currently {temperature_celsius}°C in Dubai with "
                "{condition} conditions. Humidity is {humidity_percent}% and "
                "wind is blowing at {wind_speed_kmh} km/h."
            ),
        ),
        ScenarioTemplate(
            user_query="What's the weather forecast for Paris?",
            tool_name="get_weather",
            arguments={"city": "Paris"},
            thought_before=(
                "The user wants a weather forecast for Paris. I'll use the "
                "get_weather tool to retrieve current data and the short-term "
                "forecast."
            ),
            thought_after_template=(
                "Paris is experiencing {condition} weather at "
                "{temperature_celsius}°C. The forecast says: {forecast}"
            ),
            answer_template=(
                "Paris is currently {temperature_celsius}°C and {condition}. "
                "Wind speed is {wind_speed_kmh} km/h with humidity at "
                "{humidity_percent}%. {forecast}"
            ),
        ),
        # ---- calculate (4 scenarios) --------------------------------------
        ScenarioTemplate(
            user_query="What is 15% of 230?",
            tool_name="calculate",
            arguments={"expression": "230 * 0.15"},
            thought_before=(
                "The user wants to compute 15% of 230. I should use the "
                "calculate tool with the expression '230 * 0.15'."
            ),
            thought_after_template=(
                "The calculation returned {result}. I can now tell the user."
            ),
            answer_template=(
                "15% of 230 is **{result}**."
            ),
        ),
        ScenarioTemplate(
            user_query="Can you calculate the square root of 144?",
            tool_name="calculate",
            arguments={"expression": "sqrt(144)"},
            thought_before=(
                "The user wants the square root of 144. I'll use the "
                "calculate tool with expression='sqrt(144)'."
            ),
            thought_after_template=(
                "The result is {result}. The square root of 144 is 12."
            ),
            answer_template=(
                "The square root of 144 is **{result}**."
            ),
        ),
        ScenarioTemplate(
            user_query="What's (48 + 32) * 5 / 4?",
            tool_name="calculate",
            arguments={"expression": "(48 + 32) * 5 / 4"},
            thought_before=(
                "The user has a multi-step arithmetic expression. I'll pass "
                "it to the calculate tool."
            ),
            thought_after_template="The calculator returned {result}.",
            answer_template="The result of (48 + 32) × 5 ÷ 4 is **{result}**.",
        ),
        ScenarioTemplate(
            user_query="How much is 2 to the power of 10?",
            tool_name="calculate",
            arguments={"expression": "2 ** 10"},
            thought_before=(
                "The user wants 2^10. I'll use the calculate tool with "
                "the expression '2 ** 10'."
            ),
            thought_after_template="The result is {result}.",
            answer_template="2 to the power of 10 is **{result}**.",
        ),
        # ---- search_web (4 scenarios) -------------------------------------
        ScenarioTemplate(
            user_query="What are the latest developments in quantum computing?",
            tool_name="search_web",
            arguments={"query": "latest developments quantum computing 2025"},
            thought_before=(
                "The user is asking about recent developments in quantum "
                "computing. I should search the web for the latest news."
            ),
            thought_after_template=(
                "I found {total_results} results. Let me summarise the top "
                "findings for the user."
            ),
            answer_template=(
                "Here's what I found about recent developments in quantum "
                "computing:\n\n"
                "Based on web search results (approximately {total_results} "
                "articles found), quantum computing continues to advance "
                "rapidly. Researchers are making progress in error correction "
                "and qubit stability. For detailed reading, I recommend "
                "checking the latest publications."
            ),
        ),
        ScenarioTemplate(
            user_query="Who won the 2024 Nobel Prize in Physics?",
            tool_name="search_web",
            arguments={"query": "2024 Nobel Prize Physics winner"},
            thought_before=(
                "I need to look up the 2024 Nobel Prize in Physics winner. "
                "Let me search the web for this information."
            ),
            thought_after_template=(
                "The search returned relevant results. I'll compile an "
                "answer from the top snippets."
            ),
            answer_template=(
                "Based on my search results, the 2024 Nobel Prize in Physics "
                "attracted significant attention. I found {total_results} "
                "results discussing this topic. Please check the official "
                "Nobel Prize website for the most authoritative information."
            ),
        ),
        ScenarioTemplate(
            user_query="Tell me about the health benefits of green tea.",
            tool_name="search_web",
            arguments={"query": "health benefits of green tea"},
            thought_before=(
                "The user wants health information about green tea. I'll "
                "search the web for reliable information."
            ),
            thought_after_template=(
                "Found {total_results} results about green tea benefits."
            ),
            answer_template=(
                "Based on web search results ({total_results} articles "
                "found), green tea is widely recognised for its antioxidant "
                "properties and potential health benefits including improved "
                "brain function and fat loss. However, always consult a "
                "healthcare professional for personalised advice."
            ),
        ),
        ScenarioTemplate(
            user_query="What is the population of Brazil?",
            tool_name="search_web",
            arguments={"query": "population of Brazil 2025"},
            thought_before=(
                "I need to look up the current population of Brazil. Let me "
                "search the web."
            ),
            thought_after_template=(
                "The search returned {total_results} results about Brazil's "
                "population."
            ),
            answer_template=(
                "According to web search results ({total_results} sources "
                "found), Brazil's population is estimated at over 210 million "
                "people, making it the largest country in South America by "
                "population."
            ),
        ),
        # ---- get_stock_price (3 scenarios) --------------------------------
        ScenarioTemplate(
            user_query="What's Apple's stock price right now?",
            tool_name="get_stock_price",
            arguments={"ticker": "AAPL"},
            thought_before=(
                "The user wants Apple's current stock price. Apple's ticker "
                "is AAPL. I'll use get_stock_price."
            ),
            thought_after_template=(
                "Apple (AAPL) is trading at ${price_usd} with a "
                "{change_percent}% change."
            ),
            answer_template=(
                "Apple (AAPL) is currently trading at **${price_usd}** on "
                "{exchange}, with a change of {change_percent}% today. "
                "Trading volume is {volume:,} shares and the market cap is "
                "approximately ${market_cap_billion_usd}B."
            ),
        ),
        ScenarioTemplate(
            user_query="How is Tesla stock doing today?",
            tool_name="get_stock_price",
            arguments={"ticker": "TSLA"},
            thought_before=(
                "The user wants Tesla's stock performance. Tesla's ticker "
                "symbol is TSLA."
            ),
            thought_after_template=(
                "Tesla is at ${price_usd} with a {change_percent}% move."
            ),
            answer_template=(
                "Tesla (TSLA) is trading at **${price_usd}** on {exchange} "
                "today, {change_percent}% from the previous close. "
                "Volume stands at {volume:,} shares."
            ),
        ),
        ScenarioTemplate(
            user_query="Check the stock price of Microsoft for me.",
            tool_name="get_stock_price",
            arguments={"ticker": "MSFT"},
            thought_before=(
                "The user wants Microsoft's stock price. I'll look up MSFT."
            ),
            thought_after_template=(
                "Microsoft (MSFT) is at ${price_usd}, {change_percent}% "
                "change."
            ),
            answer_template=(
                "Microsoft (MSFT) is currently at **${price_usd}** on "
                "{exchange}. The stock moved {change_percent}% today with a "
                "volume of {volume:,} shares and a market cap of "
                "${market_cap_billion_usd}B."
            ),
        ),
        # ---- send_email (3 scenarios) -------------------------------------
        ScenarioTemplate(
            user_query=(
                "Send an email to alice@example.com with the subject "
                "'Meeting Tomorrow' and body 'Hi Alice, just a reminder "
                "about our meeting tomorrow at 10am. Best, Bob'."
            ),
            tool_name="send_email",
            arguments={
                "to": "alice@example.com",
                "subject": "Meeting Tomorrow",
                "body": (
                    "Hi Alice, just a reminder about our meeting tomorrow "
                    "at 10am. Best, Bob"
                ),
            },
            thought_before=(
                "The user wants to send an email to alice@example.com. I'll "
                "use the send_email tool with the provided subject and body."
            ),
            thought_after_template=(
                "The email was sent successfully with message ID {message_id}."
            ),
            answer_template=(
                "Your email has been sent successfully to {to}!\n\n"
                "- **Subject**: {subject}\n"
                "- **Message ID**: {message_id}\n"
                "- **Status**: {status}"
            ),
        ),
        ScenarioTemplate(
            user_query=(
                "Email john@company.org about the project update. Tell him "
                "the deployment is scheduled for Friday."
            ),
            tool_name="send_email",
            arguments={
                "to": "john@company.org",
                "subject": "Project Update",
                "body": (
                    "Hi John, I wanted to let you know that the deployment "
                    "is scheduled for Friday. Please ensure all code reviews "
                    "are completed by Thursday. Best regards."
                ),
            },
            thought_before=(
                "The user wants me to send a project update email to "
                "john@company.org about the Friday deployment."
            ),
            thought_after_template=(
                "Email sent to {to} with message ID {message_id}."
            ),
            answer_template=(
                "Done! I've sent the project update email to {to}.\n\n"
                "- **Subject**: {subject}\n"
                "- **Message ID**: {message_id}\n"
                "- **Sent at**: {timestamp_utc}"
            ),
        ),
        ScenarioTemplate(
            user_query=(
                "Please send a thank-you note to mentor@university.edu. "
                "Subject: 'Thank You'. Body: 'Thank you for your guidance "
                "this semester. I truly appreciate it.'"
            ),
            tool_name="send_email",
            arguments={
                "to": "mentor@university.edu",
                "subject": "Thank You",
                "body": (
                    "Thank you for your guidance this semester. "
                    "I truly appreciate it."
                ),
            },
            thought_before=(
                "The user wants to send a thank-you email. I'll use the "
                "send_email tool with the given recipient, subject, and body."
            ),
            thought_after_template=(
                "The thank-you email was delivered with ID {message_id}."
            ),
            answer_template=(
                "Your thank-you note has been sent to {to}!\n\n"
                "- **Subject**: {subject}\n"
                "- **Message ID**: {message_id}\n"
                "- **Status**: {status}"
            ),
        ),
    ]
    return scenarios


# ╔═════════════════════════════════════════════════════════════════════════╗
# ║                      4. SFT DATA GENERATOR                           ║
# ╚═════════════════════════════════════════════════════════════════════════╝

def _render_system_prompt(tools: Sequence[ToolSchema]) -> str:
    """Build the system prompt with tool descriptions injected.

    Args:
        tools: The available tools whose descriptions should appear in the
            system prompt.

    Returns:
        A fully-rendered system prompt string.
    """
    descriptions = "\n".join(t.describe() for t in tools)
    return SYSTEM_PROMPT.format(tool_descriptions=descriptions)


def _format_template(template: str, tool_result: Dict[str, Any]) -> str:
    """Best-effort formatting of a scenario template against a tool result.

    Falls back to injecting a ``{result}`` key containing the full JSON
    string if the template references keys not present in the tool result.

    Args:
        template: A Python format-string.
        tool_result: The dict returned by a tool's ``mock_response``.

    Returns:
        The formatted string.
    """
    # Add a catch-all {result} key for templates that reference it.
    enriched = {**tool_result, "result": json.dumps(tool_result, default=str)}
    # For the calculate tool, if "result" is an actual key, use its value.
    if "result" in tool_result:
        enriched["result"] = tool_result["result"]
    try:
        return template.format(**enriched)
    except KeyError:
        # Last resort — inject everything as a single JSON blob.
        return template.replace("{result}", json.dumps(tool_result, default=str))


def generate_sft_dataset(
    scenarios: Sequence[ScenarioTemplate],
    tools: Sequence[ToolSchema],
    output_path: Path,
) -> int:
    """Generate a ShareGPT-style SFT dataset in JSONL format.

    Each line contains a JSON object with a ``"conversations"`` key holding
    a list of role/value dicts that walk through the full ReAct loop::

        system → user → thought → tool_call → tool_response → thought → assistant

    Args:
        scenarios: The scenario templates to render.
        tools: The available tool schemas (used for the system prompt and
            for executing mock responses).
        output_path: Where to write the JSONL file.

    Returns:
        The number of examples written.
    """
    system_prompt = _render_system_prompt(tools)
    tool_map: Dict[str, ToolSchema] = {t.name: t for t in tools}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    with output_path.open("w", encoding="utf-8") as fh:
        for scenario in scenarios:
            tool = tool_map[scenario.tool_name]
            tool_result = tool.mock_response(**scenario.arguments)

            # Build the tool-call JSON payload.
            tool_call_payload = json.dumps(
                {"name": scenario.tool_name, "arguments": scenario.arguments},
                ensure_ascii=False,
            )
            tool_response_payload = json.dumps(tool_result, default=str, ensure_ascii=False)

            # Format the post-observation thought and the final answer.
            thought_after = _format_template(scenario.thought_after_template, tool_result)
            answer = _format_template(scenario.answer_template, tool_result)

            conversations = [
                {"role": "system", "value": system_prompt},
                {"role": "user", "value": scenario.user_query},
                {"role": "thought", "value": scenario.thought_before},
                {"role": "tool_call", "value": tool_call_payload},
                {"role": "tool_response", "value": tool_response_payload},
                {"role": "thought", "value": thought_after},
                {"role": "assistant", "value": answer},
            ]

            record = {"conversations": conversations}
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    return count


# ╔═════════════════════════════════════════════════════════════════════════╗
# ║                    5. DPO PREFERENCE PAIR GENERATOR                   ║
# ╚═════════════════════════════════════════════════════════════════════════╝

class _FailureMode:
    """Namespace for DPO rejection-generation strategies."""

    @staticmethod
    def hallucinate(scenario: ScenarioTemplate, tools: Sequence[ToolSchema]) -> List[Dict[str, str]]:
        """Rejected: the model answers directly without calling any tool.

        This simulates the common failure where a model fabricates data
        instead of using an available tool.
        """
        hallucinated_answer = (
            f"Based on my knowledge, here's what I can tell you about your "
            f"question: \"{scenario.user_query}\". I believe the answer is "
            f"approximately what you'd expect. Unfortunately I don't have "
            f"real-time access to provide exact numbers, but typically the "
            f"information you're looking for falls within normal ranges."
        )
        return [
            {"role": "assistant", "value": hallucinated_answer},
        ]

    @staticmethod
    def wrong_tool(
        scenario: ScenarioTemplate,
        tools: Sequence[ToolSchema],
    ) -> List[Dict[str, str]]:
        """Rejected: the model calls a different (incorrect) tool."""
        # Pick a random tool that is NOT the correct one.
        wrong_tools = [t for t in tools if t.name != scenario.tool_name]
        wrong = random.choice(wrong_tools)

        # Fabricate plausible-looking but wrong arguments.
        wrong_args = {}
        for pname, pinfo in wrong.parameters.items():
            if pinfo.type == "string":
                wrong_args[pname] = scenario.user_query[:40]
            elif pinfo.type == "number":
                wrong_args[pname] = 42
            else:
                wrong_args[pname] = "unknown"

        wrong_call = json.dumps(
            {"name": wrong.name, "arguments": wrong_args},
            ensure_ascii=False,
        )
        thought = (
            f"I think I should use the {wrong.name} tool to answer this "
            f"question."
        )
        return [
            {"role": "thought", "value": thought},
            {"role": "tool_call", "value": wrong_call},
        ]

    @staticmethod
    def malformed_json(
        scenario: ScenarioTemplate,
        tools: Sequence[ToolSchema],
    ) -> List[Dict[str, str]]:
        """Rejected: the model emits syntactically-invalid JSON."""
        # Deliberately break the JSON in a realistic way.
        broken_variants = [
            # Missing closing brace
            '{{"name": "{name}", "arguments": {{"city": "Tokyo"}}'.format(
                name=scenario.tool_name
            ),
            # Trailing comma
            '{{"name": "{name}", "arguments": {{"key": "value",}}}}'.format(
                name=scenario.tool_name
            ),
            # Unquoted key
            '{{name: "{name}", arguments: {{}}}}'.format(
                name=scenario.tool_name
            ),
            # Single quotes instead of double
            "{{'name': '{name}', 'arguments': {{}}}}".format(
                name=scenario.tool_name
            ),
        ]
        broken = random.choice(broken_variants)
        thought = (
            f"I need to call the {scenario.tool_name} tool."
        )
        return [
            {"role": "thought", "value": thought},
            {"role": "tool_call", "value": broken},
        ]

    @staticmethod
    def nonexistent_tool(
        scenario: ScenarioTemplate,
        tools: Sequence[ToolSchema],
    ) -> List[Dict[str, str]]:
        """Rejected: the model calls a tool that does not exist."""
        fake_names = [
            "fetch_data",
            "lookup_info",
            "query_database",
            "get_answer",
            "run_analysis",
            "retrieve_facts",
        ]
        fake_name = random.choice(fake_names)
        fake_call = json.dumps(
            {"name": fake_name, "arguments": scenario.arguments},
            ensure_ascii=False,
        )
        thought = f"I'll use the {fake_name} tool to handle this request."
        return [
            {"role": "thought", "value": thought},
            {"role": "tool_call", "value": fake_call},
        ]


# Collect all failure strategies so we can pick one at random.
_FAILURE_STRATEGIES: List[
    Callable[
        [ScenarioTemplate, Sequence[ToolSchema]],
        List[Dict[str, str]],
    ]
] = [
    _FailureMode.hallucinate,
    _FailureMode.wrong_tool,
    _FailureMode.malformed_json,
    _FailureMode.nonexistent_tool,
]


def generate_dpo_dataset(
    scenarios: Sequence[ScenarioTemplate],
    tools: Sequence[ToolSchema],
    output_path: Path,
) -> int:
    """Generate a DPO preference-pair dataset in JSONL format.

    Each line contains:
    - ``"prompt"``: the shared prefix (system + user turns).
    - ``"chosen"``: the correct ReAct continuation.
    - ``"rejected"``: a randomly-selected failure mode.

    Args:
        scenarios: The scenario templates to render.
        tools: The available tool schemas.
        output_path: Where to write the JSONL file.

    Returns:
        The number of preference pairs written.
    """
    system_prompt = _render_system_prompt(tools)
    tool_map: Dict[str, ToolSchema] = {t.name: t for t in tools}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    with output_path.open("w", encoding="utf-8") as fh:
        for scenario in scenarios:
            tool = tool_map[scenario.tool_name]
            tool_result = tool.mock_response(**scenario.arguments)

            tool_call_payload = json.dumps(
                {"name": scenario.tool_name, "arguments": scenario.arguments},
                ensure_ascii=False,
            )
            tool_response_payload = json.dumps(
                tool_result, default=str, ensure_ascii=False,
            )
            thought_after = _format_template(
                scenario.thought_after_template, tool_result,
            )
            answer = _format_template(scenario.answer_template, tool_result)

            # -- Shared prompt (system + user) ------------------------------
            prompt = [
                {"role": "system", "value": system_prompt},
                {"role": "user", "value": scenario.user_query},
            ]

            # -- Chosen continuation (correct ReAct loop) -------------------
            chosen = [
                {"role": "thought", "value": scenario.thought_before},
                {"role": "tool_call", "value": tool_call_payload},
                {"role": "tool_response", "value": tool_response_payload},
                {"role": "thought", "value": thought_after},
                {"role": "assistant", "value": answer},
            ]

            # -- Rejected continuation (random failure mode) ----------------
            failure_fn = random.choice(_FAILURE_STRATEGIES)
            rejected = failure_fn(scenario, tools)

            record = {
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "rejected_reason": failure_fn.__doc__.strip().split("\n")[0]
                if failure_fn.__doc__
                else "unknown",
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    return count


# ╔═════════════════════════════════════════════════════════════════════════╗
# ║                          6. MAIN BLOCK                                ║
# ╚═════════════════════════════════════════════════════════════════════════╝

def main() -> None:
    """Entry point — generate both SFT and DPO datasets and print stats."""
    random.seed(RANDOM_SEED)

    # Resolve paths relative to the repository root (parent of ``data/``).
    script_dir = Path(__file__).resolve().parent
    sft_path = script_dir / "agent_sft_dataset.jsonl"
    dpo_path = script_dir / "agent_dpo_dataset.jsonl"

    tools = build_default_tools()
    scenarios = build_default_scenarios()

    print("=" * 64)
    print("  Agentic Data Synthesizer")
    print("=" * 64)
    print(f"  Tools registered       : {len(tools)}")
    print(f"  Scenario templates     : {len(scenarios)}")
    print()

    # -- SFT dataset --------------------------------------------------------
    sft_count = generate_sft_dataset(scenarios, tools, sft_path)
    print(f"  ✅ SFT dataset written  : {sft_path}")
    print(f"     Examples            : {sft_count}")
    sft_size = sft_path.stat().st_size
    print(f"     File size           : {sft_size:,} bytes")
    print()

    # -- DPO dataset --------------------------------------------------------
    dpo_count = generate_dpo_dataset(scenarios, tools, dpo_path)
    print(f"  ✅ DPO dataset written  : {dpo_path}")
    print(f"     Preference pairs    : {dpo_count}")
    dpo_size = dpo_path.stat().st_size
    print(f"     File size           : {dpo_size:,} bytes")
    print()

    # -- Quick sanity check: verify JSONL is well-formed --------------------
    errors = 0
    for path, label in [(sft_path, "SFT"), (dpo_path, "DPO")]:
        with path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                try:
                    json.loads(line)
                except json.JSONDecodeError as exc:
                    print(f"  ⚠️  {label} line {lineno}: {exc}")
                    errors += 1

    if errors == 0:
        print("  ✅ All output files are valid JSONL.")
    else:
        print(f"  ⚠️  {errors} malformed line(s) detected — please investigate.")

    print()
    print("=" * 64)
    print("  Done!")
    print("=" * 64)


if __name__ == "__main__":
    main()
