"""
Day 4 — Agents with Tools (runs locally via Ollama, no API key needed)
-----------------------------------------------------------------------
Concepts demonstrated:
  1. Why tools matter : agent can now ACT, not just talk
  2. Tool schema      : every tool has a name, description, and typed parameters
  3. Tool execution   : agent runtime intercepts tool calls and runs them
  4. Practical tools  : weather lookup, calculator, text summarizer
"""

import json
import ollama

MODEL = "llama3.2:3b"  # change to "qwen3:30b" for more power

INSTRUCTIONS = """
You are a helpful assistant with access to tools.
Use tools whenever you need real data or computation — never guess.
Keep final answers under 3 sentences and end with [DONE].
"""

# ── 1. TOOL IMPLEMENTATIONS ──────────────────────────────────────────────────
def get_weather(city: str) -> dict:
    """Simulated weather lookup (replace with a real API like OpenWeatherMap)."""
    mock_data = {
        "london":   {"temp_c": 15, "condition": "Cloudy"},
        "new york": {"temp_c": 22, "condition": "Sunny"},
        "tokyo":    {"temp_c": 28, "condition": "Humid"},
    }
    return mock_data.get(city.lower(), {"error": f"No data for {city}"})


def calculate(expression: str) -> dict:
    """Safely evaluate a math expression."""
    try:
        result = eval(expression, {"__builtins__": {}})
        return {"result": result}
    except Exception as e:
        return {"error": str(e)}


def summarize(text: str) -> dict:
    """Summarize text using the local LLM as a sub-call."""
    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": "Summarize the following in one sentence."},
            {"role": "user",   "content": text},
        ],
    )
    return {"summary": response["message"]["content"]}


# ── 2. TOOL SCHEMAS (what the LLM sees) ─────────────────────────────────────
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. London"}
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a math expression and return the result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression, e.g. '12 * 144'"}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize",
            "description": "Summarize a long piece of text into one sentence.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The text to summarize"}
                },
                "required": ["text"],
            },
        },
    },
]

TOOL_REGISTRY = {
    "get_weather": get_weather,
    "calculate":   calculate,
    "summarize":   summarize,
}


# ── 3. AGENT LOOP WITH TOOL HANDLING ────────────────────────────────────────
def run_agent(task: str) -> str:
    messages = [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user",   "content": task},
    ]

    print(f"\n[Agent] Task: {task}")

    for step in range(1, 8):
        response = ollama.chat(model=MODEL, messages=messages, tools=TOOLS)
        msg = response["message"]

        # ── Case A: LLM wants to call a tool ──────────────────────────────
        if msg.get("tool_calls"):
            messages.append({"role": "assistant", "content": "", "tool_calls": msg["tool_calls"]})

            for tool_call in msg["tool_calls"]:
                name = tool_call["function"]["name"]
                args = tool_call["function"]["arguments"]
                if isinstance(args, str):
                    args = json.loads(args)

                print(f"[Agent] Step {step} → Tool call: {name}({args})")
                tool_result = TOOL_REGISTRY[name](**args)
                print(f"[Agent]           ← Tool result: {tool_result}")

                messages.append({
                    "role":    "tool",
                    "content": json.dumps(tool_result),
                })

        # ── Case B: LLM gives a final text answer ─────────────────────────
        else:
            reply = msg["content"]
            print(f"[Agent] Step {step} → Final: {reply}")
            if "[DONE]" in reply:
                return reply
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": "Finalize your answer with [DONE]."})

    return "[Agent] Max steps reached."


# ── 4. RUN ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    tasks = [
        "What is the weather like in Tokyo?",
        "What is 12 * 144?",
        "Summarize this: Agents are AI systems that perceive their environment, "
        "reason about it, take actions using tools, and iterate until a goal is met.",
    ]

    for task in tasks:
        result = run_agent(task)
        print(f"\n✅ Final Answer: {result}\n{'─'*60}")
