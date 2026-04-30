"""
Day 5 — Tools and Agent
------------------------
3 concepts demonstrated with increasing depth:

  CONCEPT 1 — How agents DECIDE when to use a tool
              Watch the agent pick the right tool (or no tool) based on the task.

  CONCEPT 2 — How tool output is FED BACK into the agent
              The full message history is printed so you can see exactly
              what the LLM receives after a tool runs.

  CONCEPT 3 — Mock → Real tool progression
              Each tool starts as a mock (hardcoded data).
              A real implementation is provided right below it, commented out.
              Swap them when you're ready to connect real systems.
"""

import json
import ollama

MODEL = "llama3.2:3b"

INSTRUCTIONS = """
You are a helpful assistant with access to tools.
- Use a tool only when the task genuinely requires external data or computation.
- For general knowledge questions, answer directly without tools.
- Always end your final answer with [DONE].
"""

# ─────────────────────────────────────────────────────────────────────────────
# CONCEPT 3 — MOCK → REAL PATTERN
# Each tool has:
#   [MOCK]  hardcoded data — works immediately, no setup needed
#   [REAL]  actual implementation — uncomment when ready
# ─────────────────────────────────────────────────────────────────────────────

# TOOL 1 — Weather
def get_weather(city: str) -> dict:
    # [MOCK] hardcoded data
    mock = {
        "london":    {"temp_c": 15, "condition": "Cloudy",  "humidity": "78%"},
        "new york":  {"temp_c": 22, "condition": "Sunny",   "humidity": "55%"},
        "tokyo":     {"temp_c": 28, "condition": "Humid",   "humidity": "85%"},
        "bangalore": {"temp_c": 24, "condition": "Rainy",   "humidity": "90%"},
    }
    return mock.get(city.lower(), {"error": f"No mock data for '{city}'"})

    # [REAL] uncomment below and remove the mock block above to use real API
    # import requests
    # url = f"https://wttr.in/{city}?format=j1"
    # data = requests.get(url).json()
    # current = data["current_condition"][0]
    # return {
    #     "temp_c":    current["temp_C"],
    #     "condition": current["weatherDesc"][0]["value"],
    #     "humidity":  current["humidity"] + "%",
    # }


# TOOL 2 — Stock Price
def get_stock_price(ticker: str) -> dict:
    # [MOCK] hardcoded data
    mock = {
        "AAPL":  {"price": 189.5,  "change": "+1.2%"},
        "GOOGL": {"price": 175.3,  "change": "-0.5%"},
        "TSLA":  {"price": 245.0,  "change": "+3.1%"},
        "AMZN":  {"price": 198.7,  "change": "+0.8%"},
    }
    return mock.get(ticker.upper(), {"error": f"No mock data for ticker '{ticker}'"})

    # [REAL] uncomment below — uses yfinance (pip install yfinance)
    # import yfinance as yf
    # stock = yf.Ticker(ticker)
    # info  = stock.fast_info
    # return {
    #     "price":  round(info.last_price, 2),
    #     "change": f"{round(info.regular_market_change_percent, 2)}%",
    # }


# TOOL 3 — Calculator
def calculate(expression: str) -> dict:
    # [MOCK] this one IS real — math doesn't need a mock
    try:
        result = eval(expression, {"__builtins__": {}})
        return {"result": result}
    except Exception as e:
        return {"error": str(e)}


# ─────────────────────────────────────────────────────────────────────────────
# TOOL SCHEMAS — what the LLM reads to decide which tool to call
# ─────────────────────────────────────────────────────────────────────────────
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather conditions for a city. Use this for any weather-related question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name e.g. Tokyo, London"}
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Get the current stock price and daily change for a ticker symbol.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock ticker symbol e.g. AAPL, TSLA"}
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression. Use this for any arithmetic or calculation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression e.g. '200 * 0.18'"}
                },
                "required": ["expression"],
            },
        },
    },
]

TOOL_REGISTRY = {
    "get_weather":    get_weather,
    "get_stock_price": get_stock_price,
    "calculate":      calculate,
}


# ─────────────────────────────────────────────────────────────────────────────
# CONCEPT 2 — TOOL OUTPUT FEEDBACK LOOP (with full message history visible)
# ─────────────────────────────────────────────────────────────────────────────
def run_agent(task: str, show_history: bool = False) -> str:
    """
    show_history=True prints the full message list after each tool call.
    This makes the feedback loop visible — you can see exactly what
    the LLM receives after a tool runs.
    """
    messages = [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user",   "content": task},
    ]

    print(f"\n{'═'*60}")
    print(f"[Agent] Task: {task}")
    print(f"{'═'*60}")

    for step in range(1, 8):
        response = ollama.chat(model=MODEL, messages=messages, tools=TOOLS)
        msg = response["message"]

        # ── CONCEPT 1: Agent decided to use a tool ────────────────────────
        if msg.get("tool_calls"):
            messages.append({
                "role": "assistant", "content": "", "tool_calls": msg["tool_calls"]
            })

            for tool_call in msg["tool_calls"]:
                name = tool_call["function"]["name"]
                args = tool_call["function"]["arguments"]
                if isinstance(args, str):
                    args = json.loads(args)

                print(f"\n  🔧 Tool selected : {name}")
                print(f"  📥 Input args    : {args}")

                tool_result = TOOL_REGISTRY[name](**args)

                print(f"  📤 Tool output   : {tool_result}")

                # ── CONCEPT 2: Inject result back into message history ────
                messages.append({
                    "role":    "tool",
                    "content": json.dumps(tool_result),
                })

                # Show the full history so you can see what LLM sees next
                if show_history:
                    print(f"\n  📋 Message history fed back to LLM:")
                    for i, m in enumerate(messages):
                        role = m["role"].upper()
                        content = m.get("content", "") or str(m.get("tool_calls", ""))
                        print(f"     [{i}] {role}: {content[:120]}")

        # ── Agent gave a final answer (no tool call) ──────────────────────
        else:
            reply = msg["content"]
            print(f"\n  💬 Agent reply: {reply}")
            if "[DONE]" in reply:
                return reply
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": "Finalize with [DONE]."})

    return "[Agent] Max steps reached."


# ─────────────────────────────────────────────────────────────────────────────
# RUN — tasks designed to show all 3 concepts clearly
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # Group 1 — CONCEPT 1: Does the agent pick the RIGHT tool?
    print("\n" + "▓"*60)
    print("  CONCEPT 1 — Agent decides which tool to use")
    print("▓"*60)

    tool_tasks = [
        "What is the weather in Bangalore?",        # → should call get_weather
        "What is the stock price of TSLA?",         # → should call get_stock_price
        "What is 15% of 2400?",                     # → should call calculate
        "What is the capital of Japan?",            # → should answer directly, NO tool
    ]
    for task in tool_tasks:
        run_agent(task)

    # Group 2 — CONCEPT 2: Show the full feedback loop for one task
    print("\n\n" + "▓"*60)
    print("  CONCEPT 2 — Full feedback loop (message history visible)")
    print("▓"*60)

    run_agent("What is the weather in London?", show_history=True)

    # Group 3 — CONCEPT 3: Multi-tool task (mock → real swap is easy)
    print("\n\n" + "▓"*60)
    print("  CONCEPT 3 — Multi-step task using multiple tools")
    print("▓"*60)

    run_agent(
        "I'm planning a trip. Tell me the weather in Tokyo "
        "and also what 450 * 1.18 is (for tax calculation)."
    )
