"""
Day 8 — Context Engineering
-----------------------------
3 concepts demonstrated:

  CONCEPT 1 — TOO MUCH CONTEXT hurts quality
              Bloated prompt vs lean prompt on the same task.
              See how noise degrades the response.

  CONCEPT 2 — SELECTIVE CONTEXT
              Only pass what the current task actually needs:
              - right instructions
              - relevant memory
              - only tools that apply

  CONCEPT 3 — COST & ACCURACY impact
              Token counter shows exactly how context size affects
              cost and response quality.
"""

import json
import ollama

MODEL = "llama3.2:3b"


# ─────────────────────────────────────────────────────────────────────────────
# TOKEN COUNTER — measures context size (1 token ≈ 4 characters)
# In real APIs (OpenAI, Bedrock) you pay per token.
# More tokens = more cost + slower response + risk of lower quality.
# ─────────────────────────────────────────────────────────────────────────────
def count_tokens(messages: list) -> int:
    total_chars = sum(len(str(m)) for m in messages)
    return total_chars // 4  # rough estimate: 1 token ≈ 4 chars


def token_cost_estimate(tokens: int) -> str:
    # GPT-4o-mini pricing: ~$0.15 per 1M tokens
    cost = (tokens / 1_000_000) * 0.15
    return f"~${cost:.6f}"


# ─────────────────────────────────────────────────────────────────────────────
# CONCEPT 1 — TOO MUCH CONTEXT hurts quality
# ─────────────────────────────────────────────────────────────────────────────

# BAD: bloated system prompt — irrelevant instructions, too many tools,
# unrelated memory all crammed in together
BLOATED_INSTRUCTIONS = """
You are a helpful assistant that can do everything.
You know about weather, stocks, cooking, travel, history, science, math,
programming, medicine, law, finance, sports, music, art, philosophy,
psychology, sociology, anthropology, linguistics, and much more.

You have access to these tools:
- get_weather: gets weather
- get_stock_price: gets stocks
- calculate: does math
- search_web: searches internet
- send_email: sends emails
- book_flight: books flights
- order_food: orders food
- play_music: plays music
- translate: translates text
- summarize: summarizes text
- generate_image: generates images
- write_code: writes code
- debug_code: debugs code
- review_code: reviews code

User preferences: likes coffee, hates mornings, prefers dark mode,
uses Mac, lives in Bangalore, speaks Hindi and English, has a dog named Bruno,
works at a tech company, drives a Honda, favorite color is blue,
birthday is in March, went to college in Delhi, has 2 siblings.

Previous conversations:
- talked about Python yesterday
- asked about weather last week
- discussed stocks 3 days ago
- asked about a recipe 2 weeks ago
- talked about travel plans last month

Always be helpful, friendly, professional, concise, accurate, honest,
empathetic, creative, thorough, and responsive. Never be rude, dismissive,
unhelpful, inaccurate, or unprofessional.
"""

# GOOD: lean system prompt — only what this task needs
LEAN_INSTRUCTIONS = """
You are a Python coding assistant.
Answer coding questions concisely with working examples.
"""


def run_bloated(task: str):
    messages = [
        {"role": "system", "content": BLOATED_INSTRUCTIONS},
        {"role": "user",   "content": task},
    ]
    tokens = count_tokens(messages)
    response = ollama.chat(model=MODEL, messages=messages)
    reply = response["message"]["content"]

    print(f"\n  📦 BLOATED context:")
    print(f"     Tokens  : {tokens} ({token_cost_estimate(tokens)} per call)")
    print(f"     Response: {reply[:200]}")
    return tokens


def run_lean(task: str):
    messages = [
        {"role": "system", "content": LEAN_INSTRUCTIONS},
        {"role": "user",   "content": task},
    ]
    tokens = count_tokens(messages)
    response = ollama.chat(model=MODEL, messages=messages)
    reply = response["message"]["content"]

    print(f"\n  ✂️  LEAN context:")
    print(f"     Tokens  : {tokens} ({token_cost_estimate(tokens)} per call)")
    print(f"     Response: {reply[:200]}")
    return tokens


# ─────────────────────────────────────────────────────────────────────────────
# CONCEPT 2 — SELECTIVE CONTEXT
# Only inject what the current task actually needs.
# 3 selectors: instructions, memory, tools
# ─────────────────────────────────────────────────────────────────────────────

# Full tool library — all available tools
ALL_TOOLS = {
    "weather":   {"name": "get_weather",     "description": "Get weather for a city"},
    "stock":     {"name": "get_stock_price",  "description": "Get stock price for a ticker"},
    "calculate": {"name": "calculate",        "description": "Evaluate a math expression"},
    "email":     {"name": "send_email",       "description": "Send an email to a recipient"},
    "search":    {"name": "search_web",       "description": "Search the web for information"},
}

# Full memory store — everything known about the user
ALL_MEMORY = {
    "name":        "Aditya",
    "location":    "Bangalore",
    "learning":    "Agentic AI",
    "preference":  "Python over JavaScript",
    "past_topics": ["weather API", "stock prices", "agent loops"],
    "pet":         "dog named Bruno",
    "food":        "likes biryani",
}

# Full instruction library
ALL_INSTRUCTIONS = {
    "coding":   "You are a Python coding assistant. Answer with working code examples.",
    "weather":  "You are a weather assistant. Give temperature and conditions clearly.",
    "finance":  "You are a finance assistant. Give clear numbers and trends.",
    "general":  "You are a helpful general assistant.",
}


def select_context(task: str) -> tuple:
    """
    Decide what context to include based on the task.
    This is context engineering — choosing the RIGHT subset, not everything.
    """
    task_lower = task.lower()

    # Select instructions — pick the most relevant one
    if any(w in task_lower for w in ["code", "python", "function", "bug", "error"]):
        instructions = ALL_INSTRUCTIONS["coding"]
        relevant_tools = ["calculate"]
    elif any(w in task_lower for w in ["weather", "temperature", "rain", "forecast"]):
        instructions = ALL_INSTRUCTIONS["weather"]
        relevant_tools = ["weather"]
    elif any(w in task_lower for w in ["stock", "price", "invest", "market"]):
        instructions = ALL_INSTRUCTIONS["finance"]
        relevant_tools = ["stock", "calculate"]
    else:
        instructions = ALL_INSTRUCTIONS["general"]
        relevant_tools = ["search"]

    # Select tools — only tools relevant to this task
    selected_tools = {k: v for k, v in ALL_TOOLS.items() if k in relevant_tools}

    # Select memory — only facts relevant to this task
    selected_memory = {"name": ALL_MEMORY["name"]}  # always include name
    if any(w in task_lower for w in ["code", "python", "learn"]):
        selected_memory["learning"]   = ALL_MEMORY["learning"]
        selected_memory["preference"] = ALL_MEMORY["preference"]
    if any(w in task_lower for w in ["weather", "location", "city"]):
        selected_memory["location"] = ALL_MEMORY["location"]

    return instructions, selected_tools, selected_memory


def run_selective(task: str):
    instructions, tools, memory = select_context(task)

    # Build a lean, targeted prompt
    memory_str = "\n".join([f"- {k}: {v}" for k, v in memory.items()])
    tools_str  = "\n".join([f"- {v['name']}: {v['description']}" for v in tools.values()])

    system_prompt = f"""{instructions}

User context:
{memory_str}

Available tools:
{tools_str}"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": task},
    ]

    tokens = count_tokens(messages)
    response = ollama.chat(model=MODEL, messages=messages)
    reply = response["message"]["content"]

    print(f"\n  🎯 SELECTIVE context:")
    print(f"     Instructions : '{instructions[:60]}...'")
    print(f"     Tools loaded : {list(tools.keys())}")
    print(f"     Memory loaded: {list(memory.keys())}")
    print(f"     Tokens       : {tokens} ({token_cost_estimate(tokens)} per call)")
    print(f"     Response     : {reply[:200]}")
    return tokens


# ─────────────────────────────────────────────────────────────────────────────
# CONCEPT 3 — COST & ACCURACY impact summary
# ─────────────────────────────────────────────────────────────────────────────
def show_cost_comparison(bloated_tokens: int, lean_tokens: int, selective_tokens: int):
    print(f"\n{'▓'*60}")
    print(f"  CONCEPT 3 — COST & ACCURACY COMPARISON")
    print(f"{'▓'*60}")

    calls_per_day = 1000  # assume 1000 agent calls per day

    for label, tokens in [
        ("Bloated",   bloated_tokens),
        ("Lean",      lean_tokens),
        ("Selective", selective_tokens),
    ]:
        daily_tokens = tokens * calls_per_day
        daily_cost   = (daily_tokens / 1_000_000) * 0.15
        print(f"\n  {label:12} → {tokens:>5} tokens/call"
              f" | ${daily_cost:.4f}/day for {calls_per_day} calls")

    print(f"""
  Quality impact:
  ┌─────────────┬──────────────┬────────────────────────────────┐
  │ Approach    │ Token count  │ Quality risk                   │
  ├─────────────┼──────────────┼────────────────────────────────┤
  │ Bloated     │ High         │ LLM gets distracted by noise   │
  │ Lean        │ Low          │ May miss needed context        │
  │ Selective ✅│ Just right   │ Focused, accurate, cheaper     │
  └─────────────┴──────────────┴────────────────────────────────┘

  Rules of context engineering:
  1. Include only instructions relevant to THIS task
  2. Include only tools that THIS task could need
  3. Include only memory facts relevant to THIS task
  4. Shorter history = faster + cheaper (summarize old turns)
  5. Never pad the prompt — every token must earn its place
""")


# ─────────────────────────────────────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    task = "How do I write a list comprehension in Python?"

    print("\n" + "▓"*60)
    print("  CONCEPT 1 — TOO MUCH vs LEAN context (same task)")
    print("▓"*60)
    print(f"\n  Task: '{task}'")

    bloated_tokens  = run_bloated(task)
    lean_tokens     = run_lean(task)

    print(f"\n  📊 Token difference: {bloated_tokens - lean_tokens} tokens saved with lean prompt")

    print("\n\n" + "▓"*60)
    print("  CONCEPT 2 — SELECTIVE context (3 different tasks)")
    print("▓"*60)

    selective_tasks = [
        "How do I write a list comprehension in Python?",  # → coding context
        "What is the weather like in Bangalore?",           # → weather context
        "Should I buy TSLA stock today?",                   # → finance context
    ]

    selective_tokens_list = []
    for t in selective_tasks:
        print(f"\n  Task: '{t}'")
        tokens = run_selective(t)
        selective_tokens_list.append(tokens)

    avg_selective = sum(selective_tokens_list) // len(selective_tokens_list)
    show_cost_comparison(bloated_tokens, lean_tokens, avg_selective)
