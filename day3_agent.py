"""
Day 3 — Your First Simple Agent (runs locally via Ollama, no API key needed)
-----------------------------------------------------------------------------
Concepts demonstrated:
  1. Instructions  : system prompt that defines agent behavior
  2. Agent loop    : keep calling the LLM until it gives a final answer
  3. Concise output: instructions enforce short, consistent responses
"""

import ollama

MODEL = "llama3.2:3b"  # fast & lightweight — change to "qwen3:30b" for more power

# ── 1. INSTRUCTIONS ──────────────────────────────────────────────────────────
INSTRUCTIONS = """
You are a concise research assistant agent.
Rules:
- Answer in 2-3 sentences max.
- If you don't know something, say "I don't know" — never guess.
- Always end your final answer with [DONE].
"""

# ── 2. AGENT LOOP ────────────────────────────────────────────────────────────
def run_agent(task: str) -> str:
    messages = [
        {"role": "system",  "content": INSTRUCTIONS},
        {"role": "user",    "content": task},
    ]

    print(f"\n[Agent] Task: {task}")

    for step in range(1, 6):  # max 5 iterations — safety stop
        response = ollama.chat(model=MODEL, messages=messages)

        print(f"[Agent] response! {step}: {response}")

        reply = response["message"]["content"]

        print(f"[Agent] Step {step}: {reply}")

        if "[DONE]" in reply:
            return reply

        messages.append({"role": "assistant", "content": reply})
        messages.append({"role": "user", "content": "Continue if needed, otherwise finalize with [DONE]."})

    return "[Agent] Max steps reached without a final answer."


# ── 3. RUN ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    tasks = [
        
        "Who is the Prime Minister of India in 2023?"

    ]

    for task in tasks:
        result = run_agent(task)
        print(f"\n✅ Final Answer: {result}\n{'─'*60}")
