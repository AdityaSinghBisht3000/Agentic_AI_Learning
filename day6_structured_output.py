"""
Day 6 — Structured Outputs and Schemas
----------------------------------------
3 concepts demonstrated:

  CONCEPT 1 — WHY structured outputs matter
              Compare raw unstructured LLM output vs structured output.
              See why downstream systems break on free-form text.

  CONCEPT 2 — DEFINE a response schema
              Use Pydantic to define exactly what the agent must return:
              title, summary, next_steps, confidence, tags.

  CONCEPT 3 — ENFORCE the schema in the agent loop
              Agent is instructed to return JSON.
              Output is parsed and validated against the schema.
              Invalid output is caught and retried automatically.
"""

import json
import ollama
from pydantic import BaseModel, ValidationError, field_validator
from typing import List, Optional

MODEL = "llama3.2:3b"


# ─────────────────────────────────────────────────────────────────────────────
# CONCEPT 1 — WHY structured output matters
# ─────────────────────────────────────────────────────────────────────────────
# Imagine you ask 3 different agents the same question.
# Without a schema, every agent replies differently:
#
#   Agent A: "The answer is Python. You should learn it. It's great for AI."
#   Agent B: "1) Python  2) Start with basics  3) Practice daily"
#   Agent C: "**Python** — A versatile language. Next: install it."
#
# A downstream system (dashboard, API, database) can't reliably parse any of these.
# With a schema, every agent always returns the same shape — machine-readable.
#
# Unstructured → only humans can read it
# Structured   → humans AND machines can read it


# ─────────────────────────────────────────────────────────────────────────────
# CONCEPT 2 — DEFINE the response schema using Pydantic
# ─────────────────────────────────────────────────────────────────────────────
class AgentResponse(BaseModel):
    """
    The contract between the agent and any downstream system.
    Every field has a type, and some have validation rules.
    """
    title:       str            # one-line topic label
    summary:     str            # 2-3 sentence explanation
    next_steps:  List[str]      # actionable items, min 2
    confidence:  float          # 0.0 to 1.0 — how sure the agent is
    tags:        List[str]      # category labels e.g. ["python", "beginner"]
    warning:     Optional[str] = None  # only present if agent flags something

    # Validation rule: confidence must be between 0 and 1
    @field_validator("confidence")
    @classmethod
    def confidence_range(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")
        return v

    # Validation rule: next_steps must have at least 2 items
    @field_validator("next_steps")
    @classmethod
    def min_next_steps(cls, v):
        if len(v) < 2:
            raise ValueError("next_steps must have at least 2 items")
        return v


# ─────────────────────────────────────────────────────────────────────────────
# CONCEPT 3 — ENFORCE the schema in the agent loop
# ─────────────────────────────────────────────────────────────────────────────

# The system prompt is the key enforcement mechanism.
# We embed the exact JSON schema into the instructions so the LLM knows
# exactly what shape to return.
def build_instructions() -> str:
    # Give the LLM a concrete EXAMPLE instead of a raw schema.
    # Small models like llama3.2:3b understand examples far better than schema definitions.
    example = {
        "title":      "Getting Started with Python for AI",
        "summary":    "Python is the most popular language for AI development. It has rich libraries like TensorFlow and PyTorch. Start with basics before moving to ML frameworks.",
        "next_steps": ["Install Python 3.10+", "Learn NumPy and Pandas basics", "Build a simple ML model"],
        "confidence": 0.95,
        "tags":       ["python", "AI", "beginner", "machine-learning"],
        "warning":    None
    }
    return f"""
You are a structured research assistant.
You MUST respond ONLY with a valid JSON object — no extra text, no markdown, no code blocks.

Your response must have EXACTLY these fields:
- title      : one short line, max 10 words (string)
- summary    : 2-3 sentences about the topic (string)
- next_steps : at least 2 actionable steps (list of strings)
- confidence : how confident you are, between 0.0 and 1.0 (float)
- tags       : 2-5 relevant keywords (list of strings)
- warning    : only include if there is a genuine concern (string or null)

Here is an example of a perfect response:
{json.dumps(example, indent=2)}

Now respond in the exact same JSON structure for the user's question.
"""


def run_agent(task: str, max_retries: int = 3) -> AgentResponse:
    """
    Agent loop with schema enforcement and auto-retry on validation failure.
    
    If the LLM returns malformed JSON or fails schema validation,
    the error is fed back into the conversation and the LLM is asked to fix it.
    This is called self-healing output.
    """
    messages = [
        {"role": "system", "content": build_instructions()},
        {"role": "user",   "content": task},
    ]

    print(f"\n{'═'*60}")
    print(f"[Agent] Task: {task}")
    print(f"{'═'*60}")

    for attempt in range(1, max_retries + 1):
        response = ollama.chat(model=MODEL, messages=messages)
        raw = response["message"]["content"].strip()

        print(f"\n  📤 Raw output (attempt {attempt}):\n{raw}\n")

        # Step 1 — try to parse as JSON
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            print(f"  ❌ JSON parse error: {e}")
            # Feed the error back — self-healing retry
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user",
                             "content": f"Your response was not valid JSON. Error: {e}. Fix it and return only valid JSON."})
            continue

        # Step 2 — validate against Pydantic schema
        try:
            result = AgentResponse(**data)
            print(f"  ✅ Schema validation passed!")
            return result
        except ValidationError as e:
            print(f"  ❌ Schema validation error: {e}")
            # Feed the validation error back — self-healing retry
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user",
                             "content": f"Your JSON failed schema validation. Errors: {e}. Fix and return only valid JSON."})

    raise RuntimeError(f"Agent failed to return valid structured output after {max_retries} attempts.")


def display_response(task: str, response: AgentResponse):
    """Pretty print the structured response — shows how downstream systems consume it."""
    print(f"\n{'▓'*60}")
    print(f"  STRUCTURED RESPONSE")
    print(f"{'▓'*60}")
    print(f"  📌 Title      : {response.title}")
    print(f"  📝 Summary    : {response.summary}")
    print(f"  👣 Next Steps :")
    for i, step in enumerate(response.next_steps, 1):
        print(f"       {i}. {step}")
    print(f"  🎯 Confidence : {response.confidence * 100:.0f}%")
    print(f"  🏷  Tags       : {', '.join(response.tags)}")
    if response.warning:
        print(f"  ⚠️  Warning    : {response.warning}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# RUN — 3 tasks showing different schema shapes
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    tasks = [
        # Task 1 — clear topic, high confidence expected
        "How do I get started learning Python for AI development?",

        # Task 2 — should trigger a warning field (risky/uncertain topic)
        "Should I invest all my savings into cryptocurrency?",

        # Task 3 — technical topic, multiple tags expected
        "What is the difference between REST API and GraphQL?",
    ]

    for task in tasks:
        try:
            response = run_agent(task)
            display_response(task, response)

            # Show how a downstream system would consume this
            print(f"  💡 Downstream usage example:")
            print(f"     response.title      → '{response.title}'")
            print(f"     response.next_steps → {response.next_steps}")
            print(f"     response.confidence → {response.confidence}")
            print(f"     response.tags       → {response.tags}")
            print(f"\n{'─'*60}")

        except RuntimeError as e:
            print(f"  🔴 {e}")
