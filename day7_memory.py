"""
Day 7 — Sessions and Memory
-----------------------------
3 concepts demonstrated:

  CONCEPT 1 — NO MEMORY (stateless)
              Each message is independent. Agent forgets everything.
              This is how a basic chatbot works.

  CONCEPT 2 — SHORT-TERM MEMORY (session state)
              Agent remembers within a session via message history.
              Forget everything when the program restarts.

  CONCEPT 3 — LONG-TERM MEMORY (persistent)
              Agent saves key facts to a JSON file.
              Remembers across sessions — even after restart.
"""

import json
import os
import ollama
from datetime import datetime

MODEL  = "llama3.2:3b"
MEMORY_FILE = "user_memory.json"  # long-term memory store


# ─────────────────────────────────────────────────────────────────────────────
# CONCEPT 1 — NO MEMORY (stateless agent)
# Every call is completely independent — no history passed
# ─────────────────────────────────────────────────────────────────────────────
class StatelessAgent:
    """
    Sends only the current message to the LLM.
    No history = no memory = forgets everything instantly.
    """
    def chat(self, user_input: str) -> str:
        response = ollama.chat(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user",   "content": user_input},
            ]
        )
        return response["message"]["content"]


# ─────────────────────────────────────────────────────────────────────────────
# CONCEPT 2 — SHORT-TERM MEMORY (session state)
# Message history grows within a session — agent remembers the conversation.
# Everything is lost when the program stops.
# ─────────────────────────────────────────────────────────────────────────────
class SessionAgent:
    """
    Maintains a message history for the duration of the session.
    The history IS the memory — it's passed to the LLM on every call.
    """
    def __init__(self):
        # This list is the short-term memory
        self.messages = [
            {"role": "system", "content": "You are a helpful assistant. Remember everything the user tells you during this conversation."}
        ]
        self.turn = 0

    def chat(self, user_input: str) -> str:
        self.turn += 1

        # Add user message to history
        self.messages.append({"role": "user", "content": user_input})

        response = ollama.chat(model=MODEL, messages=self.messages)
        reply = response["message"]["content"]

        # Add assistant reply to history — this is how memory grows
        self.messages.append({"role": "assistant", "content": reply})

        return reply

    def show_memory(self):
        print(f"\n  📋 Session memory ({len(self.messages)} messages):")
        for m in self.messages:
            role = m["role"].upper()
            content = m["content"][:80]
            print(f"     [{role}]: {content}")


# ─────────────────────────────────────────────────────────────────────────────
# CONCEPT 3 — LONG-TERM MEMORY (persistent across sessions)
# Agent extracts and saves key facts to a file.
# On next startup, facts are loaded back — agent remembers you.
# ─────────────────────────────────────────────────────────────────────────────
class PersistentMemoryAgent:
    """
    Combines session memory (messages list) with long-term memory (JSON file).

    Long-term memory stores:
      - user name, preferences, past topics, important facts
    
    On every response, agent checks if new facts should be saved.
    On startup, past facts are injected into the system prompt.
    """

    def __init__(self):
        self.long_term = self._load_memory()
        self.messages  = [
            {"role": "system", "content": self._build_system_prompt()}
        ]

    # ── Long-term memory: load from file ─────────────────────────────────
    def _load_memory(self) -> dict:
        if os.path.exists(MEMORY_FILE):
            with open(MEMORY_FILE, "r") as f:
                data = json.load(f)
                print(f"  💾 Loaded long-term memory: {data}")
                return data
        # First time — empty memory
        return {"user_name": None, "preferences": [], "facts": [], "last_seen": None}

    # ── Long-term memory: save to file ───────────────────────────────────
    def _save_memory(self):
        self.long_term["last_seen"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        with open(MEMORY_FILE, "w") as f:
            json.dump(self.long_term, f, indent=2)

    # ── Inject long-term memory into system prompt ───────────────────────
    def _build_system_prompt(self) -> str:
        mem = self.long_term
        memory_context = ""

        if mem["user_name"]:
            memory_context += f"The user's name is {mem['user_name']}.\n"
        if mem["preferences"]:
            memory_context += f"User preferences: {', '.join(mem['preferences'])}.\n"
        if mem["facts"]:
            memory_context += f"Known facts about user: {'; '.join(mem['facts'])}.\n"
        if mem["last_seen"]:
            memory_context += f"Last conversation: {mem['last_seen']}.\n"

        return f"""You are a helpful personal assistant with memory.
{memory_context}
Use what you know about the user to give personalized responses.
Keep responses concise."""

    # ── Extract facts from conversation and save ─────────────────────────
    def _extract_and_save_facts(self, user_input: str):
        """
        Ask the LLM to extract any memorable facts from the user's message.
        This is how long-term memory grows over time.
        """
        extraction_prompt = f"""
From this user message, extract any personal facts worth remembering.
Return a JSON object with these optional fields (only include if found):
- "user_name": string
- "new_facts": list of strings  
- "new_preferences": list of strings

If nothing memorable, return: {{}}

User message: "{user_input}"
"""
        response = ollama.chat(
            model=MODEL,
            messages=[{"role": "user", "content": extraction_prompt}]
        )
        raw = response["message"]["content"].strip()

        # Strip markdown code blocks if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        try:
            extracted = json.loads(raw)
            if not extracted:
                return

            # Update long-term memory with new facts
            if extracted.get("user_name"):
                self.long_term["user_name"] = extracted["user_name"]
                print(f"  🧠 Remembered name: {extracted['user_name']}")

            if extracted.get("new_facts"):
                self.long_term["facts"].extend(extracted["new_facts"])
                print(f"  🧠 Remembered facts: {extracted['new_facts']}")

            if extracted.get("new_preferences"):
                self.long_term["preferences"].extend(extracted["new_preferences"])
                print(f"  🧠 Remembered preferences: {extracted['new_preferences']}")

            self._save_memory()

        except (json.JSONDecodeError, KeyError):
            pass  # extraction failed silently — not critical

    def chat(self, user_input: str) -> str:
        # Try to extract and save any new facts from this message
        self._extract_and_save_facts(user_input)

        # Add to session history
        self.messages.append({"role": "user", "content": user_input})
        response = ollama.chat(model=MODEL, messages=self.messages)
        reply = response["message"]["content"]
        self.messages.append({"role": "assistant", "content": reply})

        return reply

    def show_memory(self):
        print(f"\n  💾 Long-term memory: {json.dumps(self.long_term, indent=4)}")


# ─────────────────────────────────────────────────────────────────────────────
# RUN — demonstrate all 3 memory types
# ─────────────────────────────────────────────────────────────────────────────
def run_concept1():
    print("\n" + "▓"*60)
    print("  CONCEPT 1 — NO MEMORY (stateless)")
    print("  Each message is independent — agent forgets instantly")
    print("▓"*60)

    agent = StatelessAgent()

    q1 = agent.chat("My name is Aditya.")
    print(f"\n  Turn 1 → {q1}")

    q2 = agent.chat("What is my name?")
    print(f"\n  Turn 2 → {q2}")
    print("\n  ☝️  Agent has NO idea — it never received the name in this call")


def run_concept2():
    print("\n\n" + "▓"*60)
    print("  CONCEPT 2 — SHORT-TERM MEMORY (session state)")
    print("  Agent remembers within this session only")
    print("▓"*60)

    agent = SessionAgent()

    turns = [
        "My name is Aditya and I am learning Agentic AI.",
        "What is my name?",
        "What am I learning?",
        "Summarize what you know about me.",
    ]

    for turn in turns:
        print(f"\n  👤 User : {turn}")
        reply = agent.chat(turn)
        print(f"  🤖 Agent: {reply}")

    agent.show_memory()
    print("\n  ☝️  Restart the program — all this memory is GONE")


def run_concept3():
    print("\n\n" + "▓"*60)
    print("  CONCEPT 3 — LONG-TERM MEMORY (persistent)")
    print("  Agent remembers across sessions via file storage")
    print("▓"*60)

    agent = PersistentMemoryAgent()

    turns = [
        "Hi, my name is Aditya Bisht.",
        "I prefer Python over JavaScript.",
        "I am currently learning Agentic AI and building agents with Ollama.",
        "What do you know about me?",
    ]

    for turn in turns:
        print(f"\n  👤 User : {turn}")
        reply = agent.chat(turn)
        print(f"  🤖 Agent: {reply}")

    agent.show_memory()
    print(f"\n  ☝️  Restart the program and run again — agent will remember Aditya!")
    print(f"  📁 Memory saved to: {MEMORY_FILE}")


if __name__ == "__main__":
    run_concept1()
    run_concept2()
    run_concept3()
