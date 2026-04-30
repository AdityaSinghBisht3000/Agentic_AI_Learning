"""
Day 10 — Tracing, Observability, and Debugging
------------------------------------------------
3 concepts demonstrated:

  CONCEPT 1 — WHAT TO LOG
              Every meaningful event in the agent loop gets a trace entry:
              input, LLM call, tool call, tool result, output, errors.

  CONCEPT 2 — WHY TRACING MATTERS
              A full trace lets you answer:
              - Why did the agent call that tool?
              - How long did each step take?
              - Where did it fail?
              - What did the LLM actually receive?

  CONCEPT 3 — OBSERVABILITY IN ACTION
              Traces saved to JSON file.
              Trace viewer prints a human-readable timeline.
              Helps with debugging, auditing, and trust.
"""

import json
import time
import uuid
import ollama
from datetime import datetime
from typing import Optional
from dataclasses import dataclass, field, asdict
from enum import Enum


MODEL      = "llama3.2:3b"
TRACE_FILE = "agent_traces.json"


# ─────────────────────────────────────────────────────────────────────────────
# CONCEPT 1 — WHAT TO LOG
# Every agent event is a "Span" — a named, timed, typed log entry.
# Together, all spans for one task = a "Trace"
# ─────────────────────────────────────────────────────────────────────────────

class SpanType(Enum):
    INPUT       = "input"        # user message received
    LLM_CALL    = "llm_call"     # sent to LLM
    LLM_REPLY   = "llm_reply"    # received from LLM
    TOOL_CALL   = "tool_call"    # agent decided to use a tool
    TOOL_RESULT = "tool_result"  # tool returned a result
    OUTPUT      = "output"       # final answer sent to user
    ERROR       = "error"        # something went wrong
    GUARDRAIL   = "guardrail"    # input/output validation event


@dataclass
class Span:
    """A single event in the agent's execution."""
    span_id:    str
    trace_id:   str
    type:       str
    name:       str
    timestamp:  str
    duration_ms: Optional[float] = None
    data:       dict = field(default_factory=dict)
    status:     str  = "ok"      # ok | error | warn


@dataclass
class Trace:
    """A complete record of one agent task — all spans together."""
    trace_id:   str
    task:       str
    started_at: str
    ended_at:   Optional[str] = None
    spans:      list = field(default_factory=list)
    status:     str  = "running"  # running | completed | failed

    def duration_ms(self) -> Optional[float]:
        if not self.ended_at:
            return None
        fmt = "%Y-%m-%d %H:%M:%S.%f"
        start = datetime.strptime(self.started_at, fmt)
        end   = datetime.strptime(self.ended_at,   fmt)
        return (end - start).total_seconds() * 1000


# ─────────────────────────────────────────────────────────────────────────────
# TRACER — records and saves all spans
# ─────────────────────────────────────────────────────────────────────────────
class Tracer:
    def __init__(self):
        self.traces: list[Trace] = []
        self._active: Optional[Trace] = None
        self._span_start: dict = {}

    def start_trace(self, task: str) -> str:
        trace_id = str(uuid.uuid4())[:8]
        self._active = Trace(
            trace_id   = trace_id,
            task       = task,
            started_at = self._now(),
        )
        self.traces.append(self._active)
        print(f"\n  🔍 Trace started [{trace_id}]: {task[:60]}")
        return trace_id

    def end_trace(self, status: str = "completed"):
        if self._active:
            self._active.ended_at = self._now()
            self._active.status   = status
            duration = self._active.duration_ms()
            print(f"  🏁 Trace ended  [{self._active.trace_id}] "
                  f"status={status} duration={duration:.0f}ms")

    def span(self, span_type: SpanType, name: str, data: dict = {}, status: str = "ok"):
        """Record a single span in the active trace."""
        if not self._active:
            return

        span = Span(
            span_id   = str(uuid.uuid4())[:6],
            trace_id  = self._active.trace_id,
            type      = span_type.value,
            name      = name,
            timestamp = self._now(),
            data      = data,
            status    = status,
        )
        self._active.spans.append(span)

        # Console output — real-time visibility
        icon = {
            "input":       "📥",
            "llm_call":    "🧠",
            "llm_reply":   "💬",
            "tool_call":   "🔧",
            "tool_result": "📤",
            "output":      "✅",
            "error":       "❌",
            "guardrail":   "🛡️",
        }.get(span_type.value, "•")

        data_preview = str(data)[:80] if data else ""
        print(f"     {icon} [{span.span_id}] {name}: {data_preview}")

    def start_span_timer(self, key: str):
        """Start timing a span (for duration tracking)."""
        self._span_start[key] = time.time()

    def end_span_timer(self, key: str) -> float:
        """End timing and return duration in ms."""
        if key in self._span_start:
            duration = (time.time() - self._span_start.pop(key)) * 1000
            return round(duration, 2)
        return 0.0

    def save(self):
        """Save all traces to JSON file."""
        data = []
        for trace in self.traces:
            t = asdict(trace)
            data.append(t)
        with open(TRACE_FILE, "w") as f:
            json.dump(data, f, indent=2)
        print(f"\n  💾 Traces saved to {TRACE_FILE}")

    def _now(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")


# ─────────────────────────────────────────────────────────────────────────────
# TOOLS (same as Day 5 — now with tracing added)
# ─────────────────────────────────────────────────────────────────────────────
def get_weather(city: str) -> dict:
    mock = {
        "london":    {"temp_c": 15, "condition": "Cloudy"},
        "tokyo":     {"temp_c": 28, "condition": "Humid"},
        "bangalore": {"temp_c": 24, "condition": "Rainy"},
    }
    return mock.get(city.lower(), {"error": f"No data for {city}"})


def calculate(expression: str) -> dict:
    try:
        return {"result": eval(expression, {"__builtins__": {}})}
    except Exception as e:
        return {"error": str(e)}


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"}
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a math expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"}
                },
                "required": ["expression"],
            },
        },
    },
]

TOOL_REGISTRY = {
    "get_weather": get_weather,
    "calculate":   calculate,
}


# ─────────────────────────────────────────────────────────────────────────────
# CONCEPT 2 — TRACED AGENT LOOP
# Every step is logged — nothing is invisible.
# ─────────────────────────────────────────────────────────────────────────────
def run_agent(task: str, tracer: Tracer) -> str:
    # Start trace for this task
    tracer.start_trace(task)

    # Log the input
    tracer.span(SpanType.INPUT, "user_input", {"text": task})

    messages = [
        {"role": "system", "content": "You are a helpful assistant. Use tools when needed. End final answer with [DONE]."},
        {"role": "user",   "content": task},
    ]

    for step in range(1, 8):
        # Log LLM call
        tracer.start_span_timer("llm")
        tracer.span(SpanType.LLM_CALL, f"llm_call_step_{step}", {
            "model":        MODEL,
            "message_count": len(messages),
        })

        try:
            response = ollama.chat(model=MODEL, messages=messages, tools=TOOLS)
        except Exception as e:
            tracer.span(SpanType.ERROR, "llm_error", {"error": str(e)}, status="error")
            tracer.end_trace("failed")
            return f"LLM error: {e}"

        llm_duration = tracer.end_span_timer("llm")
        msg = response["message"]

        # ── Tool call path ────────────────────────────────────────────────
        if msg.get("tool_calls"):
            tracer.span(SpanType.LLM_REPLY, f"llm_reply_step_{step}", {
                "type":     "tool_call",
                "duration": f"{llm_duration}ms",
            })

            messages.append({"role": "assistant", "content": "", "tool_calls": msg["tool_calls"]})

            for tool_call in msg["tool_calls"]:
                name = tool_call["function"]["name"]
                args = tool_call["function"]["arguments"]
                if isinstance(args, str):
                    args = json.loads(args)

                # Log tool call
                tracer.span(SpanType.TOOL_CALL, f"tool_call_{name}", {
                    "tool": name,
                    "args": args,
                })

                # Execute tool with timing
                tracer.start_span_timer(f"tool_{name}")

                if name in TOOL_REGISTRY:
                    result = TOOL_REGISTRY[name](**args)
                    status = "ok"
                else:
                    result = {"error": f"Tool '{name}' not found in registry"}
                    status = "error"

                tool_duration = tracer.end_span_timer(f"tool_{name}")

                # Log tool result
                tracer.span(SpanType.TOOL_RESULT, f"tool_result_{name}", {
                    "result":   result,
                    "duration": f"{tool_duration}ms",
                    "status":   status,
                }, status=status)

                messages.append({"role": "tool", "content": json.dumps(result)})

        # ── Final answer path ─────────────────────────────────────────────
        else:
            reply = msg["content"]
            tracer.span(SpanType.LLM_REPLY, f"llm_reply_step_{step}", {
                "type":     "final_answer",
                "preview":  reply[:100],
                "duration": f"{llm_duration}ms",
            })

            if "[DONE]" in reply:
                tracer.span(SpanType.OUTPUT, "final_output", {"text": reply[:200]})
                tracer.end_trace("completed")
                return reply

            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": "Finalize with [DONE]."})

    tracer.span(SpanType.ERROR, "max_steps_reached", {"steps": 7}, status="error")
    tracer.end_trace("failed")
    return "[Agent] Max steps reached."


# ─────────────────────────────────────────────────────────────────────────────
# CONCEPT 3 — TRACE VIEWER
# Human-readable timeline of what happened in each trace.
# This is what observability tools like LangSmith or Arize show you.
# ─────────────────────────────────────────────────────────────────────────────
def view_traces(tracer: Tracer):
    print(f"\n\n{'▓'*60}")
    print(f"  TRACE VIEWER — Full Execution Timeline")
    print(f"{'▓'*60}")

    for trace in tracer.traces:
        duration = trace.duration_ms()
        print(f"""
  ┌─────────────────────────────────────────────────────┐
  │ Trace ID : {trace.trace_id}
  │ Task     : {trace.task[:50]}
  │ Status   : {trace.status}
  │ Duration : {f"{duration:.0f}ms" if duration else "N/A"}
  │ Spans    : {len(trace.spans)}
  └─────────────────────────────────────────────────────┘""")

        for i, span in enumerate(trace.spans):
            connector = "└──" if i == len(trace.spans) - 1 else "├──"
            status_icon = "✅" if span.status == "ok" else "❌"
            data_str = str(span.data)[:60] if span.data else ""
            print(f"     {connector} {status_icon} [{span.type:12}] {span.name}: {data_str}")

    # Aggregated stats — useful for performance debugging
    print(f"\n  📊 Aggregated Stats:")
    total_llm_calls  = sum(1 for t in tracer.traces for s in t.spans if s.type == "llm_call")
    total_tool_calls = sum(1 for t in tracer.traces for s in t.spans if s.type == "tool_call")
    total_errors     = sum(1 for t in tracer.traces for s in t.spans if s.status == "error")
    completed        = sum(1 for t in tracer.traces if t.status == "completed")
    failed           = sum(1 for t in tracer.traces if t.status == "failed")

    print(f"     Total traces    : {len(tracer.traces)}")
    print(f"     Completed       : {completed}")
    print(f"     Failed          : {failed}")
    print(f"     Total LLM calls : {total_llm_calls}")
    print(f"     Total tool calls: {total_tool_calls}")
    print(f"     Total errors    : {total_errors}")


# ─────────────────────────────────────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    tracer = Tracer()

    tasks = [
        "What is the weather in Tokyo?",                    # tool call trace
        "What is 25 * 48?",                                 # tool call trace
        "What is a Python decorator? Explain briefly.",     # direct answer trace
    ]

    print("▓"*60)
    print("  CONCEPT 1 & 2 — Live trace output during execution")
    print("▓"*60)

    for task in tasks:
        result = run_agent(task, tracer)
        print(f"\n  Final: {result[:100]}\n{'─'*60}")

    # Save traces to file
    tracer.save()

    # View full timeline
    view_traces(tracer)

    print(f"""
  {'▓'*60}
  WHY TRACING MATTERS — Real world scenarios:
  {'▓'*60}

  Scenario 1 — Debugging
    Without trace: "The agent gave a wrong answer" — no idea why
    With trace   : See exact LLM input, tool args, tool result → find the bug

  Scenario 2 — Performance
    Without trace: "The agent is slow" — no idea where
    With trace   : See each span duration → LLM call took 3s, tool took 0.1s

  Scenario 3 — Trust & Audit
    Without trace: "Did the agent access the right data?" — can't prove it
    With trace   : Full record of every tool call and result → auditable

  Scenario 4 — Cost
    Without trace: "Why is my API bill so high?" — no idea
    With trace   : Count LLM calls per task → optimize context (Day 8)
""")
