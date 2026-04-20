#!/usr/bin/env python3
"""
Clarify Tool Module - Interactive Clarifying Questions

Allows the agent to present structured multiple-choice questions or open-ended
prompts to the user. In CLI mode, choices are navigable with arrow keys. On
messaging platforms, choices are rendered as a numbered list.

The actual user-interaction logic lives in the platform layer (cli.py for CLI,
gateway/run.py for messaging). This module defines the schema, validation, and
a thin dispatcher that delegates to a platform-provided callback.
"""

import json
import logging
import threading
from typing import List, Optional, Callable

logger = logging.getLogger(__name__)

# Maximum number of predefined choices the agent can offer.
# A 5th "Other (type your answer)" option is always appended by the UI.
MAX_CHOICES = 4


# =========================================================================
# Blocking gateway clarify (mirrors approval.py's blocking gateway pattern)
# =========================================================================
# When the agent calls clarify() in the gateway, the agent thread blocks
# until the user replies.  The gateway message handler routes the next
# incoming message to the waiting queue instead of treating it as a new
# turn or interrupt.


class _ClarifyEntry:
    """One pending clarify question inside a gateway session."""

    __slots__ = ("event", "question", "choices", "result")

    def __init__(self, question: str, choices: Optional[List[str]]):
        self.event = threading.Event()
        self.question = question
        self.choices = choices
        self.result: Optional[str] = None


_clarify_lock = threading.Lock()
_gateway_clarify_queues: dict[str, _ClarifyEntry] = {}


def submit_gateway_clarify(
    session_key: str, question: str, choices: Optional[List[str]], timeout: int = 300
) -> Optional[str]:
    """Block the agent thread until the user responds to a clarify question.

    Called from the gateway's clarify_callback (which runs in the agent's
    executor thread).  Returns the user's response string, or None on timeout.
    """
    entry = _ClarifyEntry(question, choices)
    with _clarify_lock:
        _gateway_clarify_queues[session_key] = entry

    resolved = entry.event.wait(timeout=timeout)

    with _clarify_lock:
        if _gateway_clarify_queues.get(session_key) is entry:
            del _gateway_clarify_queues[session_key]

    if not resolved or entry.result is None:
        return None
    return entry.result


def resolve_gateway_clarify(session_key: str, response: str) -> bool:
    """Called by the gateway message handler to unblock a waiting clarify.

    Returns True if a pending clarify was resolved, False otherwise.
    """
    with _clarify_lock:
        entry = _gateway_clarify_queues.get(session_key)
        if entry is None:
            return False

    entry.result = response
    entry.event.set()
    return True


def has_blocking_clarify(session_key: str) -> bool:
    """Check if a session has a blocking gateway clarify waiting."""
    with _clarify_lock:
        return session_key in _gateway_clarify_queues


def get_blocking_clarify_data(session_key: str) -> Optional[dict]:
    """Return the pending clarify question/choices for display, or None."""
    with _clarify_lock:
        entry = _gateway_clarify_queues.get(session_key)
        if entry is None:
            return None
        return {"question": entry.question, "choices": entry.choices}


def cancel_gateway_clarify(session_key: str) -> None:
    """Cancel any pending clarify for a session (e.g. on /stop or /new).

    Signals the blocked thread so it doesn't hang forever.
    """
    with _clarify_lock:
        entry = _gateway_clarify_queues.pop(session_key, None)
    if entry is not None:
        entry.event.set()


def clarify_tool(
    question: str,
    choices: Optional[List[str]] = None,
    callback: Optional[Callable] = None,
) -> str:
    """
    Ask the user a question, optionally with multiple-choice options.

    Args:
        question: The question text to present.
        choices:  Up to 4 predefined answer choices. When omitted the
                  question is purely open-ended.
        callback: Platform-provided function that handles the actual UI
                  interaction. Signature: callback(question, choices) -> str.
                  Injected by the agent runner (cli.py / gateway).

    Returns:
        JSON string with the user's response.
    """
    if not question or not question.strip():
        return tool_error("Question text is required.")

    question = question.strip()

    # Validate and trim choices
    if choices is not None:
        if not isinstance(choices, list):
            return tool_error("choices must be a list of strings.")
        choices = [str(c).strip() for c in choices if str(c).strip()]
        if len(choices) > MAX_CHOICES:
            choices = choices[:MAX_CHOICES]
        if not choices:
            choices = None  # empty list → open-ended

    if callback is None:
        return json.dumps(
            {"error": "Clarify tool is not available in this execution context."},
            ensure_ascii=False,
        )

    try:
        user_response = callback(question, choices)
    except Exception as exc:
        return json.dumps(
            {"error": f"Failed to get user input: {exc}"},
            ensure_ascii=False,
        )

    return json.dumps(
        {
            "question": question,
            "choices_offered": choices,
            "user_response": str(user_response).strip(),
        },
        ensure_ascii=False,
    )


def check_clarify_requirements() -> bool:
    """Clarify tool has no external requirements -- always available."""
    return True


# =============================================================================
# OpenAI Function-Calling Schema
# =============================================================================

CLARIFY_SCHEMA = {
    "name": "clarify",
    "description": (
        "Ask the user a question when you need clarification, feedback, or a "
        "decision before proceeding. Supports two modes:\n\n"
        "1. **Multiple choice** — provide up to 4 choices. The user picks one "
        "or types their own answer via a 5th 'Other' option.\n"
        "2. **Open-ended** — omit choices entirely. The user types a free-form "
        "response.\n\n"
        "Use this tool when:\n"
        "- The task is ambiguous and you need the user to choose an approach\n"
        "- You want post-task feedback ('How did that work out?')\n"
        "- You want to offer to save a skill or update memory\n"
        "- A decision has meaningful trade-offs the user should weigh in on\n\n"
        "Do NOT use this tool for simple yes/no confirmation of dangerous "
        "commands (the terminal tool handles that). Prefer making a reasonable "
        "default choice yourself when the decision is low-stakes."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The question to present to the user.",
            },
            "choices": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": MAX_CHOICES,
                "description": (
                    "Up to 4 answer choices. Omit this parameter entirely to "
                    "ask an open-ended question. When provided, the UI "
                    "automatically appends an 'Other (type your answer)' option."
                ),
            },
        },
        "required": ["question"],
    },
}


# --- Registry ---
from tools.registry import registry, tool_error

registry.register(
    name="clarify",
    toolset="clarify",
    schema=CLARIFY_SCHEMA,
    handler=lambda args, **kw: clarify_tool(
        question=args.get("question", ""),
        choices=args.get("choices"),
        callback=kw.get("callback"),
    ),
    check_fn=check_clarify_requirements,
    emoji="❓",
)
