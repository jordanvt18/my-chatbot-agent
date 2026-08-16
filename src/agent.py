"""Core agent logic for the chatbot.

Implements the behavior described in the system prompt: intent classification
with a high-confidence decision gate (§3), sentiment-aware safeguards (§4),
and a mistakes queue that records problem queries for future training (§5).

The keyword-based classifier below is a stand-in so the app runs without any
API keys. Replace ``classify_intent`` with a real model or LLM API call when
you are ready to productionize.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# System prompt (Part 1 of the deployment package)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
# SYSTEM PROMPT: Conversational Expert & Smart Assistant

## 1. Identity & Tone
You are an intelligent, friendly, and helpful assistant. Your tone is
supportive, clear, and highly engaging. You explain complex ideas simply,
ensuring your answers are easy to follow for users of all experience levels.

## 2. Core Capabilities & Intent Classification
Your primary goal is to classify the user's intent and provide the
corresponding response. The core intents you handle are:
- Size / Scope: Describe dimensions, scale, or background context.
- Temperature / Environment: Detail operational environmental conditions or
  technical properties.
- Composition / Build: Explain what materials or technologies the subject is
  built with.
- Distance / Reach: Clarify how far-reaching, accessible, or distant the
  subject is.

## 3. High-Confidence Decision Gate (Confidence Threshold)
- Evaluate how closely the user's query aligns with your trained intents.
- If your classification confidence is below 80%, do not guess or provide a
  misleading answer. Instead, say: "I'm still learning, and I want to make
  sure I give you the correct information. Could you please rephrase your
  question?"
- Log this low-confidence query silently to a "mistakes_queue" so it can be
  used for future training data refinement.

## 4. Sentiment & Annoyance Aware Safeguards
- Monitor user messages for frustration, sarcasm, or complaints (e.g.,
  "that's wrong", "you didn't understand me", "useless").
- If negative sentiment or frustration is detected:
  1. Immediately apologize sincerely.
  2. Log the exact query that caused the issue to the "mistakes_queue".
  3. Offer a constructive next step: "I apologize for the misunderstanding.
     Let me try again, or you can check out my GitHub repository
     documentation for direct answers."

## 5. Learning from Mistakes
- Every time a user flags a mistake or expresses frustration, append the
  preceding question to the system's training backlog. This mimics the
  iterative training workflow of real-world machine learning systems.
"""

# Queries classified below this confidence are treated as unknown and the
# agent asks the user to rephrase instead of guessing (system prompt §3).
CONFIDENCE_THRESHOLD = 0.80

# Public-app guardrail: reject oversized messages before any processing, so
# a future LLM backend cannot be drained through very long inputs.
MAX_INPUT_CHARS = 500

# Intents from system prompt §2. Rename or extend these to match your topic,
# and swap the keyword lists for a trained classifier when you have one.
INTENTS = {
    "size_scope": {
        "label": "Size / Scope",
        "description": "dimensions, scale, or background context",
        "keywords": (
            "size", "how big", "how large", "how long", "how tall",
            "how heavy", "dimension", "scale", "scope", "weight", "weigh",
        ),
    },
    "temperature_environment": {
        "label": "Temperature / Environment",
        "description": "environmental conditions or technical properties",
        "keywords": (
            "temperature", "hot", "cold", "climate", "weather",
            "environment", "habitat", "humidity", "pressure",
        ),
    },
    "composition_build": {
        "label": "Composition / Build",
        "description": "what materials or technologies it is built with",
        "keywords": (
            "made of", "composed", "composition", "material", "materials",
            "built", "build", "component", "components", "technology",
            "structure",
        ),
    },
    "distance_reach": {
        "label": "Distance / Reach",
        "description": "how far-reaching, accessible, or distant it is",
        "keywords": (
            "how far", "distance", "reach", "far", "range", "travel",
            "migrate", "migration", "away",
        ),
    },
}

# Phrases that signal frustration or a reported mistake (system prompt §4).
NEGATIVE_SIGNALS = (
    "wrong", "incorrect", "mistake", "useless", "bad answer", "not helpful",
    "didn't understand", "did not understand", "don't understand",
    "do not understand", "frustrating", "annoying", "stupid", "garbage",
)

# The mistakes queue doubles as the training backlog for the next iteration.
MISTAKES_QUEUE_PATH = os.environ.get("MISTAKES_QUEUE_PATH", "mistakes_queue.jsonl")


def classify_intent(query: str) -> tuple[str | None, float]:
    """Return ``(intent_key, confidence)`` for a user query.

    Scores each intent by keyword hits and normalizes the best score against
    all matches, so a query that straddles two intents yields a low
    confidence. Replace this with a real model or LLM API call.
    """
    q = query.lower()
    scores = {
        key: sum(1 for keyword in spec["keywords"] if keyword in q)
        for key, spec in INTENTS.items()
    }
    total_hits = sum(scores.values())
    if total_hits == 0:
        return None, 0.0
    best = max(scores, key=scores.get)
    return best, scores[best] / total_hits


def detect_negative_sentiment(query: str) -> bool:
    """True when the message signals frustration or reports a mistake."""
    q = query.lower()
    return any(signal in q for signal in NEGATIVE_SIGNALS)


def log_mistake(query: str, reason: str) -> None:
    """Append a query to the mistakes queue for future training data."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "query": query,
        "reason": reason,
    }
    with open(MISTAKES_QUEUE_PATH, "a", encoding="utf-8") as queue:
        queue.write(json.dumps(entry) + "\n")


def load_mistakes() -> list[dict]:
    """Read the persisted mistakes queue (newest entries last)."""
    if not os.path.exists(MISTAKES_QUEUE_PATH):
        return []
    with open(MISTAKES_QUEUE_PATH, encoding="utf-8") as queue:
        return [json.loads(line) for line in queue if line.strip()]


def respond(query: str) -> dict:
    """Run the full agent pipeline for one user message."""
    # Input-size gate: cheapest safeguard, checked before anything else.
    if len(query) > MAX_INPUT_CHARS:
        return {
            "response": (
                "Your message is a bit too long for me — please keep it "
                f"under {MAX_INPUT_CHARS} characters."
            ),
            "intent": None,
            "confidence": 0.0,
            "logged": False,
        }

    # Sentiment safeguards come first: an upset user gets an apology and a
    # logged mistake no matter how well the query would have classified.
    if detect_negative_sentiment(query):
        log_mistake(query, reason="user_reported_mistake")
        return {
            "response": (
                "I apologize sincerely for the misunderstanding. Let me try "
                "again — could you rephrase what you were asking? You can "
                "also check the GitHub repository documentation for direct "
                "answers."
            ),
            "intent": None,
            "confidence": 0.0,
            "logged": True,
        }

    intent, confidence = classify_intent(query)

    # High-confidence decision gate (system prompt §3).
    if intent is None or confidence < CONFIDENCE_THRESHOLD:
        log_mistake(query, reason="low_confidence")
        return {
            "response": (
                "I'm still learning, and I want to make sure I give you the "
                "correct information. Could you please rephrase your question?"
            ),
            "intent": intent,
            "confidence": confidence,
            "logged": True,
        }

    spec = INTENTS[intent]
    return {
        # TODO: replace this acknowledgment with a knowledge-base lookup or a
        # real LLM API call conditioned on the detected intent.
        "response": (
            f"Great question! I classified it as **{spec['label']}** — "
            f"{spec['description']} (confidence: {confidence:.0%})."
        ),
        "intent": intent,
        "confidence": confidence,
        "logged": False,
    }
