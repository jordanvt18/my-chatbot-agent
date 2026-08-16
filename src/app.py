"""Streamlit chat interface for the chatbot agent."""

import streamlit as st

try:  # supports `streamlit run src/app.py` from the project root
    from agent import (
        CONFIDENCE_THRESHOLD,
        INTENTS,
        SYSTEM_PROMPT,
        load_mistakes,
        respond,
    )
except ImportError:  # imported as part of the `src` package (e.g. by tests)
    from src.agent import (
        CONFIDENCE_THRESHOLD,
        INTENTS,
        SYSTEM_PROMPT,
        load_mistakes,
        respond,
    )

# Page config
st.set_page_config(page_title="AI Chatbot Agent", page_icon="🤖", layout="centered")

# Public-demo guardrail: each visitor session is capped so a single user can
# never drain the app (or a future paid LLM backend behind it).
MAX_MESSAGES_PER_SESSION = 25

# Initialize session state for memory and mistakes tracking
if "messages" not in st.session_state:
    st.session_state.messages = []
if "mistakes" not in st.session_state:
    st.session_state.mistakes = []
if "messages_used" not in st.session_state:
    st.session_state.messages_used = 0

st.title("🤖 My Deployed Chatbot Agent")
st.write("Pregúntame en español o inglés · Ask me in Spanish or English!")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# User Input
if user_input := st.chat_input("Type your question here..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    st.session_state.messages_used += 1
    if st.session_state.messages_used > MAX_MESSAGES_PER_SESSION:
        result = {
            "response": (
                "You've reached this demo's session limit 😊 Reload the "
                "page to start a fresh conversation."
            ),
            "intent": None,
            "confidence": 0.0,
            "logged": False,
        }
    else:
        result = respond(user_input)

    # Add assistant response to history
    st.session_state.messages.append(
        {"role": "assistant", "content": result["response"]}
    )
    with st.chat_message("assistant"):
        st.write(result["response"])

    if result["logged"]:
        st.session_state.mistakes.append(user_input)

# Sidebar for Monitoring "Mistakes List" (for learning and transparency)
with st.sidebar:
    st.header("ML Feedback Loop")
    st.write("Logged Mistakes for Retraining:")
    if st.session_state.mistakes:
        for idx, mistake in enumerate(st.session_state.mistakes, start=1):
            st.write(f"{idx}. {mistake}")
    else:
        st.write("No mistakes logged yet. The model is running smoothly!")

    st.divider()
    st.caption(f"Confidence threshold: {CONFIDENCE_THRESHOLD:.0%}")
    st.caption(
        "Intents: " + ", ".join(spec["label"] for spec in INTENTS.values())
    )
    st.caption(f"Persisted training backlog: {len(load_mistakes())} entries")
    remaining = max(0, MAX_MESSAGES_PER_SESSION - st.session_state.messages_used)
    st.caption(f"Session limit: {MAX_MESSAGES_PER_SESSION} messages ({remaining} left)")

    with st.expander("View system prompt"):
        st.markdown(SYSTEM_PROMPT)
