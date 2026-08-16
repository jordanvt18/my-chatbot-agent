# 🤖 My Chatbot Agent

A conversational AI agent built with Python and Streamlit, applying the
intent-classification, confidence-threshold, and feedback-loop concepts from
Dale Lane's *Machine Learning for Kids* to a deployed web app.

**💻 Try it live: <https://jordanvt18-chatbot-agent.streamlit.app/>**

## Features

- 🎯 **Intent classification** — routes each query to one of four configured
  intents (Size / Scope, Temperature / Environment, Composition / Build,
  Distance / Reach).
- 🌎 **Bilingual** — understands questions and answers in English and
  Spanish, so it works for family and classroom demos.
- 🛑 **Confidence gateway** — if classification confidence is below 80%, the
  agent asks the user to rephrase instead of guessing.
- 😊 **Sentiment safeguards** — detects frustration or mistake reports and
  responds with a sincere apology and a constructive next step.
- 🔄 **Mistakes backlog loop** — low-confidence and user-flagged queries are
  appended to a `mistakes_queue.jsonl` training backlog for the next
  iteration.

## Project structure

```text
my-chatbot-agent/
├── .github/
│   └── workflows/ci.yml    # Syntax check + smoke test on every push
├── src/
│   ├── __init__.py
│   ├── agent.py            # System prompt, intents, classifier, mistakes queue
│   └── app.py              # Streamlit chat interface
├── requirements.txt
├── README.md
└── .gitignore
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run src/app.py
```

## Publish to GitHub

```bash
git init -b main
git add .
git commit -m "Initial commit: chatbot agent with intent classification"
gh repo create my-chatbot-agent --public --source=. --push
```

(Or create the repository on github.com and use `git remote add origin` +
`git push -u origin main`.)

## Deploy to Streamlit Community Cloud

This app is deployed at
[jordanvt18-chatbot-agent.streamlit.app](https://jordanvt18-chatbot-agent.streamlit.app/).
It rebuilds automatically on every push to `main`. To deploy your own copy:

1. Push this repository to GitHub (see above).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and log in with
   your GitHub account.
3. Click **New app**, select this repository, the `main` branch, and
   `src/app.py` as the main file.
4. Click **Deploy!** — the agent is now live.

## Customization

- Edit the system prompt and intents in `src/agent.py`.
- Replace `classify_intent()` with a trained ML model or an LLM API call —
  the app flow stays the same.
- Review `mistakes_queue.jsonl` (git-ignored runtime data) to turn logged
  mistakes into training examples for the next iteration.

## Security & limits

This demo intentionally runs **without any API keys**: intent classification
is keyword-based and no data ever leaves the app. Guardrails in place:

- Messages are capped at 500 characters (`agent.MAX_INPUT_CHARS`).
- Each visitor session is capped at 25 messages (`app.MAX_MESSAGES_PER_SESSION`).
- `.env` and `.streamlit/secrets.toml` are git-ignored, so secrets can never
  reach the repository.

To plug in a real LLM later without exposing keys or draining a budget:

1. **Never hardcode a key.** Locally, put it in `.streamlit/secrets.toml`
   (git-ignored) and read it with `st.secrets["MY_LLM_KEY"]`. On Streamlit
   Community Cloud, set it in the app dashboard under **Settings → Secrets** —
   it is stored encrypted server-side and injected at runtime.
2. **Bound the spend.** LLM APIs bill per token (a token is roughly four
   characters, or three-quarters of a word), and the system prompt is resent
   with every message — keep it short, set `max_tokens` on replies, and
   configure a monthly spending cap plus alerts in the provider dashboard.
3. **Rotate on leak.** If a key is ever exposed, revoke and regenerate it
   immediately at the provider; removing it from the repo alone is not enough
   because git history keeps old commits.

## Acknowledgments

Inspired by the intent-classification and conversational feedback-loop
activities in Dale Lane's *Machine Learning for Kids*.

## Author

**Jordan Villon** — Lead Data Scientist & AI · MSc Economics

- GitHub: [jordanvt18](https://github.com/jordanvt18)
- Portfolio: [jordanvillont.github.io](https://jordanvillont.github.io/)
- LinkedIn: [jordanvillontorres](https://www.linkedin.com/in/jordanvillontorres/)
