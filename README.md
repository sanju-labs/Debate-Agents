# Debate Agents

An AI-powered debate app where two agents argue opposing sides, a judge scores every round, and a final verdict is delivered — no vague summaries.

---

## The Cast

| Agent | Role |
|---|---|
| 🔥 **Ron** | Bold challenger — future-focused, disruptive |
| 🧭 **Harry** | Seasoned realist — grounded in consequences |
| 🏛️ **Hermione** | Impartial judge — scores rounds, issues verdict |

---

## How It Works

```
User enters a topic
        │
        ▼
Domain is detected
(tech / business / legal / medical / financial)
        │
        ▼
Hermione asks up to 3 clarifying questions
        │
        ▼
┌─── Debate Round ────────────────────────┐
│                                         │
│  Ron     → Opening argument             │
│  Harry   → Rebuttal                     │
│  Ron     → Final appeal                 │
│  Harry   → Final appeal                 │
│                                         │
│  Hermione scores on:                    │
│    · Evidence quality                   │
│    · Logical coherence                  │
│    · Practical viability                │
│    · Intellectual honesty               │
└─────────────────────────────────────────┘
        │
   Repeats 1–3 rounds
        │
        ▼
Final Verdict
  · Winner declared
  · Direct answer to the question
  · Key insight + confidence score
  · Domain disclaimer if needed
```

---

## Stack

- **UI** — Streamlit
- **LLM** — OpenAI `gpt-4o-mini`
- **Config** — `.env` via `python-dotenv`
- **State** — Streamlit session state
- **Output** — JSON-constrained judging and verdict prompts

---

## Running Locally

```bash
# Install dependencies
pip install -r requirements.txt

# Add your API key
echo "OPENAI_API_KEY=your_key_here" > .env

# Start the app
streamlit run app.py
```

> For Streamlit Cloud, use `st.secrets["OPENAI_API_KEY"]` instead.

---

## Project Structure

```
app.py             ← UI, session flow, rendering
debate_engine.py   ← Agents, scoring, verdict logic
requirements.txt
streamlit_config.toml
```

---

## Roadmap

- [ ] Export debate transcripts
- [ ] Show token usage per session
- [ ] Retrieval-backed arguments with citations
- [ ] Persistent debate history
- [ ] More agent archetypes
