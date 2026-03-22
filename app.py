"""
app.py — Streamlit UI for The Debate Court.
Dark courtroom theme · Rubric scoring · Clear final stand.
"""

import streamlit as st
import os
from dotenv import load_dotenv
from openai import OpenAI
from debate_engine import (
    detect_domain, get_clarifying_questions, build_focused_topic,
    run_debate_round, run_final_verdict, needs_disclaimer,
)

load_dotenv()
st.set_page_config(page_title="The Debate Court", page_icon="⚖️", layout="wide")

# ── Theme CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@500;700&family=Crimson+Pro:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
:root {
    --bg:#080b0f;--surface:#10141a;--border:#1e2530;
    --gold:#c9a84c;--ron:#e05c2a;--harry:#4a9eda;--hermione:#9b6fd4;
    --text:#d4d4d4;--dim:#7a8291;
}
.stApp{background:var(--bg)}
h1,h2,h3{font-family:'Cinzel',serif!important}
h1{color:var(--gold)!important;text-align:center;letter-spacing:2px}
.stMarkdown,.stMarkdown p,li{font-family:'Crimson Pro',serif!important;font-size:1.05rem;color:var(--text)}
.agent-card{background:var(--surface);border-radius:8px;padding:1.1rem;margin-bottom:.8rem;border-left:4px solid var(--border)}
.agent-card.ron{border-left-color:var(--ron)}.agent-card.harry{border-left-color:var(--harry)}.agent-card.hermi{border-left-color:var(--hermione)}
.agent-name{font-family:'Cinzel',serif;font-weight:700;font-size:.95rem;margin-bottom:.4rem;letter-spacing:1px}
.agent-card.ron .agent-name{color:var(--ron)}.agent-card.harry .agent-name{color:var(--harry)}.agent-card.hermi .agent-name{color:var(--hermione)}
.agent-card .body{font-family:'Crimson Pro',serif;line-height:1.6;color:var(--text)}
.score-chip{display:inline-block;padding:.2rem .65rem;border-radius:20px;font-family:'JetBrains Mono',monospace;font-weight:500;font-size:.82rem;margin-right:.4rem}
.score-chip.ron{background:#e05c2a22;color:var(--ron);border:1px solid var(--ron)}
.score-chip.harry{background:#4a9eda22;color:var(--harry);border:1px solid var(--harry)}
.score-chip.win{background:#c9a84c33;color:var(--gold);border:1px solid var(--gold)}
.verdict-badge{display:inline-block;padding:.4rem 1.2rem;border-radius:6px;font-family:'Cinzel',serif;font-weight:700;font-size:1.1rem;letter-spacing:1px;margin:.5rem 0}
.verdict-badge.winner{background:var(--gold);color:var(--bg)}.verdict-badge.balanced{background:#2a5a3a;color:#7dde9a}.verdict-badge.stalemate{background:#3a2a2a;color:#de7d7d}
.round-header{font-family:'Cinzel',serif;color:var(--gold);font-size:1.1rem;border-bottom:1px solid var(--border);padding-bottom:.3rem;margin:1.2rem 0 .8rem;letter-spacing:1px}
.appeal-block{background:#0d1117;border:1px solid var(--border);border-radius:6px;padding:.7rem .9rem;margin-top:.4rem;font-size:.9rem}
.appeal-label{font-family:'JetBrains Mono',monospace;font-size:.72rem;text-transform:uppercase;letter-spacing:1px;margin-bottom:.2rem}
.rubric-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:.6rem 0}
.rubric-item{background:#0d1117;border:1px solid var(--border);border-radius:6px;padding:.5rem .7rem;font-family:'JetBrains Mono',monospace;font-size:.78rem}
.rubric-label{color:var(--dim);font-size:.7rem;text-transform:uppercase;letter-spacing:.5px}
.stand-box{background:#c9a84c12;border:2px solid var(--gold);border-radius:10px;padding:1.2rem;margin:.8rem 0}
.stand-title{font-family:'Cinzel',serif;color:var(--gold);font-size:1rem;margin-bottom:.5rem;letter-spacing:1px}
.stand-text{font-family:'Crimson Pro',serif;font-size:1.15rem;color:var(--text);font-weight:600;line-height:1.5}
.support-point{background:var(--surface);border-left:3px solid var(--gold);padding:.5rem .8rem;margin:.4rem 0;border-radius:0 6px 6px 0;font-family:'Crimson Pro',serif;font-size:.95rem;color:var(--text)}
.stSidebar{background:#0a0e14!important}
.dim-text{color:var(--dim);font-size:.9rem}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────
def card(agent, label, emoji, content):
    st.markdown(f'<div class="agent-card {agent}"><div class="agent-name">{emoji} {label}</div><div class="body">{content}</div></div>', unsafe_allow_html=True)

def rubric_display(ron_scores, harry_scores, ron_w, harry_w, round_winner):
    """Show the 4-criterion rubric breakdown + weighted totals + round winner."""
    labels = {"evidence": "Evidence (35%)", "logic": "Logic (25%)", "practical": "Practical (25%)", "honesty": "Honesty (15%)"}
    html = '<div class="rubric-grid">'
    for key, lbl in labels.items():
        rs = ron_scores.get(key, "?")
        hs = harry_scores.get(key, "?")
        html += f'<div class="rubric-item"><div class="rubric-label">{lbl}</div><span style="color:var(--ron)">🔥 {rs}</span> &nbsp;vs&nbsp; <span style="color:var(--harry)">💧 {hs}</span></div>'
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)
    st.markdown(f'''
        <span class="score-chip ron">🔥 Ron: {ron_w}/10</span>
        <span class="score-chip harry">💧 Harry: {harry_w}/10</span>
        <span class="score-chip win">👑 Round: {round_winner}</span>
    ''', unsafe_allow_html=True)


# ── API key ───────────────────────────────────────────────────────────
def get_api_key():
    if hasattr(st, "secrets") and "OPENAI_API_KEY" in st.secrets:
        return st.secrets["OPENAI_API_KEY"]
    env_key = os.getenv("OPENAI_API_KEY")
    if env_key: return env_key
    return st.session_state.get("sidebar_key") or None


# ── Session state ─────────────────────────────────────────────────────
DEFAULTS = {
    "phase": "setup", "topic": "", "domain": "general", "depth": 2,
    "focused_topic": "", "clarify_qs": [], "clarify_answers": {},
    "rounds": [], "current_round": 1, "verdict": None,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ── Sidebar ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚖️ Court Settings")
    sk = st.text_input("OpenAI API Key", type="password", placeholder="sk-...", key="sidebar_key_input")
    if sk: st.session_state["sidebar_key"] = sk

    depth_map = {"Quick (1 round)": 1, "Standard (2 rounds)": 2, "Deep Court (3 rounds)": 3}
    chosen = st.radio("Debate Depth", list(depth_map.keys()), index=1)
    st.session_state["depth"] = depth_map[chosen]

    st.divider()
    if st.button("🔄 New Session", use_container_width=True):
        for k, v in DEFAULTS.items(): st.session_state[k] = v
        st.rerun()

    st.markdown("""<div class="dim-text" style="margin-top:1rem;">
        <b>Agents</b><br>
        🔥 <span style="color:#e05c2a">Ron</span> — Gen-Z Brainstormer<br>
        💧 <span style="color:#4a9eda">Harry</span> — Seasoned Realist<br>
        🧙‍♀️ <span style="color:#9b6fd4">Hermione</span> — Impartial Judge<br><br>
        <b>Model:</b> GPT-4o-mini (cost-optimized)
    </div>""", unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────
st.markdown("# ⚖️ THE DEBATE COURT")
st.markdown('<p style="text-align:center;color:#7a8291;font-family:Crimson Pro,serif;">Gen-Z energy vs seasoned wisdom. One impartial verdict.</p>', unsafe_allow_html=True)


# ── SETUP ─────────────────────────────────────────────────────────────
if st.session_state["phase"] == "setup":
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        topic = st.text_input("Enter a debate topic", placeholder="e.g. Should companies enforce return-to-office?", label_visibility="collapsed")
        if st.button("⚖️ Open Court", use_container_width=True, type="primary") and topic.strip():
            api_key = get_api_key()
            if not api_key:
                st.error("Please provide an OpenAI API key in the sidebar.")
            else:
                st.session_state["topic"] = topic.strip()
                st.session_state["domain"] = detect_domain(topic)
                client = OpenAI(api_key=api_key)
                with st.spinner("🧙‍♀️ Hermione is reviewing the case..."):
                    qs = get_clarifying_questions(client, topic)
                if qs:
                    st.session_state["clarify_qs"] = qs
                    st.session_state["phase"] = "clarify"
                else:
                    st.session_state["focused_topic"] = topic.strip()
                    st.session_state["phase"] = "debate"
                st.rerun()


# ── CLARIFY ───────────────────────────────────────────────────────────
elif st.session_state["phase"] == "clarify":
    st.markdown(f'<div class="round-header">📋 Pre-Debate — {st.session_state["topic"]}</div>', unsafe_allow_html=True)
    st.markdown(f'<span class="dim-text">Domain: <b>{st.session_state["domain"].title()}</b></span>', unsafe_allow_html=True)
    card("hermi", "HERMIONE", "🧙‍♀️", "Before we begin, let me focus this debate:")

    answers = {}
    for i, q in enumerate(st.session_state["clarify_qs"]):
        answers[q["q"]] = st.radio(q["q"], q["options"], key=f"cq_{i}")

    if st.button("✅ Proceed to Debate", type="primary"):
        st.session_state["clarify_answers"] = answers
        st.session_state["focused_topic"] = build_focused_topic(st.session_state["topic"], answers)
        st.session_state["phase"] = "debate"
        st.rerun()


# ── DEBATE ────────────────────────────────────────────────────────────
elif st.session_state["phase"] == "debate":
    api_key = get_api_key()
    if not api_key: st.error("API key missing."); st.stop()

    client = OpenAI(api_key=api_key)
    topic = st.session_state["focused_topic"]
    domain = st.session_state["domain"]
    total = st.session_state["depth"]
    current = st.session_state["current_round"]

    # Show past rounds
    for i, r in enumerate(st.session_state["rounds"], 1):
        sc = r["score"]
        st.markdown(f'<div class="round-header">Round {i} — Winner: {sc.get("roundWinner","?")}</div>', unsafe_allow_html=True)
        col_r, col_h = st.columns(2)
        with col_r: card("ron", "RON — Gen-Z Brainstormer", "🔥", r["ron_arg"])
        with col_h: card("harry", "HARRY — Seasoned Realist", "💧", r["harry_arg"])

        with st.expander(f"📊 Scorecard & Appeals — Round {i}"):
            rubric_display(
                sc.get("ronScores", {}), sc.get("harryScores", {}),
                sc.get("ronWeighted", "?"), sc.get("harryWeighted", "?"),
                sc.get("roundWinner", "?")
            )
            acol1, acol2 = st.columns(2)
            with acol1:
                st.markdown(f'<div class="appeal-block"><div class="appeal-label" style="color:#e05c2a">🔥 Ron\'s appeal</div>{r["ron_appeal"]}<br><span class="dim-text">⚖️ {sc.get("ronAppealResult","")}</span></div>', unsafe_allow_html=True)
                st.markdown(f'<span class="dim-text">📝 {sc.get("ronFeedback","")}</span>', unsafe_allow_html=True)
            with acol2:
                st.markdown(f'<div class="appeal-block"><div class="appeal-label" style="color:#4a9eda">💧 Harry\'s appeal</div>{r["harry_appeal"]}<br><span class="dim-text">⚖️ {sc.get("harryAppealResult","")}</span></div>', unsafe_allow_html=True)
                st.markdown(f'<span class="dim-text">📝 {sc.get("harryFeedback","")}</span>', unsafe_allow_html=True)

            card("hermi", "HERMIONE — Assessment", "🧙‍♀️", sc.get("assessment", ""))
            if sc.get("challengeQuestion"):
                st.markdown(f'<span class="dim-text">❓ <b>Next round challenge:</b> {sc["challengeQuestion"]}</span>', unsafe_allow_html=True)

    # Next round or verdict
    if current <= total:
        st.markdown(f'<div class="round-header">Round {current} of {total}</div>', unsafe_allow_html=True)

        user_steer = ""
        if current > 1:
            user_steer = st.text_input("💡 Steer the debate (optional)", placeholder="e.g. Focus on employee wellbeing", key=f"steer_{current}", label_visibility="collapsed")

        if st.button(f"⚔️ Begin Round {current}", type="primary", use_container_width=True):
            history = ""
            for i, r in enumerate(st.session_state["rounds"], 1):
                sc = r["score"]
                history += f"Round {i}: Ron {sc.get('ronWeighted','?')}/10 vs Harry {sc.get('harryWeighted','?')}/10. Winner: {sc.get('roundWinner','?')}.\n"

            with st.spinner(f"⚔️ Round {current} in session..."):
                result = run_debate_round(client, domain, topic, current, total, history, user_steer)

            st.session_state["rounds"].append(result)
            st.session_state["current_round"] = current + 1
            if current == total:
                st.session_state["phase"] = "verdict_running"
            st.rerun()
    else:
        st.session_state["phase"] = "verdict_running"
        st.rerun()


# ── VERDICT RUNNING ───────────────────────────────────────────────────
elif st.session_state["phase"] == "verdict_running":
    api_key = get_api_key()
    client = OpenAI(api_key=api_key)
    with st.spinner("🧙‍♀️ Hermione is deliberating..."):
        verdict = run_final_verdict(client, st.session_state["domain"], st.session_state["focused_topic"], st.session_state["rounds"])
    st.session_state["verdict"] = verdict
    st.session_state["phase"] = "verdict"
    st.rerun()


# ── VERDICT ───────────────────────────────────────────────────────────
elif st.session_state["phase"] == "verdict":
    # Collapsed round history
    for i, r in enumerate(st.session_state["rounds"], 1):
        sc = r["score"]
        with st.expander(f"📜 Round {i} — Ron {sc.get('ronWeighted','?')} vs Harry {sc.get('harryWeighted','?')} → {sc.get('roundWinner','?')}"):
            col_r, col_h = st.columns(2)
            with col_r: card("ron", "RON", "🔥", r["ron_arg"])
            with col_h: card("harry", "HARRY", "💧", r["harry_arg"])
            rubric_display(sc.get("ronScores",{}), sc.get("harryScores",{}), sc.get("ronWeighted","?"), sc.get("harryWeighted","?"), sc.get("roundWinner","?"))

    v = st.session_state["verdict"]
    outcome = v.get("outcomeType", "stalemate")

    # Final verdict header
    st.markdown('<div class="round-header">⚖️ FINAL VERDICT</div>', unsafe_allow_html=True)
    st.markdown(f'<span class="verdict-badge {outcome}">{v.get("outcomeLabel", "Verdict")}</span>', unsafe_allow_html=True)

    # THE STAND — the clear conclusion
    stand = v.get("stand", "")
    points = v.get("supportingPoints", [])
    if stand:
        st.markdown(f'''<div class="stand-box">
            <div class="stand-title">📌 The court's stand</div>
            <div class="stand-text">{stand}</div>
        </div>''', unsafe_allow_html=True)

    if points:
        st.markdown('<div class="dim-text" style="margin-top:.6rem;margin-bottom:.3rem;font-family:Cinzel,serif;letter-spacing:1px;">Supporting evidence</div>', unsafe_allow_html=True)
        for p in points:
            st.markdown(f'<div class="support-point">→ {p}</div>', unsafe_allow_html=True)

    # Ruling
    card("hermi", "HERMIONE — Final Ruling", "🧙‍♀️", v.get("verdict", ""))

    # Strengths side by side
    col1, col2 = st.columns(2)
    with col1:
        strengths = v.get("ronStrengths", [])
        s_html = "<br>".join(f"• {s}" for s in strengths) if isinstance(strengths, list) else strengths
        card("ron", "Ron's strengths", "🔥", s_html)
    with col2:
        strengths = v.get("harryStrengths", [])
        s_html = "<br>".join(f"• {s}" for s in strengths) if isinstance(strengths, list) else strengths
        card("harry", "Harry's strengths", "💧", s_html)

    # Key insight + confidence
    st.markdown(f'''<div class="agent-card hermi" style="border-left-color:var(--gold)">
        <div class="agent-name" style="color:var(--gold)">💡 Key insight</div>
        <div class="body">{v.get("keyInsight","")}</div>
        <div style="margin-top:.4rem">
            <span class="score-chip" style="background:#c9a84c22;color:var(--gold);border:1px solid var(--gold)">Confidence: {v.get("confidence","?")}%</span>
        </div>
    </div>''', unsafe_allow_html=True)

    if v.get("disclaimer"):
        st.warning(f"⚠️ {v['disclaimer']}")

    if st.button("🔄 New Debate", type="primary", use_container_width=True):
        for k, val in DEFAULTS.items(): st.session_state[k] = val
        st.rerun()
