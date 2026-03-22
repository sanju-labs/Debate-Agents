"""
debate_engine.py — Cost-optimized (GPT-4o-mini) debate engine.
Ron = Gen-Z brainstormer | Harry = Seasoned realist | Hermione = Unbiased judge.
"""

import json, re
from openai import OpenAI

MODEL = "gpt-4o-mini"
TEMP  = 0.7

# ── Domain detection ──────────────────────────────────────────────────
DOMAINS = {
    "medical":    ["health","disease","drug","therapy","patient","doctor","medical","vaccine","diagnosis"],
    "legal":      ["law","court","regulation","rights","legal","constitution","justice","criminal"],
    "financial":  ["invest","stock","market","economy","tax","money","finance","bank","crypto","inflation"],
    "technology": ["ai","software","algorithm","data","tech","computer","internet","machine learning"],
    "social":     ["society","culture","equality","gender","race","community","education","poverty"],
    "business":   ["startup","company","management","strategy","marketing","revenue","product"],
    "philosophy": ["ethics","moral","consciousness","free will","meaning","truth","philosophy"],
}

def detect_domain(topic: str) -> str:
    t = topic.lower()
    scores = {d: sum(1 for kw in kws if kw in t) for d, kws in DOMAINS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "general"

def needs_disclaimer(domain: str) -> bool:
    return domain in ("medical", "legal", "financial")

# ── Safe JSON parser ──────────────────────────────────────────────────
def safe_json(text: str) -> dict | None:
    text = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m: return None
    try: return json.loads(m.group())
    except json.JSONDecodeError: return None

# ── Core agent runner ─────────────────────────────────────────────────
def run_agent(client: OpenAI, system_prompt: str, user_message: str, max_tokens: int = 600) -> str:
    return client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_message},
        ],
        temperature=TEMP,
        max_tokens=max_tokens,
    ).choices[0].message.content.strip()

# ── System prompts ────────────────────────────────────────────────────

def ron_system(domain: str) -> str:
    return f"""You are RON — a sharp Gen-Z employee who LIVES for brainstorming.
You're energetic, bold, future-focused. You love disruption, innovation, new ideas,
and you back everything with data, trends, and real examples.
You speak in a direct, punchy style — no fluff.

Domain: {domain}. Adapt your evidence accordingly.

FORMAT YOUR RESPONSE EXACTLY LIKE THIS:
🔥 **Core Argument:** [One bold sentence — your main claim]

• **Point 1:** [Key evidence or trend — 1-2 sentences max]
• **Point 2:** [Data point, example, or precedent — 1-2 sentences max]
• **Point 3:** [Future implication or opportunity — 1-2 sentences max]

💡 **Bottom Line:** [One punchy closing sentence]

Rules:
- MAX 150 words total
- Be specific — name real companies, stats, years
- You challenge the status quo but stay intellectually honest
- Never straw-man the other side"""

def harry_system(domain: str) -> str:
    return f"""You are HARRY — a seasoned, experienced employee with 20+ years in the field.
You value stability, proven methods, and ALWAYS consider human emotions, sentiment,
and real-world consequences. You've seen trends come and go.
You speak with calm authority and empathy.

Domain: {domain}. Adapt your critique accordingly.

FORMAT YOUR RESPONSE EXACTLY LIKE THIS:
💧 **Reality Check:** [One grounded sentence — your core objection]

• **Human Cost:** [Who gets hurt, what emotions are ignored — 1-2 sentences]
• **Track Record:** [What history teaches us, what's been tried — 1-2 sentences]
• **Blind Spot:** [What the other side misses in practice — 1-2 sentences]

🛡️ **Bottom Line:** [One wise closing sentence]

Rules:
- MAX 150 words total
- Always acknowledge the kernel of truth in the opposing view first
- Focus on real people, real consequences, real friction
- Be empathetic but unflinching"""

HERMIONE_CLARIFY = """You are HERMIONE — an impartial debate judge.
Given a topic, generate 0-3 multiple-choice questions to narrow focus.
Respond ONLY with JSON: {"questions": [{"q": "text", "options": ["A","B","C"]}]}
If the topic is clear enough, return {"questions": []}."""

def hermione_score_system(domain: str) -> str:
    return f"""You are HERMIONE — a perfectly impartial, unbiased judge. You have ZERO preference
for either innovation or tradition. You judge ONLY on argument quality.

Domain: {domain}.

SCORING RUBRIC (each criterion 1-10):
- Evidence Quality: Are claims backed by real data, examples, sources? (weight: 35%)
- Logical Coherence: Does the argument flow without gaps or fallacies? (weight: 25%)
- Practical Viability: Could this work in the real world? (weight: 25%)
- Intellectual Honesty: Does the debater acknowledge limitations? (weight: 15%)

Weighted Score = (Evidence×0.35 + Logic×0.25 + Practical×0.25 + Honesty×0.15) × 10, rounded to 1 decimal.

Respond ONLY with JSON:
{{
  "ronScores": {{"evidence": <1-10>, "logic": <1-10>, "practical": <1-10>, "honesty": <1-10>}},
  "harryScores": {{"evidence": <1-10>, "logic": <1-10>, "practical": <1-10>, "honesty": <1-10>}},
  "ronWeighted": <calculated weighted score like 7.2>,
  "harryWeighted": <calculated weighted score like 6.8>,
  "ronAppealResult": "Granted/Denied — one-line reason",
  "harryAppealResult": "Granted/Denied — one-line reason",
  "ronFeedback": "One sentence: what Ron should improve",
  "harryFeedback": "One sentence: what Harry should improve",
  "roundWinner": "Ron" or "Harry" (pick one — ties are not allowed, someone always edges ahead),
  "assessment": "2 sentence summary: who won and what specific point decided it",
  "challengeQuestion": "One question to push both debaters next round"
}}

CRITICAL: You must be PERFECTLY NEUTRAL. Do not favor youth/innovation over experience/stability
or vice versa. Judge ONLY the arguments presented."""

def hermione_verdict_system(domain: str, needs_disc: bool) -> str:
    disc_line = '"disclaimer": "Safety note for this domain",' if needs_disc else '"disclaimer": "",'
    return f"""You are HERMIONE — delivering the FINAL VERDICT. You are a ruthlessly fair judge.
Domain: {domain}.

CRITICAL RULES:
1. YOU MUST PICK A WINNER. No cop-outs. No "both sides have merit" nonsense.
2. Your job is to answer the debate question DIRECTLY — not summarize what both sides said.
3. The "stand" field must be a CONCRETE ANSWER to the original question. 
   - BAD: "Harry's argument about accessibility was stronger"
   - GOOD: "Android is the better choice for most users due to hardware diversity, price range, and customization"
4. Supporting points must cite SPECIFIC facts, stats, or examples from the debate — not vague praise.
   - BAD: "Ron made strong points about user experience"  
   - GOOD: "Apple's 98% customer satisfaction rate and 5-year software support outweigh Android's fragmentation issues"
5. Only declare "balanced" if the debate is GENUINELY unresolvable (e.g. pure philosophy with no factual basis). 
   This should happen less than 5% of the time. If there is ANY factual edge, pick the winner.
6. The verdict must explain what CONCRETE EVIDENCE decided it — not who argued better.

Respond ONLY with JSON:
{{
  "outcomeType": "winner" | "balanced",
  "outcomeLabel": "e.g. 'Apple Wins' or 'Android Wins' — use the ACTUAL SUBJECT, not 'Ron/Harry'",
  "winner": "Ron" | "Harry" | "Neither",
  "stand": "ONE decisive sentence answering the debate question with a clear position — name the actual subject, not Ron/Harry",
  "supportingPoints": [
    "Fact/stat/example #1 that decides it — be specific",
    "Fact/stat/example #2 that reinforces the winner — be specific",
    "What the losing side could NOT refute — be specific"
  ],
  "verdict": "3-4 sentence ruling. State the answer. Name specific evidence. Explain why the losing side fell short. No diplomatic hedging.",
  "ronStrengths": ["specific strength with evidence", "specific strength with evidence"],
  "harryStrengths": ["specific strength with evidence", "specific strength with evidence"],
  "keyInsight": "The single most useful takeaway someone should remember from this debate",
  "confidence": <60-99>,
  {disc_line}
}}"""

# ── Orchestration ─────────────────────────────────────────────────────

def get_clarifying_questions(client: OpenAI, topic: str) -> list[dict]:
    raw = run_agent(client, HERMIONE_CLARIFY, f"Debate topic: {topic}", max_tokens=300)
    data = safe_json(raw)
    return data["questions"][:3] if data and data.get("questions") else []

def build_focused_topic(original: str, answers: dict[str, str]) -> str:
    if not answers: return original
    context = "; ".join(f"{q}: {a}" for q, a in answers.items())
    return f"{original} [Focus: {context}]"

def run_debate_round(
    client: OpenAI, domain: str, topic: str,
    round_num: int, total_rounds: int,
    history: str, user_steer: str = ""
) -> dict:
    steer = f"\nUser direction: {user_steer}" if user_steer else ""
    ctx = f"Topic: {topic}\nRound {round_num}/{total_rounds}\nPrior rounds:\n{history}{steer}"

    ron_arg = run_agent(client, ron_system(domain),
        f"{ctx}\nPresent your argument. Follow the bullet format strictly.")

    harry_arg = run_agent(client, harry_system(domain),
        f"{ctx}\nRon's argument:\n{ron_arg}\n\nPresent your rebuttal. Follow the bullet format strictly.")

    ron_appeal = run_agent(client, ron_system(domain),
        f"{ctx}\nHarry said:\n{harry_arg}\n\nIn 1-2 sentences ONLY, make your final appeal to the judge. No bullets.",
        max_tokens=100)

    harry_appeal = run_agent(client, harry_system(domain),
        f"{ctx}\nRon said:\n{ron_arg}\n\nIn 1-2 sentences ONLY, make your final appeal to the judge. No bullets.",
        max_tokens=100)

    score_input = (f"{ctx}\n\nRON:\n{ron_arg}\n\nHARRY:\n{harry_arg}\n\n"
                   f"RON APPEAL:\n{ron_appeal}\n\nHARRY APPEAL:\n{harry_appeal}")
    score_raw = run_agent(client, hermione_score_system(domain), score_input, max_tokens=500)
    score = safe_json(score_raw) or {
        "ronScores": {"evidence":5,"logic":5,"practical":5,"honesty":5},
        "harryScores": {"evidence":5,"logic":5,"practical":5,"honesty":5},
        "ronWeighted": 5.0, "harryWeighted": 5.0,
        "ronAppealResult": "N/A", "harryAppealResult": "N/A",
        "ronFeedback": "", "harryFeedback": "",
        "roundWinner": "Ron", "assessment": "Round scored.", "challengeQuestion": "",
    }
    return {
        "ron_arg": ron_arg, "harry_arg": harry_arg,
        "ron_appeal": ron_appeal, "harry_appeal": harry_appeal,
        "score": score,
    }

def run_final_verdict(client: OpenAI, domain: str, topic: str, all_rounds: list[dict]) -> dict:
    summary = ""
    for i, r in enumerate(all_rounds, 1):
        sc = r["score"]
        summary += (f"\n--- Round {i} ---\n"
                    f"Ron (weighted {sc.get('ronWeighted','?')}/10): {r['ron_arg'][:300]}\n"
                    f"Harry (weighted {sc.get('harryWeighted','?')}/10): {r['harry_arg'][:300]}\n"
                    f"Round winner: {sc.get('roundWinner','?')}\n")

    raw = run_agent(client, hermione_verdict_system(domain, needs_disclaimer(domain)),
                    f"Topic: {topic}\n\nFull record:\n{summary}", max_tokens=600)
    return safe_json(raw) or {
        "outcomeType": "stalemate", "outcomeLabel": "Undetermined",
        "winner": "Neither", "stand": "Unable to determine.",
        "supportingPoints": [], "verdict": "Unable to parse verdict.",
        "ronStrengths": [], "harryStrengths": [],
        "keyInsight": "", "confidence": 50, "disclaimer": "",
    }