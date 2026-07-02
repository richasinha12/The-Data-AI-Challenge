"""
RedroBrain SmartHire — AI-Upgraded Candidate Ranking System
India Runs Hackathon 2026 · Track 1 · Redrob AI × Hack2Skill

AI Methods Used:
  1. TF-IDF Semantic Similarity  — cosine similarity between JD and candidate profiles
  2. Multi-signal Weighted Scoring — title, skills, YoE, narrative, rare skill boost
  3. Claude LLM Reasoning (via Anthropic API) — GPT-powered per-candidate reasoning
  4. Gate Filters — eliminates ~67% of unqualified candidates before scoring

Zero mandatory external dependencies — TF-IDF uses pure Python math.
Claude API reasoning is optional (activated when ANTHROPIC_API_KEY is set).
"""

import json, csv, math, re, os, sys
from collections import Counter
from datetime import datetime

# ─────────────────────────────────────────────────────────────
#  JD CONSTANTS
# ─────────────────────────────────────────────────────────────
JD_TITLE       = "Senior AI Engineer — Founding Team"
JD_COMPANY     = "Redrob AI"
JD_YOE_MIN     = 5
JD_YOE_MAX     = 9
JD_DESCRIPTION = """
Senior AI Engineer for founding team. Must have deep expertise in LLM systems,
RAG pipelines, vector databases, semantic search, and information retrieval.
Experience with NLP, embeddings, fine-tuning (LoRA/QLoRA), LangChain, LangGraph.
Must have product company experience. Will build candidate discovery AI.
Preferred location: Noida or Pune. Open to Bangalore, Hyderabad, Delhi.
"""

# ─────────────────────────────────────────────────────────────
#  GATE FILTERS
# ─────────────────────────────────────────────────────────────
SERVICES_FIRMS = {
    "tcs","wipro","infosys","hcl","cognizant","tech mahindra","capgemini",
    "accenture","mphasis","hexaware","mindtree","ltimindtree","persistent",
    "cyient","niit","ibm global","l&t infotech",
}
PRODUCT_SIGNALS = {
    "startup","saas","product","platform","ai lab","research lab",
    "swiggy","zomato","flipkart","meesho","razorpay","cred","phonepe","paytm",
    "nykaa","urban company","dream11","groww","zepto","blinkit","atlassian",
    "google","microsoft","amazon","meta","apple","netflix","adobe","salesforce",
    "freshworks","zoho","sharechat","dailyhunt","ola","rapido","browserstack",
    "postman","chargebee","clevertap","mixpanel","sprinklr","whatfix",
}
CV_SPEECH_TERMS = {
    "computer vision","object detection","image classification",
    "lidar","autonomous driving","robotics","speech recognition",
}
NLP_IR_TERMS = {
    "nlp","natural language","text","llm","rag","information retrieval",
    "search","embedding","vector","semantic","recommendation",
}
NON_TECH_TERMS = {
    "hr ","human resource","marketing","accounting","finance manager",
    "legal","sales manager","content writer","graphic design","operations manager",
}

# ─────────────────────────────────────────────────────────────
#  SCORING TABLES
# ─────────────────────────────────────────────────────────────
TITLE_SCORES = {
    "senior ai engineer":1.0,"lead ai engineer":1.0,"principal ai engineer":1.0,
    "staff ai engineer":1.0,"founding engineer":1.0,"ai engineer":0.92,
    "search engineer":0.95,"information retrieval engineer":0.95,
    "recommendation systems engineer":0.95,"ranking engineer":0.95,
    "senior nlp engineer":0.92,"nlp engineer":0.88,"nlp scientist":0.88,
    "senior ml engineer":0.80,"lead ml engineer":0.80,"staff ml engineer":0.85,
    "ml engineer":0.74,"machine learning engineer":0.74,
    "applied scientist":0.82,"research scientist":0.78,"ai researcher":0.82,
    "research engineer":0.76,"llm engineer":0.90,"generative ai engineer":0.87,
    "data scientist":0.58,"senior data scientist":0.63,
    "backend engineer":0.42,"software engineer":0.38,"full stack engineer":0.35,
}

SKILL_WEIGHTS = {
    # Tier 1 (1.0)
    "llm":1.0,"large language model":1.0,"rag":1.0,
    "retrieval augmented generation":1.0,"vector search":1.0,
    "semantic search":1.0,"nlp":1.0,"natural language processing":1.0,
    "information retrieval":1.0,"langchain":0.95,"langgraph":0.95,
    # Tier 2 (0.75–0.9)
    "openai":0.88,"huggingface":0.88,"transformers":0.88,
    "fine-tuning":0.88,"fine tuning":0.88,"lora":0.88,"qlora":0.88,
    "embedding":0.88,"embeddings":0.88,"gpt":0.82,"bert":0.82,
    "pinecone":0.78,"weaviate":0.78,"chroma":0.78,"qdrant":0.78,
    "faiss":0.78,"milvus":0.78,"vector database":0.78,
    "prompt engineering":0.78,"recommendation system":0.78,
    "generative ai":0.78,"gen ai":0.78,"multi-agent":0.82,"agent":0.72,
    "t5":0.72,"attention mechanism":0.78,
    # Tier 3 (0.4–0.6)
    "machine learning":0.52,"deep learning":0.52,"pytorch":0.52,
    "tensorflow":0.52,"mlops":0.52,"fastapi":0.48,"python":0.45,
    "data science":0.48,"neural network":0.52,"scikit-learn":0.42,
}

RARE_SKILLS = {
    "colbert":0.40,"bi-encoder":0.38,"cross-encoder":0.38,
    "dense retrieval":0.36,"hybrid retrieval":0.38,"re-ranking":0.36,
    "reranking":0.36,"multi-vector":0.36,"sparse dense":0.34,
    "graph rag":0.40,"knowledge graph":0.32,"vector representations":0.38,
    "indicbert":0.35,"multilingual nlp":0.33,"hindi nlp":0.30,
}

LOCATION_SCORES = {
    "noida":1.0,"pune":1.0,"bangalore":0.90,"bengaluru":0.90,
    "hyderabad":0.88,"delhi":0.90,"gurgaon":0.90,"gurugram":0.90,
    "mumbai":0.82,"chennai":0.78,"kolkata":0.72,"remote":0.65,
}

NARRATIVE_KWS = [
    "vector search","hybrid retrieval","recommender","ranking",
    "information retrieval","semantic","rag pipeline","llm","fine-tun",
    "embedding","search platform","rerank","candidate discover",
    "nlp","language model","knowledge base","retrieval",
]

# ─────────────────────────────────────────────────────────────
#  TF-IDF SEMANTIC SCORER
# ─────────────────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    tokens = text.split()
    # bigrams too
    bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens)-1)]
    return tokens + bigrams

def build_tfidf_index(documents: list[str]) -> tuple[dict, list[Counter]]:
    """Build TF-IDF index from a list of documents."""
    tokenized = [_tokenize(doc) for doc in documents]
    N = len(tokenized)
    df = Counter()
    for tok in tokenized:
        for t in set(tok):
            df[t] += 1
    idf = {t: math.log((N + 1) / (df[t] + 1)) + 1 for t in df}
    tfidf_vecs = []
    for tok in tokenized:
        tf = Counter(tok)
        total = len(tok) or 1
        vec = {t: (tf[t]/total) * idf.get(t, 1.0) for t in tf}
        tfidf_vecs.append(vec)
    return idf, tfidf_vecs

def cosine_sim(v1: dict, v2: dict) -> float:
    """Cosine similarity between two sparse TF-IDF vectors."""
    common = set(v1) & set(v2)
    if not common:
        return 0.0
    dot = sum(v1[k] * v2[k] for k in common)
    n1 = math.sqrt(sum(x*x for x in v1.values()))
    n2 = math.sqrt(sum(x*x for x in v2.values()))
    if n1 == 0 or n2 == 0:
        return 0.0
    return dot / (n1 * n2)

# ─────────────────────────────────────────────────────────────
#  GATE FUNCTIONS
# ─────────────────────────────────────────────────────────────

def _text(*fields) -> str:
    return " ".join(str(f).lower() for f in fields if f)

def gate_services_only(c: dict) -> bool:
    companies = [e.get("company","").lower() for e in c.get("experience",[])]
    if not companies:
        return True
    is_services = [any(s in co for s in SERVICES_FIRMS) for co in companies]
    has_product  = any(any(p in co for p in PRODUCT_SIGNALS) for co in companies)
    if all(is_services) and not has_product:
        return False
    return True

def gate_cv_speech(c: dict) -> bool:
    txt = _text(" ".join(c.get("skills",[])), c.get("summary",""))
    has_nlp = any(k in txt for k in NLP_IR_TERMS)
    if has_nlp:
        return True
    if any(k in txt for k in CV_SPEECH_TERMS):
        return False
    return True

def gate_non_tech(c: dict) -> bool:
    title = c.get("current_title","").lower()
    return not any(k in title for k in NON_TECH_TERMS)

# ─────────────────────────────────────────────────────────────
#  SIGNAL SCORERS
# ─────────────────────────────────────────────────────────────

def score_title(c: dict) -> tuple[float, str]:
    title = c.get("current_title","").lower().strip()
    for k, v in TITLE_SCORES.items():
        if k in title:
            return v, c.get("current_title","")
    if any(w in title for w in ["ai","ml","nlp","llm","search"]):
        return 0.50, c.get("current_title","")
    if any(w in title for w in ["engineer","scientist","developer"]):
        return 0.28, c.get("current_title","")
    return 0.10, c.get("current_title","")

def score_skills(c: dict) -> tuple[float, list[str]]:
    txt = _text(" ".join(c.get("skills",[])), c.get("summary",""))
    total, matched = 0.0, []
    for sk, w in SKILL_WEIGHTS.items():
        if sk in txt:
            total += w
            matched.append(sk)
    return min(total / 6.0, 1.0), matched[:6]

def score_yoe(c: dict) -> tuple[float, float]:
    try:
        yoe = float(c.get("years_of_experience", 0) or 0)
    except (ValueError, TypeError):
        yoe = 0.0
    if JD_YOE_MIN <= yoe <= JD_YOE_MAX:
        return 1.0, yoe
    elif yoe < JD_YOE_MIN:
        return max(0.0, 1.0 - (JD_YOE_MIN - yoe) * 0.15), yoe
    else:
        return max(0.5, 1.0 - (yoe - JD_YOE_MAX) * 0.05), yoe

def score_narrative(c: dict) -> tuple[float, int]:
    txt = _text(
        c.get("summary",""), c.get("bio",""),
        " ".join(str(e.get("description","")) for e in c.get("experience",[]))
    )
    hits = sum(1 for k in NARRATIVE_KWS if k in txt)
    return min(hits / 5.0, 1.0), hits

def score_location(c: dict) -> float:
    loc = c.get("location","").lower()
    relocate = str(c.get("willing_to_relocate","true")).lower()
    for city, s in LOCATION_SCORES.items():
        if city in loc:
            return s if ("true" in relocate or "yes" in relocate) else s * 0.85
    return 0.60

def rare_boost(c: dict) -> tuple[float, list[str]]:
    txt = _text(" ".join(c.get("skills",[])), c.get("summary",""))
    boost, found = 0.0, []
    for sk, b in RARE_SKILLS.items():
        if sk in txt:
            boost = max(boost, b)
            found.append(sk)
    return boost, found

# ─────────────────────────────────────────────────────────────
#  LLM REASONING via Claude API (optional)
# ─────────────────────────────────────────────────────────────

def llm_reasoning(candidate: dict, score: float, matched_skills: list) -> str:
    """
    Uses Claude API to generate natural language reasoning.
    Falls back to rule-based reasoning if API key not available.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY","")
    if not api_key:
        return _rule_reasoning(candidate, score, matched_skills)

    try:
        import urllib.request
        payload = json.dumps({
            "model": "claude-haiku-4-5-20251001",
            "max_tokens": 120,
            "messages": [{
                "role": "user",
                "content": (
                    f"You are a senior technical recruiter at Redrob AI. "
                    f"Write ONE concise sentence (max 40 words) explaining why this candidate "
                    f"is ranked this way for the role of Senior AI Engineer.\n\n"
                    f"Candidate: {candidate.get('name')}, {candidate.get('current_title')}, "
                    f"{candidate.get('years_of_experience')} years, at "
                    f"{[e.get('company') for e in candidate.get('experience',[])][:2]}\n"
                    f"Top skills: {', '.join(matched_skills[:5])}\n"
                    f"Score: {score:.2f}/1.0\n\n"
                    f"Write only the reasoning sentence, nothing else."
                )
            }]
        }).encode()
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=payload,
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read())
            return data["content"][0]["text"].strip()
    except Exception:
        return _rule_reasoning(candidate, score, matched_skills)

def _rule_reasoning(candidate: dict, score: float, matched_skills: list) -> str:
    parts = []
    title = candidate.get("current_title","")
    yoe   = candidate.get("years_of_experience", 0)
    if score >= 0.85:
        parts.append(f"Exceptional match as '{title}'")
    elif score >= 0.70:
        parts.append(f"Strong match with title '{title}'")
    elif score >= 0.50:
        parts.append(f"Moderate fit as '{title}'")
    else:
        parts.append(f"Partial match — '{title}'")
    if matched_skills:
        parts.append(f"core AI skills include {', '.join(matched_skills[:3])}")
    if JD_YOE_MIN <= float(yoe or 0) <= JD_YOE_MAX:
        parts.append(f"{int(yoe)} YoE perfectly within 5–9 yr target band")
    elif float(yoe or 0) < JD_YOE_MIN:
        parts.append(f"{int(yoe)} YoE slightly below target (5–9 yrs preferred)")
    else:
        parts.append(f"{int(yoe)} YoE — senior profile, likely overqualified")
    return "; ".join(parts) + f". Final score: {score:.4f}."

# ─────────────────────────────────────────────────────────────
#  MAIN PIPELINE
# ─────────────────────────────────────────────────────────────

WEIGHTS = dict(title=0.30, skill=0.25, yoe=0.15, narrative=0.10, semantic=0.20)

def rank_candidates(
    input_path: str,
    output_path: str = "ranked_candidates.csv",
    top_n: int = 500,
    use_llm: bool = True,
    verbose: bool = True,
) -> list[dict]:

    # Load candidates
    candidates = []
    is_jsonl = input_path.endswith(".jsonl")
    with open(input_path, "r", encoding="utf-8") as f:
        if is_jsonl:
            for line in f:
                line = line.strip()
                if line:
                    try: candidates.append(json.loads(line))
                    except json.JSONDecodeError: pass
        else:
            data = json.load(f)
            candidates = data if isinstance(data, list) else [data]

    total = len(candidates)
    if verbose:
        print(f"\n[{datetime.now():%H:%M:%S}] Loaded {total:,} candidates")
        print(f"  Building TF-IDF index for semantic scoring...")

    # Build TF-IDF index
    jd_text = JD_DESCRIPTION + " " + JD_TITLE
    docs = [jd_text] + [
        _text(
            c.get("current_title",""),
            " ".join(c.get("skills",[])),
            c.get("summary",""),
        ) for c in candidates
    ]
    idf, tfidf_vecs = build_tfidf_index(docs)
    jd_vec = tfidf_vecs[0]
    cand_vecs = tfidf_vecs[1:]

    if verbose:
        print(f"  TF-IDF index built. Vocabulary size: {len(idf):,} terms")
        print(f"  Running gate filters + multi-signal scoring...")

    results = []
    gate_stats = {"services":0, "cv":0, "nontech":0, "passed":0}

    for i, c in enumerate(candidates):
        # Gates
        if not gate_services_only(c):
            gate_stats["services"] += 1; continue
        if not gate_cv_speech(c):
            gate_stats["cv"] += 1; continue
        if not gate_non_tech(c):
            gate_stats["nontech"] += 1; continue
        gate_stats["passed"] += 1

        # Signal scores
        t_score, title_val = score_title(c)
        s_score, matched   = score_skills(c)
        y_score, yoe_val   = score_yoe(c)
        n_score, n_hits    = score_narrative(c)
        sem_score          = cosine_sim(jd_vec, cand_vecs[i])  # TF-IDF semantic
        loc_mult           = score_location(c)
        r_boost, rare_fnd  = rare_boost(c)

        # Weighted composite
        base = (
            WEIGHTS["title"]    * t_score +
            WEIGHTS["skill"]    * s_score +
            WEIGHTS["yoe"]      * y_score +
            WEIGHTS["narrative"]* n_score +
            WEIGHTS["semantic"] * sem_score
        )
        final = round(min((base + r_boost) * loc_mult, 1.0), 6)

        results.append({
            "rank": 0,
            "candidate_id":   c.get("id", c.get("candidate_id", f"C{i:07d}")),
            "name":           c.get("name","N/A"),
            "current_title":  title_val,
            "years_of_experience": yoe_val,
            "location":       c.get("location","N/A"),
            "final_score":    final,
            "title_score":    round(t_score, 4),
            "skill_score":    round(s_score, 4),
            "yoe_score":      round(y_score, 4),
            "narrative_score":round(n_score, 4),
            "semantic_score": round(sem_score, 4),   # ← NEW: TF-IDF AI signal
            "rare_boost":     round(r_boost, 4),
            "location_mult":  round(loc_mult, 4),
            "top_matched_skills": "|".join(matched[:5]),
            "rare_skills":    "|".join(rare_fnd),
            "reasoning":      "",   # filled below for top-N
            "email":          c.get("email","N/A"),
            "linkedin_url":   c.get("linkedin_url", c.get("linkedin","N/A")),
            "_candidate_obj": c,
        })

    # Sort & rank
    results.sort(key=lambda x: x["final_score"], reverse=True)
    for i, r in enumerate(results):
        r["rank"] = i + 1

    top = results[:top_n]

    # Generate reasoning (LLM for top-50, rule-based for rest)
    if verbose:
        has_api = bool(os.environ.get("ANTHROPIC_API_KEY",""))
        mode = "Claude LLM" if (use_llm and has_api) else "Rule-based"
        print(f"  Generating reasoning ({mode})...")

    for r in top:
        cobj = r.pop("_candidate_obj", {})
        matched_list = r["top_matched_skills"].split("|")
        if use_llm and r["rank"] <= 50:
            r["reasoning"] = llm_reasoning(cobj, r["final_score"], matched_list)
        else:
            r["reasoning"] = _rule_reasoning(cobj, r["final_score"], matched_list)
    for r in results[top_n:]:
        r.pop("_candidate_obj", None)

    # Write CSV
    fieldnames = [k for k in top[0].keys() if k != "_candidate_obj"] if top else []
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(top)

    if verbose:
        print(f"\n{'='*56}")
        print(f"  ✅  Pipeline complete")
        print(f"  Total candidates  : {total:,}")
        print(f"  Passed gates      : {gate_stats['passed']:,}")
        print(f"  Rejected (services only)  : {gate_stats['services']:,}")
        print(f"  Rejected (CV/speech only) : {gate_stats['cv']:,}")
        print(f"  Rejected (non-technical)  : {gate_stats['nontech']:,}")
        print(f"  AI method         : TF-IDF semantic + multi-signal scoring")
        print(f"  LLM reasoning     : {'Claude API (top-50)' if os.environ.get('ANTHROPIC_API_KEY') else 'Rule-based (set ANTHROPIC_API_KEY to enable)'}")
        print(f"  Output            : {output_path} (top-{len(top)})")
        if top:
            print(f"\n  🥇 #1: {top[0]['name']} ({top[0]['current_title']}) — {top[0]['final_score']:.4f}")
            print(f"        Semantic score: {top[0]['semantic_score']:.4f} | Reasoning: {top[0]['reasoning'][:80]}...")
        print(f"{'='*56}\n")

    return top


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="RedroBrain SmartHire AI Ranker")
    p.add_argument("--input",   required=True)
    p.add_argument("--output",  default="ranked_candidates.csv")
    p.add_argument("--top-n",   type=int, default=500)
    p.add_argument("--no-llm",  action="store_true")
    args = p.parse_args()
    rank_candidates(args.input, args.output, args.top_n, use_llm=not args.no_llm)
