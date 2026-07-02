# 🧠 RedroBrain SmartHire AI
### India Runs Hackathon 2026 · Redrob AI × Hack2Skill

> **Rank 100,000 candidates in 4.3 seconds · TF-IDF Semantic AI · Explainable Reasoning · Zero mandatory dependencies**

---

## 🏆 Tracks Submitted

| Track | Submission | Prize |
|---|---|---|
| **Track 1 — Data & AI Challenge** | AI candidate ranking pipeline + Streamlit app | ₹10L |
| **Track 2 — Ideathon** | RedroBrain pitch deck (12 slides) | ₹30L |
| **Track 3 — Social Media** | LinkedIn + Twitter + Instagram content | ₹10L |

---

## 🚀 Live Demo

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://the-data-ai-challenge.streamlit.app)

> Deploy yourself in 2 minutes — see instructions below

---

## 🤖 AI Methods Used (Track 1)

| Method | Description |
|---|---|
| **TF-IDF Semantic Similarity** | Cosine similarity between JD vector and candidate profile vectors |
| **Multi-signal Weighted Scoring** | Title (30%) + Skills (25%) + YoE (15%) + Narrative (10%) + Semantic (20%) |
| **Intelligent Gate Filters** | Eliminates ~67% unqualified candidates (services-only, CV-only, non-tech) |
| **Rare Skill Detection** | Detects ColBERT, bi-encoder, hybrid retrieval — signals top 1% practitioners |
| **Claude LLM Reasoning** | Per-candidate natural language explanation via Anthropic API (top-50) |
| **Location-aware Scoring** | Noida/Pune preferred; Bangalore/Hyderabad/Delhi weighted |

---

## ⚡ Performance

| Metric | Value |
|---|---|
| Candidates processed | 100,000 |
| Processing time | **4.3 seconds** |
| Peak RAM | < 300 MB |
| Mandatory external deps | **Zero** |
| Python version | 3.8+ |

---

## 📁 Repository Structure

```
├── app.py                     # Streamlit UI — 3 tabs: Upload & Rank, Demo, Architecture
├── ranker_ai.py               # AI pipeline — TF-IDF + multi-signal + LLM reasoning
├── generate_dataset.py        # 100K candidate dataset generator for testing
├── ranked_candidates.csv      # Sample output — top 500 ranked candidates with reasoning
├── requirements.txt           # streamlit + anthropic only
├── submission_metadata.yaml   # Hackathon submission metadata
├── RedroBrain_Pitch_Deck.pptx # Track 2 — 12-slide pitch deck
├── social_media_post.txt      # Track 3 — LinkedIn/Twitter/Instagram content
└── .streamlit/
    └── config.toml            # Theme: saffron + navy (India flag colors)
```

---

## 🛠️ Run Locally

```bash
# Clone
git clone https://github.com/richasinha12/The-Data-AI-Challenge.git
cd The-Data-AI-Challenge

# Install
pip install -r requirements.txt

# Run Streamlit app
streamlit run app.py

# Or run pipeline directly on your data
python ranker_ai.py --input your_candidates.jsonl --output ranked_candidates.csv --top-n 500

# Generate test dataset (100K candidates)
python generate_dataset.py --output candidates_100k.jsonl --n 100000
```

---

## ☁️ Deploy on Streamlit Cloud (Get Live URL in 2 min)

1. Fork this repo
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect GitHub → select this repo → select `app.py`
4. Click **Deploy**
5. *(Optional)* Add `ANTHROPIC_API_KEY` in **Settings → Secrets** to enable Claude LLM reasoning

---

## 🏗️ Pipeline Architecture

```
100,000 candidate profiles (JSON / JSONL)
              │
              ▼
┌─────────────────────────────────────────┐
│         GATE LAYER (~67% filtered)      │
│  ❌ Services-only companies (TCS etc.)  │
│  ❌ CV/Speech — zero NLP/IR expertise   │
│  ❌ Non-technical titles (HR/Finance)   │
└─────────────────────────────────────────┘
              │ ~33% pass
              ▼
┌─────────────────────────────────────────┐
│       AI SCORING ENGINE                 │
│  30% — Title Alignment (tiered match)   │
│  25% — Skill Quality (50+ weighted kw)  │
│  15% — YoE Band Match (5–9 yr target)   │
│  10% — Career Narrative (IR keywords)   │
│  20% — TF-IDF Semantic Similarity  ← AI │
│   +    Rare Skill Boost (ColBERT etc.)  │
│   ×    Location Multiplier              │
└─────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────┐
│   EXPLAINABLE AI REASONING              │
│  Claude LLM (top-50, if API key set)    │
│  Rule-based reasoning (remaining)       │
└─────────────────────────────────────────┘
              │
              ▼
     ranked_candidates.csv (Top-N)
```

---

## 🇮🇳 India-Specific Differentiators

- 🌐 **22 Languages Ready** — IndicBERT-aware scoring, Hinglish profile support
- 📶 **2G Ready** — Zero mandatory cloud calls, runs fully offline
- 🏙️ **Tier 2/3 Cities** — Location-aware scoring with relocation weighting
- 🛡️ **DPDP Compliant** — No external API calls (unless Claude key provided)
- 💡 **Explainable** — Every rank has a human-readable reasoning sentence

---

## 📊 Output Format (ranked_candidates.csv)

| Column | Description |
|---|---|
| `rank` | Final rank (1 = best match) |
| `name` | Candidate name |
| `current_title` | Job title |
| `final_score` | Composite AI score (0.0–1.0) |
| `semantic_score` | TF-IDF cosine similarity score |
| `title_score` | Title alignment sub-score |
| `skill_score` | Skill quality sub-score |
| `yoe_score` | Experience fit sub-score |
| `rare_boost` | Rare skill bonus applied |
| `top_matched_skills` | Top matched skills (pipe-separated) |
| `rare_skills` | Rare skills detected |
| `reasoning` | **AI-generated explanation per candidate** |

---

*Built in India. Built for India. #IndiaRuns #RedrobAI 🇮🇳*
