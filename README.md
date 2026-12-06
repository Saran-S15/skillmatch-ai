# 🎯 SkillMatch AI

**Resume-to-Internship Matcher with Skill Gap Detection and Learning Roadmap**

SkillMatch AI is an end-to-end NLP and career-readiness web application built with **Python**, **Streamlit** (Apple-inspired frosted-glass Bento UI), **Sentence-Transformers (`all-MiniLM-L6-v2`)**, **scikit-learn**, **pdfplumber**, **NetworkX**, **Plotly**, and **SQLite**. It helps students evaluate how well their resume fits 12 popular tech internship roles in India, distinguishes whether skills are genuinely proven in projects or merely claimed in a skills list, simulates "What-If" learning gains, and generates a prerequisite-ordered study roadmap with an estimated internship-ready date.

---

## ⚙️ How It Works

1. **Resume Ingestion & Section Parsing (`utils/resume_parser.py`)**
   - Extracts raw text from uploaded `.pdf` resumes using `pdfplumber` (or `.txt` files directly).
   - Splits lines and classifies standard resume sections (`Summary`, `Skills`, `Projects`, `Experience`, `Education`, `Certifications`) while extracting bullet points for quality auditing.

2. **Hybrid Skill Extraction (`models/matcher.py`)**
   - **Dictionary & Alias Matching:** Matches 51 canonical skills and their aliases from `data/skills.csv` using boundary-safe regex.
   - **Semantic Embedding Matching:** Encodes resume lines and skill descriptions using `sentence-transformers` (`all-MiniLM-L6-v2`) and matches related phrasing (e.g., `"built REST APIs"` or `"RESTful web endpoints"`) via cosine similarity.

3. **Dual-Method Role Scoring & Credibility Analysis (`models/matcher.py`)**
   - Evaluates fit across **12 Indian internship roles** (`data/roles.csv`) with weighted skills (`1–5`).
   - Computes **Weighted Skill Match (0–100)**, **TF-IDF + Cosine Similarity (0–100)**, and **`all-MiniLM-L6-v2` + Cosine Similarity (0–100)** side-by-side.
   - Computes a **Resume Credibility Score (0–100)** by distinguishing **Proven** skills (used in `Projects`/`Experience` or GitHub-verified) from **Weak** skills (only listed in `Skills`/`Education`/`Certifications`).

4. **Prerequisite-Aware Roadmap & Readiness Prediction (`utils/roadmap.py`)**
   - Models skill dependencies as a Directed Acyclic Graph (DAG) in `NetworkX` (`data/skill_graph.csv`).
   - Uses `nx.topological_sort` so foundational prerequisites (e.g., `Python -> Pandas -> Scikit-learn -> Model Deployment`) always appear before advanced topics, paired with curated resources (`data/learning_resources.csv`) and estimated study hours (`data/skill_hours.csv`).

5. **Progress Persistence & External Verification (`db/database.py`, `utils/github_verifier.py`)**
   - Logs timestamped analyses into SQLite (`db/skillmatch.db`) to visualize score improvements as you update your resume.
   - Optionally queries the public GitHub REST API (no API key needed) to mark skills found in public repository languages and topics as **GitHub-verified**.

---

## ✨ Features List

### Core Features
- **PDF & TXT Resume Upload:** Extract and inspect structured text with `pdfplumber`.
- **12 Popular Indian Internship Roles:** `ML Intern`, `Data Analyst Intern`, `Python Developer Intern`, `Web Development Intern`, `Data Science Intern`, `AI Research Intern`, `Cloud/DevOps Intern`, `Business Analyst Intern`, `Cybersecurity Intern`, `App Development Intern`, `UI/UX Intern`, `QA/Testing Intern`.
- **Role Match Comparison:** Interactive Plotly bar chart highlighting the best-fit role.
- **Evidence Highlighting:** Displays exact resume lines for every matched skill with highlighted phrases.
- **Skill Priority Ranking:** Classifies missing skills as `Critical`, `Important`, or `Nice-to-have` using role weight and cross-role demand.
- **Beginner Mini-Project Suggestions:** Maps every missing skill to a practical portfolio project (`data/projects.csv`).
- **SQLite Progress Tracker:** Tracks historical match and credibility scores across resume revisions (`Progress` tab).

### Peak Novelty Features
- **What-If Skill Simulator:** Multi-select missing skills to preview `Score Before -> After` and view every missing skill ranked by individual score gain (`What-If` tab).
- **Claimed vs. Proven Skill Score:** Computes a `Resume Credibility Score (0–100)` separating hands-on project skills from claimed-only list items.
- **Prerequisite-Aware Knowledge Graph & Roadmap:** Interactive Plotly DAG + topological week-by-week learning plan (`Roadmap` tab).
- **Semantic Embeddings vs. TF-IDF Comparison:** Side-by-side comparison of `all-MiniLM-L6-v2` vs. TF-IDF cosine scores with a per-resume accuracy note.
- **Readiness Date Predictor:** Estimates your internship-ready date from daily study hours and warns if your target date is unrealistic, suggesting low-priority skills to drop.

### Stretch Features
- **Mock Interview Questions:** Generates 3 interview questions with difficulty and key talking points per matched or missing skill (`Interview Prep` tab).
- **GitHub Skill Verification:** Scans a public GitHub profile via the free GitHub REST API to mark skills as `GitHub-verified`.
- **Resume Bullet Improver:** Flags missing metrics, weak verbs, or overly long bullets and suggests stronger rewrite patterns.

---

## 📁 Project Structure

```text
skillmatch-ai/
├── app.py                     # Main Streamlit UI (5 tabs)
├── requirements.txt           # Pinned Python dependencies
├── README.md                  # Documentation
├── data/
│   ├── skills.csv             # 51 canonical skills, aliases & semantic descriptions
│   ├── roles.csv              # 12 Indian internship roles with skill weights (1-5)
│   ├── skill_graph.csv        # Prerequisite DAG edges
│   ├── skill_hours.csv        # Estimated study hours per skill
│   ├── learning_resources.csv # Curated courses/docs per skill
│   ├── projects.csv           # Beginner mini-project ideas per skill
│   └── questions.csv          # 153 mock interview questions (3 per skill)
├── models/
│   └── matcher.py             # Skill extraction, TF-IDF, all-MiniLM-L6-v2, What-If & credibility
├── utils/
│   ├── data_loader.py         # CSV loaders
│   ├── resume_parser.py       # pdfplumber PDF/TXT extraction & section detection
│   ├── roadmap.py             # NetworkX topological roadmap & readiness date predictor
│   ├── charts.py              # Plotly visualizations
│   ├── github_verifier.py     # Public GitHub API verifier
│   └── bullet_improver.py     # Rule-based resume bullet audit & rewrite suggestions
├── db/
│   └── database.py            # SQLite progress history helper
└── sample_resumes/
    ├── aarav_sharma_ml_intern.pdf
    └── priya_nair_analyst_web.txt
```

---

## 🚀 Setup & Run Locally

```bash
# 1. Create and activate virtual environment
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS/Linux:
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Streamlit
streamlit run app.py
```

---

## 📸 Screenshots

> Run the app locally (`streamlit run app.py`) and capture screenshots into `docs/screenshots/` if showcasing in a portfolio or GitHub repo:
> - **Analyze Tab:** Role match KPIs, Resume Credibility Score, Plotly Role Comparison & TF-IDF vs. `all-MiniLM-L6-v2` chart, Evidence Highlighting, and Bullet Improver.
> - **What-If Tab:** Multi-select simulator (`Before -> After`) and single-skill impact bar chart.
> - **Roadmap Tab:** Topological week-by-week plan, Readiness Date Predictor, and interactive NetworkX/Plotly skill DAG.
> - **Progress Tab:** SQLite historical match score progression chart.
> - **Interview Prep Tab:** Role-specific mock questions grouped by matched/missing skills.
