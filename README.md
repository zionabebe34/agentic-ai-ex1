# Personal Digital-Twin Chat with Actor–Critic Evaluation Loop

A Hebrew-language personal chat application representing a digital twin grounded strictly in personal and professional background documents (`data/linkedin.txt` and `data/summary.txt` — sample profile for Daniel Cohen).

For every user query, the system runs a runtime **Actor–Critic** quality-assurance loop (up to 3 attempts):
- **Actor (Response Generator):** Drafts a grounded, first-person response in Hebrew using the background sources and conversation history.
- **Critic (Response Evaluator):** Evaluates the draft against the source documents and four strict criteria (factual grounding, relevance, missing-information handling, and clarity), returning structured output validated via a **Pydantic** schema (`Evaluation`). If rejected, actionable feedback is fed back to the Actor for iterative refinement.

![Gradio Chat and Audit Log Interface](screenshots/screenshots-gradio.jpg)

---

## 1. Requirements & Prerequisites

- **Python:** `3.12+` (tested and verified on `Python 3.12.12`)
- **API Keys:**
  - `OPENAI_API_KEY` — used by the Actor model.
  - `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) — used by the Critic model.

---

## 2. Models & Configuration

All model settings and paths are centralized in `config.py` and `workflow.py`:

| Component | Provider | Model | Runtime Settings |
| :--- | :--- | :--- | :--- |
| **Actor (Generator)** | OpenAI | `gpt-4o-mini` | `temperature=0.2` |
| **Critic (Evaluator)** | Google Gemini (OpenAI-compatible endpoint) | `gemini-3.5-flash-lite` | `temperature=0.0`, `response_format=Evaluation` |
| **Refinement Loop** | Python (`workflow.py`) | — | `MAX_ATTEMPTS = 3` per user query |

---

## 3. Project Structure

```text
.
├── config.py                     # Model configuration, paths, env & source loading
├── actor.py                      # Actor: system prompt, history normalization, feedback-driven revision
├── critic.py                     # Critic: Pydantic Evaluation schema, evaluation prompt & error handling
├── workflow.py                   # Actor–Critic loop (up to 3 attempts) & JSON audit logging
├── app.py                        # Hebrew RTL Gradio UI (chat view + separate Audit Log panel)
├── run_experiments.py            # Automated runner for 5 evaluation scenarios
├── data/
│   ├── linkedin.txt              # Sample LinkedIn professional profile
│   └── summary.txt               # Sample personal background summary
├── results/
│   ├── llm_scenarios_log.json    # JSON log for live LLM scenarios (1–4)
│   ├── mock_control_flow_log.json# JSON log for control-flow test with mock evaluator (5)
│   └── scenarios_report.md       # Human-readable summary report of all 5 scenarios
├── screenshots/                  # UI and JSON audit log screenshots
├── requirements.txt              # Python package dependencies
├── .env.example                  # Environment variables template (no secrets)
└── REPORT.md                     # Technical report & system architecture diagram (Hebrew)
```

---

## 4. Setup & Installation

### Step 1: Configure Environment Variables (`.env`)

Copy `.env.example` to `.env` and populate your API keys:

```bash
cp .env.example .env
```

```env
OPENAI_API_KEY=your_actual_openai_key
GEMINI_API_KEY=your_actual_gemini_key
```

### Step 2: Install Dependencies

You can run the project with **`uv`** (recommended) or a standard Python virtual environment (`venv` + `pip`):

**Option 1 — Standard `venv` + `pip`:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Option 2 — Direct execution with `uv` (no manual venv needed):**
```bash
uv run --no-project --with-requirements requirements.txt python config.py
```

---

## 5. Usage

### Verify Configuration & API Keys
```bash
python config.py
# or with uv:
uv run --no-project --with-requirements requirements.txt python config.py
```

### Launch the Gradio Chat UI
```bash
python app.py
# or with uv:
uv run --no-project --with-requirements requirements.txt python app.py
```
The app opens locally at `http://127.0.0.1:7860`:
- **Right panel:** User-facing conversation (only approved final responses or safe fallback messages).
- **Left panel:** Separate **Audit Log** showing every candidate draft, Critic decision, and revision feedback (both formatted Markdown and raw JSON).

### Run the 5 Evaluation Scenarios
```bash
python run_experiments.py
# or with uv:
uv run --no-project --with-requirements requirements.txt python run_experiments.py
```
This executes all 5 scenarios (grounded Q&A, multi-turn follow-up, missing-information honesty, forced hallucination rejection & refinement, and max-attempts control-flow stop) and regenerates:
- `results/llm_scenarios_log.json`
- `results/mock_control_flow_log.json`
- `results/scenarios_report.md`
