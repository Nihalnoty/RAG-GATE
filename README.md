# RAG-Gate

![RAG-Gate Evaluation](https://github.com/Nihalnoty/RAG-GATE/actions/workflows/rag-gate.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![DeepEval](https://img.shields.io/badge/Eval-DeepEval-blueviolet)
![Groq](https://img.shields.io/badge/Judge-Groq%20%7C%20gpt--oss--20b-orange)

A standalone **LLM Evaluation & Regression CI/CD Pipeline** that blocks low-quality RAG changes before merge. Built around a fictional SaaS knowledge base (**CloudScale API**), a lightweight pure-Python TF-IDF RAG engine, a versioned 30-case golden dataset, and automated **DeepEval** scoring powered by a custom **Groq** LLM-as-a-Judge (`openai/gpt-oss-20b`).

---

## Architecture & CI/CD Gate

```mermaid
flowchart LR
    A["PR / Push to main"] --> B["GitHub Actions (ubuntu-latest)"]
    B --> C["RAG Engine + Knowledge Base"]
    C --> D["DeepEval + Groq Judge"]
    D --> E{"Score >= Threshold?"}
    E -- "Yes" --> F["Pass + Upload ci_gate.json"]
    E -- "No" --> G["Block Merge"]
```

---

## Evaluation Progression (`unanswerable` Gate, `EVAL_LIMIT=2`)

Tracked directly from saved JSON artifacts in [`evals/reports/`](evals/reports/):

| Run Artifact | Model | Pass Rate | Faithfulness | Answer Relevancy | Avg Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `baseline_unans_v1.json` | `openai/gpt-oss-20b` | **0%** (`0/2`) | `1.00` | `1.00` | `4286.51 ms` |
| `improved_v2.json` | `openai/gpt-oss-20b` | **50%** (`1/2`) | `1.00` | `0.8334` | `1005.68 ms` |
| `improved_v2_final.json` | `openai/gpt-oss-20b` | **100%** (`2/2`) | `1.00` | `1.00` | `838.02 ms` |

---

## Engineering Post-Mortem

- **Bug 1 (Eval-Harness Routing):** Running retrieval metrics (`ContextualRecall`, `ContextualPrecision`) on `unanswerable` test cases produced a **0% pass rate** (`0/2`) because no relevant ground-truth context exists in the corpus for questions the docs do not answer. **Fix:** Routed metrics by category in `evals/test_rag.py`—evaluating all 4 metrics for `standard` and `multi_hop`, and scoring `unanswerable` strictly on `Faithfulness` and `AnswerRelevancy`.
- **Bug 2 (LLM-Judge Sensitivity):** Polite apology filler (`"I'm sorry, but..."`) dropped the `unanswerable` pass rate to **50%** (`1/2`; `UNANS-02` `AnswerRelevancy` fell to `0.6667`, because the judge penalized the apology as off-topic filler). **Fix:** Tightened the system prompt in `app/rag_engine.py` to forbid opening apologies and enforce direct, concise refusals—bringing the gate to a **100% pass rate** (`2/2`).

---

## Metric Thresholds

| Metric | Threshold | Applied Categories |
| :--- | :---: | :--- |
| `ContextualRecallMetric` | `>= 0.80` | `standard`, `multi_hop` |
| `ContextualPrecisionMetric` | `>= 0.75` | `standard`, `multi_hop` |
| `FaithfulnessMetric` | `>= 0.85` | `standard`, `multi_hop`, `unanswerable` |
| `AnswerRelevancyMetric` | `>= 0.80` | `standard`, `multi_hop`, `unanswerable` |

---

## Project Structure

```text
.
├── .github/workflows/rag-gate.yml   # GitHub Actions CI gate (uploads ci_gate.json)
├── app/
│   ├── knowledge_base.md            # CloudScale API technical & policy docs
│   └── rag_engine.py                # TF-IDF retriever + Groq generation pipeline
├── evals/
│   ├── golden_dataset.json          # 30 versioned cases (15 standard, 10 multi_hop, 5 unanswerable)
│   ├── groq_judge.py                # Custom DeepEvalBaseLLM judge (timeout + capped retries)
│   ├── test_rag.py                  # pytest + DeepEval suite with category routing & reporting
│   └── reports/                     # Versioned JSON evaluation artifacts
└── requirements.txt                 # Minimal Linux-compatible CI dependencies
```

---

## Quickstart

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment**
   ```bash
   export GROQ_API_KEY="your_groq_api_key"
   ```

3. **Run the CI gate locally**
   ```bash
   EVAL_CATEGORIES="unanswerable" EVAL_LIMIT="2" REPORT_NAME="ci_gate.json" \
     deepeval test run evals/test_rag.py -s
   ```

4. **Run the full 30-case regression suite**
   ```bash
   pytest evals/test_rag.py -v
   ```

### Supported Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | *(required)* | API key for both the RAG generator and Groq judge |
| `EVAL_CATEGORIES` | *(all)* | Comma-separated filter, e.g. `multi_hop,unanswerable` |
| `EVAL_LIMIT` | *(all 30)* | Maximum number of cases to run after category filtering |
| `REPORT_NAME` | `latest_run.json` | Output filename written under `evals/reports/` |
