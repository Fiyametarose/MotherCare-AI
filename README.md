# MotherCare AI

[![Tests](https://github.com/Fiyametarose/MotherCare-AI/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Fiyametarose/MotherCare-AI/actions/workflows/tests.yml)

MotherCare AI is an **academic research prototype** for experimenting with
synthetic maternal-vitals data, a small classification model, and retrieval
from an operator-supplied document.

> **Not a clinical triage tool. Do not use it to assess, diagnose, monitor, or
> make care decisions for anyone. Use synthetic data only; do not enter real
> patient details or health records.** The model labels and scores are
> illustrative, unvalidated, and not clinical performance estimates. The
> application has no authentication and is intended for local development
> only, not public or clinical deployment.

The repository does not include a clinical protocol PDF, a trained model, a
database, or patient records. The MIT license and its original copyright
notice are retained in [LICENSE](LICENSE).

## What is included

- FastAPI backend and a dependency-light browser interface.
- Synthetic data generator. Features are generated independently before
  illustrative target tiers are assigned; those tiers do not represent
  clinical labels.
- Explicit model training and a held-out evaluation split. Reported metrics
  describe only the generated synthetic examples and should not be generalized.
- Optional local PDF retrieval. Operators must supply a document they are
  authorized to process. PDF extraction, chunking, and retrieval can be
  incomplete or wrong; check passages against the original source.
- Optional Groq-based answer generation. When enabled, the chat question and
  retrieved excerpts are sent to Groq. Do not include personal or health
  information. Without a configured provider, the app returns retrieved
  excerpts only.
- Optional email notifications. They are off by default and require explicit
  configuration. Email logs retain status and message type, not recipient
  addresses or message bodies.

## Architecture

```mermaid
flowchart LR
    Browser[Local browser UI] --> API[FastAPI application]
    API --> Model[Explicitly loaded classifier]
    Train[Explicit training command] --> Generator[Synthetic data generator]
    Generator --> Split[Seeded train and held-out test split]
    Split --> Model
    API --> Retrieval[Local PDF ingestion and ChromaDB]
    PDF[Operator-supplied authorized PDF] --> Retrieval
    API -. optional prompt and excerpts .-> Groq[External Groq service]
    API -. opt-in email only .-> SMTP[Configured SMTP server]
```

## My contribution

I made training explicit and synthetic-only, added held-out evaluation and
tests, removed clinical-threshold overrides and automatic risk-driven
follow-up, and made email notifications opt-in with minimized logs. The
classifier uses XGBoost when available and falls back to Random Forest; SHAP
explanations fall back to feature-importance estimates. Scores are based only
on generated synthetic data and are not clinical evidence.

## Genuine UI screenshot

This screenshot was captured from the running local prototype with its
synthetic-only warning and placeholder form values. It contains no patient
record.

![MotherCare AI local prototype showing the synthetic example form](docs/screenshots/synthetic-example-form.png)

## Requirements

- Python 3.11
- A local environment with dependencies from `requirements.txt`

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-dev.txt
Copy-Item .env.example .env
```

No PDF or model artifact is bundled. Start the server on loopback:

```powershell
python app.py
```

Open <http://127.0.0.1:8000>. The API schema is available at
<http://127.0.0.1:8000/docs>. The API is unauthenticated; keep it bound to
loopback and do not expose it to a network.

## Train the prototype model

Training is explicit; starting the application does not silently train or
download model artifacts. Use the Settings page or run:

```powershell
python model.py
```

This writes `model.pkl` and `label_encoder.pkl` locally. They are ignored by
Git. The printed report comes from a seeded 80/20 split of generated data and
is not evidence of clinical safety or real-world performance.

## Reproducible synthetic evaluation

Run the evaluation script to regenerate a JSON report and an accessible
per-class precision/recall/F1 chart without saving model artifacts:

```powershell
python evaluate_synthetic.py --samples 1500 --seed 42
```

In the recorded run, XGBoost was evaluated on 300 held-out synthetic records
from a stratified 80/20 split. Accuracy was **93.67%** and macro-F1 was
**0.9055**. Per-class F1 was 0.8056 for high risk (41 examples), 0.9804 for
low risk (128), and 0.9304 for mid risk (131). The JSON report and chart are
[`docs/synthetic_evaluation.json`](docs/synthetic_evaluation.json) and
[`docs/synthetic_evaluation.svg`](docs/synthetic_evaluation.svg).

![Per-class held-out metrics on synthetic, rule-derived tiers; not clinical evidence](docs/synthetic_evaluation.svg)

The generator assigns illustrative target tiers using generated input
features, and train/test rows come from the same generator. These metrics
measure recovery of those synthetic rules only; they are not clinical
outcomes, clinical validation, or evidence of real-world performance.

## Optional document retrieval

1. Obtain permission to process a PDF and place it in this directory as
   `protocol_source.pdf`.
2. Review the document and its extracted text; scanned or complex PDFs may
   extract incorrectly.
3. Build the local ChromaDB index:

   ```powershell
   python ingest.py --inspect
   python ingest.py
   ```

The PDF and vector store are ignored by Git. Chunking tries to keep recognized
dosage expressions intact but is not a safety guarantee. Confirm any excerpt
against the original document. The application does not verify a document's
publisher, currency, authority, or clinical validity.

To enable answer generation, set `GROQ_API_KEY` in `.env`. Questions and
retrieved passages will then leave the local machine and be sent to the
configured provider. This behavior is optional; do not send personal or
health information.

## Optional email

Email is disabled by default. To enable it, set
`ENABLE_EMAIL_NOTIFICATIONS=true` and provide working SMTP settings in `.env`.
The app sends only the configured example appointment notices; it does not
send a risk result. Test with non-personal, synthetic addresses only.

## Tests

```powershell
pytest -q
```

Tests use temporary databases and model paths. They do not use bundled records
or send email.

## Development provenance

This repository was initialized from the reviewed source at original commit `a0d4ba3d1da343bfdb5a0f0e2b6f1e5ec621ea5f`. The original history records GitHub Copilot assistance. Dataset attribution, licensing, and evaluation limitations are preserved.
