# InboxSignal: Project Plan (v3)

An automatic application tracker: it reads a recruiting email, works out what happened, finds the right row in my tracker, and proposes the update for me to approve.

Owner: Aniso Kilas. Built with Claude Code. Build window: 14 days, 7 to 20 December 2026.

**How the plan changed (6 Dec):**
- **v1 → v2:** a classifier alone was too thin (TF-IDF already scores macro F1 1.0 on synthetic emails, and there are only 19 real emails, nearly all rejections). Extraction and tracker matching became the core.
- **v2 → v3:** no paid services. Every model runs locally and for free (Hugging Face models on my laptop or Colab). The Claude API steps were replaced, and the Microsoft Graph inbox loader was removed because Queen's blocks app registration.

**Status (8 Dec): build finished, ahead of the 20 Dec window.** Every phase below is done and the results are in [README.md](README.md). Against the success criteria in section 1:
- Classifier: all 19 real test emails right (TF-IDF got 18). It ties TF-IDF at val macro F1 1.000, because the synthetic templates are too easy. Recall on Rejected and Interview is 1.0. The real test set is scored and locked.
- Extractor: reported on real emails. The role is found in only 25% of them with rules (the weakest step).
- Speed: int8 ONNX, p95 62 ms on 1 CPU thread (target under 100 ms).
- Matcher on real emails: **not measured yet**, because it needs my tracker-row review (`inboxsignal-label review`).
- Not done from this plan: the back-translation rewording run (code built; moved to [IDEAS.md](IDEAS.md)). A local Docker run was not done because Docker is not installed on the laptop; CI builds and starts the image.

What is left (all mine) is in [NEXT_STEPS.md](NEXT_STEPS.md).

---

## 1. Goal

The pipeline has four steps:

1. **Classify:** a small DistilBERT model, fine-tuned in PyTorch, labels the email.
2. **Extract:** pull out company, role, requisition ID, and any deadline or interview time, using rules plus a free extractive question-answering model.
3. **Match:** requisition IDs first, then fuzzy matching on company and role, find the tracker row ("TD" vs "TD Bank"), or say "no confident match".
4. **Update:** propose the Status change in Google Sheets; I approve before anything is written.

Labels:

| Label | Meaning | Example phrase |
|---|---|---|
| `REJECTED` (Rejected) | Not moving forward | "we have decided to pursue other candidates" |
| `INTERVIEW` (Interview) | Any interview or recruiter call request | "we would like to schedule a call" |
| `ASSESSMENT` (Online Assessment) | Online assessment or coding challenge | "please complete the following assessment" |
| `RECEIVED` (Application Received) | Application confirmation, no decision yet | "thank you for applying" |
| `OTHER` (Other) | Newsletters, surveys, talent community, anything else | "update your candidate profile" |

**Success means:**
1. **Classifier:** beats every baseline on macro F1 on the validation set (synthetic, held-out companies). Recall on `REJECTED` and `INTERVIEW` at least 0.90. On real emails, per-label scores are reported only for labels with at least 5 real examples.
2. **Extractor:** field-by-field accuracy reported on the real emails (company, role, requisition) and on synthetic validation. I set the targets after the first validation run.
3. **Matcher:** on real emails, it never picks a wrong row at the chosen threshold. "No confident match" is fine; a wrong row is not.
4. **Speed:** the classifier answers in under 100 ms (p95) on CPU.
5. **Honest numbers:** every number in the README comes from a script in the repo and says whether it is from real or synthetic emails. Headline numbers are from real emails.

---

## 2. Rules for Claude Code (strict)

1. **Free only.** No paid APIs or services. Models are open and run locally or on free Colab.
2. **Privacy first.** Real emails and tracker data never get committed: `data/` is gitignored, only synthetic samples go in the repo. Names, email addresses and phone numbers are removed before an email is used. Original screenshots are never committed. Real emails never leave this machine (not even to Google Drive or Colab).
3. **Real emails are test only.** Never used for training, tuning, rules, prompts or model selection. The rewording step only sees synthetic emails.
4. **No company leakage.** Splits are grouped by company (names that share an alias, like `Alexion (AstraZeneca)` and `AstraZeneca (Alexion)`, are one company). Every company in the real test set is removed from synthetic train and validation. A test enforces this.
5. **Frozen test set.** The real test set is hashed into `reports/test_set_hash.txt`. Each model is scored on it once, after it is chosen on validation.
6. **Sheet writes need my approval.** The updater shows the proposed change and writes only after I approve it. It never downgrades a status and never touches rows with status `Offer`.
7. **No scope creep, nothing unused.** Only what is in this plan gets built until Day 14; new ideas go in `IDEAS.md`. Code for dropped plans is deleted, not left in the repo.
8. **Every change** ends with tests passing, a commit and a push.
9. **Numbers come from code.** Metrics, latency and model size are generated by scripts into `reports/`.
10. **I make the product decisions** (labels, thresholds, what writes to the Sheet). Claude Code proposes.

---

## 3. Tech stack (all free)

| Area | Tool | Job in this project |
|---|---|---|
| Language | Python 3.14 managed with uv, compatible with 3.12+ (Colab) | Whole pipeline |
| Data | scikit-learn (`StratifiedGroupKFold`), regex | Load, redact, company-grouped split |
| Synthetic data | Template generator, then back-translation (Helsinki-NLP MarianMT, English → French → English) | Labeled emails tied to real tracker rows, reworded for variety |
| Labeling help | Our own classifier plus tracker lookup | Suggest labels and fields for new real emails; I check by hand |
| Baselines | Majority class, keyword rules, TF-IDF plus logistic regression, zero-shot NLI (DeBERTa-v3) | Something to beat |
| Classifier | PyTorch (plain training loop), Hugging Face Transformers, DistilBERT | Fine-tuned 5-way classifier |
| Training compute | Laptop CPU, or Google Colab (free GPU) | Notebook imports code from the repo |
| Extraction | Regex rules plus an extractive QA model (e.g. RoBERTa fine-tuned on SQuAD 2.0) | Company, role, requisition, deadline, interview time |
| Matching | RapidFuzz | Email to tracker row |
| Tracker | Google Sheets API (free) | Approve-before-write Status update |
| Experiment tracking | MLflow (local) | Every run: settings, metrics, files |
| Evaluation | scikit-learn metrics, Matplotlib, Seaborn | Macro F1, per-class precision/recall, confusion matrix, per-field accuracy |
| Inference | ONNX, ONNX Runtime, dynamic int8 quantization | Smaller, faster classifier |
| API | FastAPI, Pydantic | `/classify`, `/extract`, `/process`, `/health`, `/version` |
| Testing and CI | Pytest, Ruff, GitHub Actions (free for public repos) | Tests on every push, Python 3.12 and 3.14 |
| Packaging | Docker (multi-stage) | ONNX Runtime image, no PyTorch |

---

## 4. Phases and daily schedule

A day is not finished until its **Done when** check passes.

### Phase 1: Data (Days 1 to 3)

**Day 1: Load and split the v0 dataset**
- Load `InboxSignal_dataset_v0` (600 synthetic emails, 19 real emails, 201 tracker rows) into one record shape.
- Company-name normalizer with aliases, company-grouped split, real emails in test only.
- `reports/dataset.md` and `reports/test_set_hash.txt`.
- **Done when:** the split files exist, a test proves no company is in two splits, and the reports are committed.

**Day 2: Redaction and more variety**
- `redact.py`: names, email addresses, phone numbers, candidate IDs and links become placeholders. Company names and requisition IDs stay.
- `data/backtranslate.py`: reword synthetic emails by round-trip translation. Facts are swapped for stand-in tokens during translation so they cannot be garbled; a rewrite that loses a fact is dropped.
- Re-run the split with the reworded emails.
- **Done when:** redaction tests pass, the reworded set is built, and TF-IDF on it is measured.

**Day 3: More real emails and the labeling guide**
- `LABELING_GUIDE.md`: the 5 labels, hard cases, made-up examples.
- I export more real emails as `.eml` (priority: interview, assessment, received). `inboxsignal-label prelabel` suggests labels (our classifier) and fields (tracker lookup); `review` lets me accept or fix each one and record the tracker row. The change rate goes in the README.
- **Done when:** every real email has a checked label, gold fields and tracker row, and the test hash is updated.

### Phase 2: Classifier (Days 4 to 6)

**Day 4: Metrics and baselines**
- `eval/metrics.py`: one function for every classifier.
- Baselines: majority class, keyword rules, TF-IDF plus logistic regression, zero-shot NLI. All logged to MLflow.
- **Done when:** `reports/baselines.md` has validation results for all of them.

**Day 5: Fine-tune DistilBERT**
- `train/finetune.py`: plain PyTorch loop, weighted cross-entropy, early stopping on validation macro F1, fixed seeds, checkpoint every epoch.
- `notebooks/colab_train.ipynb` for a free GPU (synthetic train/val files only).
- **Done when:** one full run is logged with validation metrics.

**Day 6: Tune, choose, test once**
- Small grid (learning rate 2e-5, 3e-5, 5e-5; 3 to 6 epochs; with and without class weights), max 8 runs (`inboxsignal-grid`). Rewording is paused, so for now the grid runs on the template data.
- Error analysis in `reports/error_analysis.md`.
- Pick the best run on validation, then score it and the baselines once on the real test set (`inboxsignal-evaluate --final-test`; it checks the test hash and refuses a second run).
- **Done when:** `reports/classifier_results.md` has the validation and real-test tables.

### Phase 3: Extractor (Days 7 to 8)

**Day 7: Rules and QA model**
- `extract/schema.py`: `company, role, requisition, deadline, interview_time` (each optional).
- `extract/rules.py`: regex for requisition IDs and dates, tracker lookup for companies.
- `extract/qa.py`: a free extractive QA model answers one question per field ("Which company sent this email?").
- **Done when:** both extractors run on synthetic validation and return schema objects.

**Day 8: Score extraction**
- `eval/extraction.py`: requisition exact match; company by normalized key; role by fuzzy score with a fixed cutoff; dates exact.
- Score on synthetic validation (all fields) and once on real test (company, role, requisition).
- **Done when:** `reports/extraction_results.md` has both tables.

### Phase 4: Matcher and updater (Days 9 to 10)

**Day 9: Matcher**
- `sync/matcher.py`: requisition ID first; otherwise RapidFuzz on company key, then role. Returns the row, a score, or "no confident match".
- Threshold picked on synthetic validation so wrong matches are 0, then checked on real emails (gold rows recorded on Day 3).
- **Done when:** `reports/matching_results.md` shows top-1 accuracy, wrong-row count and no-match count on real emails.

**Day 10: Approve-before-write updater**
- `sync/sheets.py`: read the tracker; write Status plus a dated note (Google Sheets API, free).
- `sync/pipeline.py` + `inboxsignal-sync` (`sync/cli.py`): email in, classify, extract, match, print the proposed change; with `--apply` it asks me to confirm each row. Follows rule 6.
- **Done when:** a dry run on the real emails matches what I would do by hand, then one approved write succeeds.

### Phase 5: Inference, API and CI (Days 11 to 12)

**Day 11: ONNX**
- Export the classifier to ONNX, dynamic int8 quantization, benchmark size and p50/p95 CPU latency plus macro F1. Serve quantized only if F1 drops by 1 point or less.
- **Done when:** `reports/inference.md` has the table.

**Day 12: API, Docker, CI**
- `serve/app.py`: `POST /classify`, `POST /extract`, `POST /process` (never writes), `GET /health`, `GET /version`. Redacts input, does not log email text, size limit.
- Multi-stage Dockerfile, ONNX Runtime only, under 500 MB.
- `.github/workflows/ci.yml`: Ruff and Pytest on Python 3.12 and 3.14, plus a Docker build.
- **Done when:** `docker run` serves the API locally and CI is green.

### Phase 6: Write up (Days 13 to 14)

**Day 13:** buffer for any **Done when** check that has not passed.

**Day 14**
- `README.md`: the problem, architecture diagram, results (real vs synthetic clearly marked), latency, how to run, how I used Claude Code.
- `MODEL_CARD.md`: data, intended use, limits (small real set, Canadian tech recruiting, English and some French), privacy steps.
- `samples/`: 20 synthetic emails.
- **Done when:** a stranger can clone the repo, run the tests and run the API in Docker on the samples.

### Later (after Day 14)
- Demo page (Next.js, TypeScript, Tailwind) on a free host.
- Live inbox connection (needs Queen's IT approval or another free route).

---

## 5. Repo structure

```
inboxsignal/
  PLAN.md  README.md  LABELING_GUIDE.md  IDEAS.md
  pyproject.toml  .python-version  .env.example  .gitignore
  src/inboxsignal/
    labels.py  redact.py
    ingest/    schema.py  eml_loader.py  cli.py
    data/      companies.py  dataset.py  split.py  tracker.py  backtranslate.py  cli.py
    label/     prelabel.py  review.py  cli.py
    baselines/ base.py  majority.py  keywords.py  tfidf.py  zero_shot.py  run.py
    train/     finetune.py  grid.py
    eval/      metrics.py  extraction.py  final.py
    extract/   schema.py  rules.py  qa.py  run.py
    sync/      matcher.py  match_eval.py  status.py  sheets.py  pipeline.py  cli.py
    export/    onnx_export.py
    serve/     onnx_model.py  app.py
  notebooks/  colab_train.ipynb
  samples/    20 made-up .eml emails, labels.csv, tracker.csv
  Dockerfile  .github/workflows/ci.yml
  tests/
  reports/    (generated)
  data/       (gitignored: incoming, raw, labeling, labeled, paraphrased, splits)
  models/     (gitignored)
```

---

## 6. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Synthetic emails stay too easy | Back-translation now, a second pivot language (German) if needed; synthetic scores are development numbers only |
| Back-translation garbles facts | Facts masked during translation; a rewrite that loses one is dropped |
| Few real interview, assessment and received emails | Export more (Day 3); real per-label scores only where there are 5 or more |
| Fine-tuned model does not beat TF-IDF | Report it honestly; the classifier is still the fast first step |
| Free QA model is weak at extraction | Rules first, QA only fills gaps; report both |
| Wrong row updated in tracker | Threshold chosen for zero wrong matches, approve-before-write, never downgrade |
| Slow on CPU | Colab free GPU for training; ONNX int8 for serving |

---

## 7. CV mapping

| Skill | Where it shows up |
|---|---|
| PyTorch, Hugging Face, fine-tuning | Phase 2 (plain PyTorch loop) |
| NLP beyond classification | Back-translation augmentation, zero-shot NLI, extractive QA |
| Evaluation | Company-grouped splits, frozen real test set, per-field scoring, error analysis |
| MLOps | MLflow, CI, model versioning in the API |
| Inference optimization | Phase 5 ONNX and quantization |
| REST APIs | FastAPI, Google Sheets API |
| Testing | Pytest throughout, leakage tests, API tests |
| Data privacy | Redaction, real data never committed, trained on or uploaded |
