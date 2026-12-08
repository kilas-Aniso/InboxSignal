# Model card: InboxSignal email classifier

## What it is

A DistilBERT model (`distilbert-base-uncased`, 66M parameters) fine-tuned to sort a recruiting
email into one of five types: `REJECTED`, `INTERVIEW`, `ASSESSMENT`, `RECEIVED` (application
received) or `OTHER`. It is served as an ONNX model on CPU (`inboxsignal-export`). Around it,
rules extract the company, role and requisition ID, a matcher finds the tracker row, and status
rules propose an update that a person must approve.

## Intended use

One student's internship tracker: suggest Status updates from recruiting emails, with the
person approving every change. It is not meant for screening candidates, for other languages,
or for writing to any tracker without a person checking first.

## Training data

- **Train and validation:** template-built (synthetic) emails, each tied to one row of the
  tracker, from many Canadian tech and finance employers. Companies are split so that no
  company appears in two splits. See [reports/dataset.md](reports/dataset.md).
- **Not trained on:** any real email. Real emails are test-only.
- The rewording step (back-translation) is built but was not run, so the model was trained on
  the plain templates.

## Evaluation

| What | Where | Data |
|---|---|---|
| Baselines (majority, keywords, TF-IDF, zero-shot NLI) | [reports/baselines.md](reports/baselines.md) | validation (synthetic) |
| Tuning grid and the choice rule | [reports/grid.md](reports/grid.md) | validation (synthetic) |
| Errors of the chosen model | [reports/error_analysis.md](reports/error_analysis.md) | validation (synthetic) |
| One real-test score | [reports/classifier_results.md](reports/classifier_results.md) | real emails, scored once |
| Extraction | [reports/extraction_results.md](reports/extraction_results.md) | validation + real emails |
| Tracker matching | [reports/matching_results.md](reports/matching_results.md) | validation (+ real once labeled) |
| Size and CPU latency | [reports/inference.md](reports/inference.md) | validation |

Macro F1 is averaged over the labels that appear in the data being scored.

In brief (2026-12-08): chosen grid run `lr3e-05-e6-cw1`. On the 19 real test emails it got all
19 right (TF-IDF got 18). On synthetic validation it scored macro F1 1.000, tied with TF-IDF;
zero-shot NLI scored 0.839. Served as int8 ONNX: 68 MB, p95 latency 62 ms on 1 CPU thread.
On the hand-written samples, two interview emails were read as *Other*.

## Limits (read these before trusting a number)

- **Validation scores are inflated.** The synthetic emails come from a few templates per
  label, so validation is much easier than real email. Seven of eight grid runs, and TF-IDF,
  all score a perfect 1.000 there.
- **Interviews phrased casually can be missed.** "Let's chat about the role" and "Final round
  interview" samples were read as *Other*. Because *Other* never changes a status, the effect
  is a missed update, not a wrong one.
- **The real test set is tiny and lopsided:** 19 emails, 18 of them rejections. It can show
  whether rejections are caught; it cannot measure interview, assessment or received emails.
- **Extraction rules fit the templates.** They find the role in most template emails but in
  only a quarter of the real ones (see the extraction report).
- Canadian tech and finance recruiting, English only. French or unusual email formats are
  likely to be misread.
- Low-confidence predictions (below 0.6) never produce a proposal, and the status rules never
  downgrade a row or touch an `Offer` row, but a wrong label with high confidence can still
  produce a wrong proposal. That is why every write needs approval.

## Privacy

- Real emails never enter git (`data/` and `*.eml` are gitignored; `tests/test_privacy.py`
  checks this). The only `.eml` files in the repo are the made-up `samples/`.
- Names, email addresses, phone numbers, candidate IDs and links are redacted before an email
  is used, and the API redacts its input and does not log email text.
- Real emails never leave the machine: the Colab notebook uploads only synthetic files.
- No paid or hosted model APIs are used; every model runs locally.
