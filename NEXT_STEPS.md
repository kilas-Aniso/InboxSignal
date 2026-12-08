# Where we are and what comes next

Last updated: 2026-12-08. The plan is [PLAN.md](PLAN.md) (v3, free only).

## Where we are

The Day 1–14 build is finished. All code is written, 148 tests pass, CI is green, and every
results report is generated (see the Results section of [README.md](README.md)).

Done on 2026-12-08:
- Tuning grid, all 8 runs. Chosen: `lr3e-05-e6-cw1` ([reports/grid.md](reports/grid.md)).
- Error analysis, plus the one real-test score: DistilBERT got 19 of 19 right, TF-IDF 18 of 19
  ([reports/classifier_results.md](reports/classifier_results.md)). The real test set is now
  locked.
- Zero-shot NLI baseline: val macro F1 0.839 ([reports/baselines.md](reports/baselines.md)).
- ONNX export: the int8 model is 68 MB with a p95 latency of 62 ms
  ([reports/inference.md](reports/inference.md)).
- Dry run on the 20 samples ([reports/sample_dry_run.txt](reports/sample_dry_run.txt)). Two
  interview emails were read as *Other*; no wrong proposal resulted.
- The API was started locally and answered `/health` and `/process`. Docker is not installed on
  this laptop, so CI is what checks the image.
- Final README and model card.

## Needs me (not Claude)

1. `.venv/bin/inboxsignal-label review`: pick the tracker row for each of the 19 real emails, then
   `inboxsignal-label export` and `inboxsignal-match --final-test`. This is the last success
   criterion not yet measured: the matcher must never pick a wrong row on real emails.
2. First real Google Sheet write: a one-time free Google sign-in for `gspread`, then
   `inboxsignal-sync <folder> --sheet-id <id> --apply`.
3. Most useful next: export 20–40 more real recruiting emails as `.eml`, especially interviews,
   assessments and confirmations. The real test set has only rejections and one interview.

## After that (see [IDEAS.md](IDEAS.md))

Run the rewording step, build a real development set to fix role extraction (25% on real
emails), and the demo page.
