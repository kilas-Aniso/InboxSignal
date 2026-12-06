# Where we are and what comes next

Last updated: 2026-12-06. The plan is [PLAN.md](PLAN.md) (v3, free only).

## Where we are

All code for Days 1 to 12 is written, tested (148 tests) and pushed; CI is green on GitHub.

| Day | Work | State |
|---|---|---|
| 1–5 | Data, redaction, labeling tools, baselines, DistilBERT training | Done |
| 2 | Rewording (back-translation) | Code done; the full run is **paused** |
| 6 | Tuning grid | **3 of 8 runs done**, then stopped (see below) |
| 6 | Error analysis + one real-test score (`inboxsignal-evaluate`) | Code done, not run yet (needs the grid) |
| 7–8 | Extraction (rules + QA model) | **Done**: [report](reports/extraction_results.md), real test scored |
| 9 | Tracker matcher | Done on validation; real emails wait for my review |
| 10 | `inboxsignal-sync` (dry run, `--apply` asks before every write) | Code done |
| 11 | ONNX export, int8, speed test (`inboxsignal-export`) | Code done, not run yet (needs the grid) |
| 12 | API, Docker, CI | Done (CI builds and starts the image) |
| 13–14 | Model card, samples, final README | Model card and samples done; README not yet |

Grid runs finished so far (validation, template data):

| Run | Best epoch | Val macro F1 | Val loss |
|---|---:|---:|---:|
| lr2e-05-e4-cw1 | 4 | 0.910 | 0.680 |
| lr3e-05-e4-cw1 | 4 | 1.000 | 0.291 |
| lr5e-05-e4-cw1 | 4 | 1.000 | 0.056 |

Key finding so far: extraction rules find the role in 73% of template emails but only 25% of
real ones; the free QA model finds 69% on real ones. The templates are misleading; more real
emails would help most.

## Next, in order

1. **Finish the grid** (about 35 min on CPU; finished runs are skipped):
   `.venv/bin/inboxsignal-grid`
2. **Error analysis + the one real-test score:** `.venv/bin/inboxsignal-evaluate --final-test`
3. **Export and speed test:** `.venv/bin/inboxsignal-export`
4. **Dry run on the samples:**
   `.venv/bin/inboxsignal-sync samples/emails --tracker-csv samples/tracker.csv`
5. **Rewrite README.md** with the results (real vs synthetic clearly marked), then commit and push.

## Needs me (not Claude)

- `.venv/bin/inboxsignal-label review`: pick the tracker row for each of the 19 real emails, then
  `inboxsignal-label export` and `inboxsignal-match --final-test`.
- First real Google Sheet write: one-time free Google sign-in for `gspread`, then
  `inboxsignal-sync <folder> --sheet-id <id> --apply`.
- Optional, most useful: export 20–40 more real recruiting emails as `.eml`.

## Parked (see [IDEAS.md](IDEAS.md))

Finish the rewording run, a real development set, QA model for the role only.
