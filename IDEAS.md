# Ideas (after Day 14)

New ideas go here instead of into the build (PLAN.md section 2, rule 7).

- **Finish the rewording run** (`inboxsignal-data backtranslate`, about 35 minutes on CPU), then
  rerun the split, the grid and the reports. The template emails make validation scores too easy.
- **A small real development set.** Extraction rules scored 73% on role for template emails but
  25% on real ones; the QA model did the opposite. Tuning needs real emails that are not the
  test set (export 20 to 40 more as `.eml`, label them, keep the test set untouched).
- **QA model for the role only**, once a real development set exists to check it on. It must not
  fill requisition IDs (a wrong ID sends an update to the wrong row).
- Demo page (Next.js) and a live inbox connection (PLAN.md "Later").
