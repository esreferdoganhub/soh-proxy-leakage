# Update 2026-12-28: blind re-reading of all 50 papers (supersedes the proxy counts below)
Readers (AI instances) did not see earlier codes; disagreements resolved against the text. Final codes: `final_codes.csv`; blind codes: `blind_codes.csv` (instructions in `BLIND_CODING.md`; `paper` is the neutral number the readers saw). In `final_codes.csv`, `undetermined` under `future_info` means that it could not be excluded from the text. Earlier `coded_*`/`verify_*` files are kept unchanged as the record of the first two passes.

| | NASA/CALCE | MIT and others | Total |
|---|---|---|---|
| strong proxy | 6 | 5 | 11 (6 explicit, 5 by interpretation) |
| full CC charge time from empty | 7 | 1 | 8 |
| at least one | 9 | 6 | 15 |

Without the hand-added MO11: 10 of 49 use a strong proxy.
Removed from strong: MO10, MO15, NC045. Added: NC056, MO23. Removed from full CC: MO14. The author checked the 11 strong classifications against the articles and agreed with all of them (not blind); the other codes were not verified by a human reader.

# First and second pass (2026-10-21; proxy counts superseded, split and baseline counts still valid)
50 papers (25 NASA/CALCE, 25 MIT/other), taken in order of OpenAlex citation count (2019–2025) where the open-access full text could be retrieved; median citations 27.5 (range 4–875), so not the most cited papers of the field.
MO11 (the audited PINN study) was not returned by the queries and was added by hand; without it 11 of 49 papers use a strong proxy.
Screening, coding and the second pass were done with an AI assistant (Claude); the second pass saw the original codes and covered positive codes only.
Verification: 40 positive codes re-read in a second pass; 37 confirmed, 3 downgraded to unclear.
Counts below = confirmed STRONG proxies used in the FINAL model (candidate-pool-only excluded).

| item | NASA/CALCE | MIT/other | total |
|---|---|---|---|
| P1/strong P2/P3 | 6 | 6 | 12 |
| strong P2c (full CC charge time from empty) | 7 | 2 | 9 |
| either | 10 | 8 | 18 |
| within-cell split | 14 | 8 | 22 |
| cell-held-out split | 8 | 12 | 20 |
| simple baseline | 6 | 6 | 12 |

Files: coded_*.csv, verify_*.csv, skipped_*.csv, candidates_*.csv. raw_* = third-party full texts, local only, never commit.
