# Source-linked pilot data

This is a small synthetic research pilot, not legal advice. The ten facts were manually paraphrased into three questions each from the linked provisions of the Russian Code of Administrative Offences. Source pages were checked on 2026-12-07 against the displayed edition effective 2026-11-03. Each answer is a concise paraphrase, not a quotation. There has been no independent legal-expert review.

Run `uv run --no-project python scripts/prepare_pilot.py` to reproduce the seed-42 split. Split units are fact IDs, not questions or articles: different facts from one article may appear in multiple splits. Six test questions represent only two facts. The old train/test files and undated local law corpus are retained for provenance but are not used in this pilot: at least one old answer contains an outdated fine. A full date-aware legal audit is still needed.

The questions and answers are synthetic and reflect limited topics and stylistic diversity. Do not compare the scores directly with the old README, claim SOTA, or interpret overlap metrics as legal accuracy. The source URLs remain necessary because legislation changes.
