# Parser audit questions

This folder holds the labelled questions used to measure the question parser
(decision gate G1: at least 95% semantic accuracy, no systematic legs or negation error).

- `examples.jsonl` has 9 format examples copied from the question-writing guide. They
  show the row format only. They are not audit data and are never scored.
- `dev.jsonl` (at least 150 rows) is the set the parser is run on and repaired against.
- `final.jsonl` (about 60 rows, a different set) stays sealed until the freeze. Nobody
  tunes the prompt against it, and no question may appear in both files.

`dev.jsonl` and `final.jsonl` are written by people or by a non-Claude model, following
`QUESTION_WRITING_GUIDE.md`. Claude is the parser under test, so Claude must not write
or draft these questions. [`DEV_GENERATION_PROMPT.md`](DEV_GENERATION_PROMPT.md) is the prompt
used to write `dev.jsonl` with another model. The guide is in this folder: [`QUESTION_WRITING_GUIDE.md`](QUESTION_WRITING_GUIDE.md).

A second person must check every label against the guide and fill in `reviewer`
(it stays `null` until then).

`tests/test_parser_audit.py` checks the format, the label rules and the dev/final
overlap whenever the files are present. `notebooks/05_parser_audit.ipynb` runs the audit.
