# Person A data decisions

Current defaults for the open data questions. Each is one setting in
`notebooks/01_data.ipynb` (or `DataProtocol`), so it can be changed and rebuilt.
A change alters manifests and their hash; rerun 01 and tell the other owners.

| Question | Default | Why | Where to change |
| --- | --- | --- | --- |
| Keep the "girl" row (r030, a human) | Keep, eligible | Keeps the 59-profile count stated in the abstract. It is a distinct profile, so it never makes a roster ambiguous. Excluding it leaves 58. | `EXCLUDED_ROW_IDS = ("r030",)` |
| Two different "frog" profiles | Keep both | They differ in attributes (one is venomous), so both are answerable. The named variant shows the second as "frog (2)"; the anonymous variant is unaffected. | `EXCLUDED_PROFILE_IDS` |
| Main candidate count | 16 for the baseline rollouts; manifests still hold 16 and 32 | 16 is faster to run and both sizes stay available until the pilot picks one. | `CANDIDATE_COUNT` in 02b; `CANDIDATE_COUNTS` in 01 |
| zoo.data provenance | See `data/raw/PROVENANCE.md` | Checked against the official UCI download when the network allows. | — |

Known limitation shared with training: the Q-ID question for a column asks
"is <column> true?", so `legs` cannot be asked usefully. 17 of 200 dev games at 16
candidates stay tied after every question (`02_environment.ipynb`).

**Update (2026-12-18).** The limitation above no longer holds. It described an earlier question list.
The current one has 21 questions, 6 of them "legs = k", and with it no dev game at 16 candidates
stays tied after every question (0 of 200, recomputed on 2026-12-18). Every training run and every
experiment under `results/experiments/` used the current list. "02b" in the table is now
`03_baseline_rollouts.ipynb`.
