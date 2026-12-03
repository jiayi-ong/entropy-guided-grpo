# Person B decisions (parser, question language, controllers, SFT demonstrations)

All decided by person B on 2026-12-01.

| ID | Decision | Option chosen | Reason |
|----|----------|---------------|--------|
| D1 | Positive and negative wording of the same attribute question | Both are valid and parse to one canonical predicate: "Can it fly?" is airborne, True, negated=False; "Can it not fly?" is airborne, True, negated=True; "Does it have no legs?" is legs, 0, negated=False; "Does it have legs?" is legs, 0, negated=True | Same question asked two ways |
| D2 | Comparison questions (gt, ge, lt, le), e.g. "more than 4 legs?" | Status invalid, not unsupported | Hard to score; the model can ask "exactly 4 legs?" instead |
| D3 | Random controller question pool | Any unasked catalog question, including ones that cannot split the surviving set | A truly random legal questioner |
| D4 | Shared guess rule for all controllers | One survivor: guess it. One move left: guess a survivor via the controller's seeded RNG. No unasked question splits: guess a survivor at random. Otherwise ask | Only question choice differs between controllers |
| D5 | Catalog for tables without a Schema (CI fixture) | `catalog_from_candidates` numbers the columns in order, allowed only for all-Boolean tables, raises otherwise; Zoo always uses `question_catalog(schema)` | Keeps fixture Q-IDs unchanged |
| D6 | Guess written as a sentence ("Is it the frog?", "Is it K?") | Status invalid; guesses must use the listed G-numbers | Guesses use G-numbers, which bypass the parser (work plan), and "invalid" teaches that. Team to confirm (meeting item 11) |
| D7 | Combined question about more than one attribute ("Does it have hair and lay eggs?") | Status invalid | The game answers one attribute at a time; consistent with comparisons (D2). Team to confirm (meeting item 12) |
