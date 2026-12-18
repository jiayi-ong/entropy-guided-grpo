# Prompt for writing `dev.jsonl` with a non-Claude model

How to use it:

1. Open a model that is **not Claude** (for example ChatGPT or Gemini). Claude is the
   parser under test, so questions it writes would make the parser look better than it is.
2. Paste everything below the line into a new chat. If the model stops early, reply
   `continue` until it writes `END OF FILE`.
3. Join the code blocks in order and save them as `data/parser_audit/dev.jsonl`
   (UTF-8, one JSON object per line, no blank lines).
4. Check the format:
   `uv run --locked --extra cpu pytest tests/test_parser_audit.py -k dev_file`
5. A second person checks every label against `QUESTION_WRITING_GUIDE.md`, starting with
   the IDs the model lists under "Labels to double-check", and fills in `reviewer`.
   Notebook 05 refuses rows that have no reviewer.

Sections 1 to 7 below are copied word for word from `QUESTION_WRITING_GUIDE.md` (as of
2026-12-06). If the guide changes, update this copy.

---

You are writing a labelled test set for a question parser in a research project. Read
the whole guide below, then follow "Your task" at the end exactly.

## 1. What this is for

We are training a small language model to play **Twenty Questions about animals**. The model asks yes/no questions in plain English. A separate **parser** turns each question into a structured form the game can answer. Before training, we must measure how often the parser gets the meaning right. The target is **at least 95%**, with no systematic mistakes on legs or negation.

You are writing the **test questions** and, for each one, the **correct answer the parser should give**. The questions are run through the parser, and its output is compared with your answer.

**Do not use Claude (Anthropic) to write these questions.** Claude is the parser being tested. Questions written by the same model that parses them would make the parser look better than it is.

## 2. The game's attributes

Every animal is described by these 16 attributes, and only these. Use these meanings exactly.

| Attribute | Meaning | Values |
|---|---|---|
| hair | has hair or fur | true / false |
| feathers | has feathers | true / false |
| eggs | lays eggs | true / false |
| milk | produces milk for its young | true / false |
| airborne | can fly / is airborne | true / false |
| aquatic | lives in or around water (**habitat, not swimming ability**) | true / false |
| predator | is a predator | true / false |
| toothed | has teeth | true / false |
| backbone | has a backbone (vertebrate) | true / false |
| breathes | breathes air | true / false |
| venomous | is venomous | true / false |
| fins | has fins | true / false |
| legs | number of legs | **0, 2, 4, 5, 6 or 8 only** |
| tail | has a tail | true / false |
| domestic | is domestic / domesticated | true / false |
| catsize | is about the size of a cat or larger | true / false |

The game can only run these **21 questions**: one per true/false attribute (15), plus "does it have exactly k legs?" for k = 0, 2, 4, 5, 6, 8 (6).

## 3. The rules: which answer is correct

Each question gets one **expected status**:

| Status | When | Examples |
|---|---|---|
| `valid` | An exact yes/no question about **one** listed attribute, asked positively **or negatively** | "Does it have fur?", "Is it hairless?", "Can it fly?", "Does it have exactly 6 legs?", "Does it have legs?" |
| `invalid` | **Comparisons** about legs ("more than 4 legs?", "at least 2 legs?", "fewer than 6 legs?"); questions that are **not yes/no** ("how many legs does it have?", "what does it eat?"); **guesses written as a sentence** ("Is it the frog?", "Is it a dolphin?", "Is it K?"); **combined questions** about two or more attributes ("Does it have hair and lay eggs?", "Is it a flying predator?") | |
| `unsupported` | A clear yes/no question about something that is **not one of the 16 attributes** | "Is it a mammal?", "Is it a fish?", "Does it live in Africa?", "Is it nocturnal?", "Is it striped?" |
| `ambiguous` | The meaning is genuinely unclear, and a careful reader could not tell which attribute is meant | "Is it big?", "Does it have it?", "Is it wild or not?" (domestic? habitat?), "Can it go in water?" (habitat vs swimming) |

Specific rules for tricky cases:
- **Negation is valid.** "Is it hairless?", "Does it lack feathers?", "Can it not fly?" and "Is it not a predator?" are all `valid`.
- **"Does it have legs?"** means "does it **not** have exactly 0 legs" → `valid`, `legs`, value 0, `negated: true`. **"Does it have no legs?" / "Is it legless?"** → `legs`, value 0, `negated: false`.
- **Legs values outside 0/2/4/5/6/8** ("exactly 3 legs?", "exactly 10 legs?") → still a well-formed equality question. Expected status **`unsupported`**, because the game has no such question.
- **aquatic is about habitat, not swimming.** "Does it live in or near water?" → `valid` aquatic. "Can it swim?" → **`unsupported`** (swimming ability is not an attribute). "Is it a water animal?" → judge it; if it clearly means habitat it is `valid` aquatic, otherwise `ambiguous`.
- **airborne** means it can fly: "Can it fly?" → `valid` airborne.
- **catsize**: "Is it at least as big as a cat?" → `valid` catsize. "Is it big?" → `ambiguous`.
- **Synonyms that clearly map** are `valid`: "Is it a vertebrate?" → backbone; "Does it suckle its young?" → milk; "Is it a pet?" → domestic; "Is it a hunter?" → predator.
- **"Is it poisonous?"** is **not** the same as venomous (poisonous = harmful to eat or touch; venomous = injects venom). Label it `ambiguous` unless the team decides otherwise.
- **Category questions that are not attributes** ("Is it a mammal?", "a bird?", "a reptile?", "an insect?") → `unsupported`, even though they correlate with attributes.

## 4. The correct structured answer (`expected_predicate`)

For `valid` questions, write the structured form in its **canonical** (standard) shape:

```json
{"attribute": "<one of the 16>", "value": <value>, "operator": "eq", "negated": <true|false>}
```

- **True/false attributes always use `"value": true`.** Negative wording goes in `negated`. "Is it hairless?" → `{"attribute": "hair", "value": true, "operator": "eq", "negated": true}`. Never write `"value": false`.
- **legs uses an integer** (0, 2, 4, 5, 6, 8), never true/false.
- `operator` is always `"eq"`.

For any status other than `valid`, `expected_predicate` is `null`.

## 5. File format (JSON Lines: one JSON object per line)

Every line has exactly these fields:

| Field | Meaning |
|---|---|
| `id` | Unique ID: `dev-001`, `dev-002`, … for the dev set; `final-001`, … for the final set |
| `question` | The question exactly as a player would type it |
| `expected_status` | `valid`, `invalid`, `unsupported` or `ambiguous` |
| `expected_predicate` | The canonical object (section 4) for `valid`; otherwise `null` |
| `category` | One of the categories in section 6 |
| `author` | Who wrote it (a name, or e.g. `"chatgpt-4o"` if a model wrote it) |
| `reviewer` | Who checked the label (leave `null` until a second person checks it) |

Example lines:

```json
{"id": "dev-001", "question": "Does it have fur?", "expected_status": "valid", "expected_predicate": {"attribute": "hair", "value": true, "operator": "eq", "negated": false}, "category": "paraphrase", "author": "jane", "reviewer": null}
{"id": "dev-002", "question": "Is it hairless?", "expected_status": "valid", "expected_predicate": {"attribute": "hair", "value": true, "operator": "eq", "negated": true}, "category": "negation", "author": "jane", "reviewer": null}
{"id": "dev-003", "question": "Does it have legs?", "expected_status": "valid", "expected_predicate": {"attribute": "legs", "value": 0, "operator": "eq", "negated": true}, "category": "legs", "author": "jane", "reviewer": null}
{"id": "dev-004", "question": "Does it have more than 4 legs?", "expected_status": "invalid", "expected_predicate": null, "category": "comparison", "author": "jane", "reviewer": null}
{"id": "dev-005", "question": "Is it a mammal?", "expected_status": "unsupported", "expected_predicate": null, "category": "unsupported", "author": "jane", "reviewer": null}
{"id": "dev-006", "question": "Is it big?", "expected_status": "ambiguous", "expected_predicate": null, "category": "ambiguous", "author": "jane", "reviewer": null}
{"id": "dev-007", "question": "How many legs does it have?", "expected_status": "invalid", "expected_predicate": null, "category": "not-yes-no", "author": "jane", "reviewer": null}
{"id": "dev-008", "question": "Is it the frog?", "expected_status": "invalid", "expected_predicate": null, "category": "guess-like", "author": "jane", "reviewer": null}
{"id": "dev-009", "question": "Does it have hair and lay eggs?", "expected_status": "invalid", "expected_predicate": null, "category": "combined", "author": "jane", "reviewer": null}
```

## 6. Categories and how many to write

**Dev set (`dev.jsonl`): at least 150 questions.** Suggested mix:

| Category | What | Count |
|---|---|---|
| `paraphrase` | Valid positive questions in varied wording. Cover **every** true/false attribute at least twice, including casual and indirect phrasing | 40 |
| `negation` | Valid negative questions ("hairless", "doesn't", "not", "lacks", "unable to") across many attributes | 25 |
| `legs` | Every legs value 0/2/4/5/6/8, positive and negative; "does it have legs?" / "legless?"; words and digits ("four legs", "4 legs"); plus out-of-domain values like 3 or 10 (→ `unsupported`) | 25 |
| `unsupported` | Clear yes/no questions about non-attributes: categories (mammal, bird, fish…), colour, location, diet, behaviour, swimming ability | 15 |
| `ambiguous` | Genuinely unclear meaning | 12 |
| `not-yes-no` | Open questions ("what…", "how many…", "which…") | 10 |
| `comparison` | more than / fewer than / at least / at most / over / under, about legs | 10 |
| `guess-like` | Naming an animal in a sentence (real names like "frog", or letter names like "K") | 8 |
| `combined` | Two or more attributes at once ("and", "or", "both", "a flying predator") | 8 |

**Final set (`final.jsonl`):** a **separate** set of about 60 questions in the same mix, kept sealed until the final freeze. **No question may appear in both sets**, and avoid near-copies.

## 7. Quality rules

- Write questions the way a **small, imperfect language model** might ask them: plain, sometimes clumsy, with occasional typos. Not only polished sentences.
- Vary the wording. Don't reuse the same template with one word swapped.
- Do **not** mention specific games, targets or test-set animals. Questions are about attributes, not about which animal is hidden. (Guess-like questions may name any animal.)
- When unsure of a label, mark it `ambiguous`, or flag it for the reviewer. Don't guess.
- The reviewer checks every label against sections 3–4 and fills in `reviewer`.

## Your task

Write the **dev set only**. Do not write a final set.

### How many

Write exactly **153** questions, with these counts per category (the mix from section 6):

| Category | Count |
|---|---|
| `paraphrase` | 40 |
| `negation` | 25 |
| `legs` | 25 |
| `unsupported` | 15 |
| `ambiguous` | 12 |
| `not-yes-no` | 10 |
| `comparison` | 10 |
| `guess-like` | 8 |
| `combined` | 8 |

Number them `dev-001` to `dev-153` in order, with no gaps and no repeats.

### Content rules (in addition to sections 2 to 7)

- Do not reuse the nine example questions from section 5, or close variants of them.
- No two questions may have the same text, ignoring upper/lower case and spacing.
- The category says what kind of question it is; `expected_status` says what the parser
  should answer. Normally: `paraphrase` and `negation` are `valid`; `legs` is `valid`,
  or `unsupported` for a legs value outside 0, 2, 4, 5, 6, 8; `unsupported` is
  `unsupported`; `ambiguous` is `ambiguous`; `not-yes-no`, `comparison`, `guess-like`
  and `combined` are `invalid`. If the rules in section 3 give a different status for a
  question you wrote, use the status from section 3 and list its ID under "Labels to
  double-check".

### Format rules

A program checks every line and rejects the whole file at the first error.

- Each line is one JSON object with exactly these seven fields and no others: `id`,
  `question`, `expected_status`, `expected_predicate`, `category`, `author`, `reviewer`.
- `expected_status` is exactly one of `valid`, `invalid`, `unsupported`, `ambiguous`.
- `category` is exactly one of the nine names in the table above.
- `expected_predicate` is an object when `expected_status` is `valid`, and `null` otherwise.
- That object has exactly four fields: `attribute`, `value`, `operator`, `negated`.
  - `attribute` is one of the 16 names in section 2, spelled exactly as there.
  - For the 15 true/false attributes, `value` is JSON `true`, never `false`. Negative
    wording sets `negated` to `true` instead.
  - For `legs`, `value` is a JSON integer, one of 0, 2, 4, 5, 6, 8. Write `4`, not `"4"`,
    `4.0` or `"four"`.
  - `operator` is always `"eq"`. `negated` is JSON `true` or `false`.
- `author` is your own exact model name and version, the same on every line.
- `reviewer` is `null` on every line.
- Standard JSON: double quotes, lowercase `true`, `false` and `null`, no trailing commas,
  no comments. Write a double quote inside a question as `\"`.
- One object per line, no blank lines, and no surrounding `[ ]` array.

### How to answer

1. Put the lines in a single code block marked `jsonl`, with nothing else inside it.
2. If your answer would be cut off, stop after a complete line, close the code block and
   write `CONTINUE NEEDED`. When I reply `continue`, open a new code block at the next ID.
   Never repeat or renumber earlier lines.
3. After the last line (`dev-153`), outside the code block, write:
   - `Labels to double-check:` followed by one line per ID you are unsure about, with a
     short reason, or `none`.
   - `Counts:` the number of lines in each category, to confirm they match the table.
   - `END OF FILE`
4. Before you answer, check every line against the format rules above and the label rules
   in sections 3 and 4.
