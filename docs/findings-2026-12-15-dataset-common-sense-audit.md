# Findings: common-sense errors in the UCI Zoo data, and whether they affected the model (2026-12-15)

## Why this report exists

While playing the web game, the user raised two points about the data behind the game:

1. **The question set.** There is no question such as "Is it a mammal?", while "Does it breathe
   air?" looks like an odd question to ask. How is the set of questions defined?
2. **A wrong fact.** The aardvark is coded as having no tail, but aardvarks have tails.

The user asked whether errors like these in the dataset might have hurt the model's performance.
This report:
- explains how the question set is built;
- lists the suspected errors in the dataset, after a common-sense review of all 101 rows;
- checks whether the errors affected the model, using the model's saved games;
- says what correcting the data would cost.

No data, configuration or code was changed. The appendix holds the script behind every number
in this report. The script is read-only.

## Short answers

- **The questions are the dataset's columns.** There are 21 questions: one yes/no question for
  each of the 15 yes/no columns of UCI Zoo, and six "exactly k legs?" questions.
  - UCI Zoo also has a class column (mammal, bird, reptile, fish, amphibian, bug, invertebrate).
    The project leaves it out on purpose.
  - "Is it a mammal?" is still available under another name. In this dataset "feeds its young
    milk" is true for exactly the 41 mammals, and "has feathers" is true for exactly the 20 birds.
  - "Breathes air?" is one of UCI's own columns. In practice it separates the fish and the
    water-breathing invertebrates from everything else.
- **The data has about a dozen clear factual errors,** the aardvark's tail among them. There
  are also several debatable values. All of them come from the original UCI file. They were not
  added by this project.
- **The errors do not appear to have hurt the model.**
  - The model reads the full table of animals and values, and the game answers from that same
    table. So a wrong value is wrong in the same way on both sides.
  - The SFT model won 192 of its 200 saved dev games.
  - All 8 losses were guesses made too early, between two or three animals that were all still
    possible.
  - 3 of those 8 losses involve a wrong legs value. In all three, a tie would still have
    existed if the values had been correct.
- **The errors do hurt human players.** People play from their own knowledge of animals, so a
  wrong value can mislead them.
- **Correcting the data is not a small fix.** Corrections merge and split profiles (59 → 57),
  which changes every game and breaks comparability with every run so far. The recommendation
  is not to correct the training data mid-project.

## 1. How the question set is built

**The attributes.** The game uses the 16 feature columns of UCI Zoo, with the plain-English
definitions in `configs/datasets/uci_zoo.json`:

- **15 yes/no columns:** hair, feathers, eggs, milk, airborne, aquatic, predator, toothed,
  backbone, breathes, venomous, fins, tail, domestic, catsize.
- **1 number:** legs, with the values 0, 2, 4, 5, 6 and 8.

**The questions.** `question_catalog` in `src/baselines_sft/catalog.py` turns the attributes into
21 questions, in a fixed order:

| Q-ID | Question | Q-ID | Question |
| --- | --- | --- | --- |
| Q0 | hair | Q11 | fins |
| Q1 | feathers | Q12–Q17 | exactly 0, 2, 4, 5, 6, 8 legs |
| Q2 | eggs | Q18 | tail |
| Q3 | milk | Q19 | domestic |
| Q4 | airborne | Q20 | catsize |
| Q5 | aquatic | | |
| Q6 | predator | | |
| Q7 | toothed | | |
| Q8 | backbone | | |
| Q9 | breathes | | |
| Q10 | venomous | | |

The same question appears in three wordings, depending on who reads it:
- **The model** sees the column name, for example `Q9: is breathes true?`
  (`_question_label` in `src/rl_pipeline/rollout.py`).
- **The parser** sees the definition, for example "Is it true that it breathes air?"
  (`question_text` in `src/baselines_sft/catalog.py`).
- **The web game** shows a short label, for example "Breathes air?"
  (`configs/web_game.json` on the `feat/web-game` branch).

**Why there is no "Is it a mammal?" question.** UCI Zoo has a 17th column, `type`, which is
the animal's class:

| Code | Class |
| --- | --- |
| 1 | mammal |
| 2 | bird |
| 3 | reptile |
| 4 | fish |
| 5 | amphibian |
| 6 | bug |
| 7 | invertebrate |

The dataset configuration lists it in `exclude_columns`, with the note "'type' is the class
label: kept for the audit, never an attribute". The parser's rules then mark "Is it a mammal?"
as `unsupported` on purpose (`PROMPT_RULES` in `src/parser/api.py`). The repository records this
decision, but not a longer reason for it.

The data shows what a class question would and would not add:
- **Mammal and bird are already askable.** `milk` is 1 for exactly the 41 mammal rows and 0 for
  every other row. `feathers` is 1 for exactly the 20 bird rows. So "Feeds young milk?" *is*
  "Is it a mammal?", and "Has feathers?" *is* "Is it a bird?".
- **The class adds no new information.** It is a function of the 16 attributes: no two rows
  with the same 16 values have different classes. Every profile is already unique on the 16
  attributes, so every game can already be solved without a class question.
- **What it would add is shortcuts.** A class question would pick out the reptiles,
  amphibians, fish, bugs or invertebrates in one question, where today it takes several. For
  example, "has fins" alone also catches the dolphin, porpoise, seal and sea lion. So class
  questions could make some games shorter. They would not make any game winnable that is not
  winnable now.

Recommendation, agreed with the user: keep the 21-question catalog as it is. Adding questions
would renumber the Q-IDs. That would invalidate the SFT data, the SFT adapter and the
comparability of every run so far. One option that was not taken: in the web game only, relabel
"Feeds young milk?" as "Is it a mammal (feeds its young milk)?". The question is the same, so
nothing would change for the model.

**Why "Breathes air?" looks odd.** Almost every land animal breathes air, so the question seems
to have an obvious answer. In this dataset `breathes` is 0 for 21 of 101 rows (12 of the 59
profiles):
- every fish;
- the water-breathing invertebrates: clam, crab, crayfish, lobster, octopus, sea wasp, starfish;
- the sea snake, which is an error (see below).

So in practice the question means "does it breathe with lungs (or through the air) rather than
with gills?". It splits off about one animal in five, which makes it a useful question despite
its wording.

## 2. Suspected errors in the data

The review went through all 101 raw rows by hand. Each value was checked against common
knowledge. No web sources were used, so each finding is labelled with a confidence level.

**What a "profile" is.** Rows with identical values on all 16 attributes are merged into one
profile. The profile is shown under its first row's name. For example, the "aardvark" profile
also stands for the bear. Errors in such hidden rows still matter, because they decide which
rows are merged.

### High confidence

| Row (profile shown as) | Attribute | Coded | Should be | Reason |
| --- | --- | --- | --- | --- |
| aardvark | tail | 0 | 1 | Aardvarks have a long, thick tail. |
| bear (aardvark) | tail | 0 | 1 | Bears have a short tail. |
| seasnake | breathes | 0 | 1 | Sea snakes are reptiles that breathe air with lungs. |
| clam | aquatic | 0 | 1 | Clams live in water. |
| clam | predator | 1 | 0 | Clams filter food from the water. |
| crab | legs | 4 | 8 or 10 | Crabs have 8 walking legs plus 2 claws. |
| crayfish, lobster (crayfish) | legs | 6 | 8 or 10 | Crayfish and lobsters are built like crabs: 8 walking legs plus 2 claws. |
| squirrel | legs | 2 | 4 | Squirrels walk on four legs. |
| platypus | venomous | 0 | 1 | The male platypus has a venomous spur on its hind legs. |
| seahorse (haddock) | toothed | 1 | 0 | Seahorses have no teeth; they suck in food through the snout. |
| toad | toothed | 1 | 0 | True toads have no teeth. |
| toad | predator | 0 | 1 | Toads eat insects. The frog rows, coded the same way otherwise, say predator = 1. |

For crabs, crayfish and lobsters, the right value depends on whether the claws count as legs.
That would be 8 or 10, but in either case 4 and 6 are wrong. The script uses 8.

### Medium confidence, or debatable

- **seal:** tail = 0 (seals have a short tail), and legs = 0. The sea lion has tail = 1 and
  legs = 2, although both animals have four flippers.
- **slowworm, stingray, pitviper:** eggs = 1, although these mostly give birth to live young.
  Some pit vipers do lay eggs.
- **octopus:** venomous = 0. All octopuses have venom, though only a few are dangerous to
  people.
- **wasp:** predator = 0. Many wasps hunt insects to feed their larvae.
- **flamingo:** aquatic = 0. Flamingos wade in lakes and lagoons. The definition used here is
  "lives in or around water".
- **catsize** ("about the size of a cat or larger") is fuzzy:
  - The hare and the opossum are coded 0, although both are about cat-sized or larger.
  - The mink and the polecat are coded 1, although both are smaller than a cat.

### Coding conventions, not errors

- **"Hair" on insects.** It is 1 for the honeybee, housefly, moth and wasp, but 0 for the gnat,
  flea, ladybird and termite. Insect "hairs" are bristles, so either coding can be defended, but
  it is not consistent.
- **Arms counted as legs.** The octopus has 8 "legs" and the starfish 5. These are arms.
- **Upright animals.** The gorilla and the wallaby (and the girl) have legs = 2. This counts the
  legs used for walking upright or hopping.
- **"frog (2)".** Its venomous = 1 most likely describes a poison frog. Such a frog is poisonous
  to touch or eat, which is not the same as venomous (injecting venom). The web game already
  shows this row as "poison frog".
- **Domestic and airborne.** carp domestic = 1 (koi), honeybee domestic = 1 (kept hives) and
  chicken airborne = 1 (short flights) can each be argued either way.
- **The "girl" row.** A human in an animal game is a known oddity. It is kept on purpose: see
  `docs/DATA_DECISIONS.md`.

### Checks by rule

Some combinations of values are impossible by common sense. The script counts the rows that
break each rule:

| Rule | Rows that break it |
| --- | --- |
| An animal that does not breathe air must live in water (breathes = 0 ⇒ aquatic = 1) | clam |
| An animal with fins lives in water (fins = 1 ⇒ aquatic = 1) | none |
| An animal without a backbone has no teeth (backbone = 0 ⇒ toothed = 0) | none |
| Vertebrates with no tail (a list to check, not a rule) | aardvark, bear, cavy, frog ×2, girl, gorilla, seal, toad |

In the last row, the guinea pig (cavy), the frogs, the toad, the girl and the gorilla really
have no external tail. The aardvark, the bear and the seal do have one.

## 3. Did the errors affect the model?

### Why a wrong value cannot make a game inconsistent

The game is a closed world:

- The model's prompt lists every candidate with all 16 values, for example
  `G3: name=aardvark hair=1 … tail=0 …`. See `public_prompt` in `src/rl_pipeline/rollout.py`.
- The environment answers every question from that same table
  (`src/game_environment/environment.py`).
- With the candidate hint on, the environment also lists the animals that are still possible
  after each answer. The hint has been on in every game-playing run since iteration 2
  (`show_remaining: true` in `configs/experiments/shared.json`).

So a factually wrong value is wrong in the same way in the table the model reads and in the
answers it gets. A wrong value can never rule out the true animal, and it can never make a game
unwinnable.

The errors still change the game in two ways:
- **They change which animals stay tied after a question.** The crab, coded with 4 legs, stays
  tied with the frog after "exactly 4 legs?".
- **The model's own knowledge may conflict with the table.** The model knows that aardvarks have
  tails. If it trusts that knowledge over the table when it picks a question or a guess, it can
  make a worse choice.

The errors are the same in every experimental arm, so they cannot bias a comparison between
reward arms. At most they change how hard particular games are.

### What the SFT model's 200 dev games show (observations)

**Source.** The source is the SFT model's replay of the 200 dev games with 16 candidates,
made for the web game:
- file: `results/web-replays/sft-3440aa4-dev-c16.json`, on branch `feat/web-game`, commit
  `7dd04bb`;
- model: the adapter `sft_adapter-20261209T060547Z-3440aa4-pilot`, on Qwen2.5-1.5B-Instruct;
- settings: greedy decoding and the candidate hint.

**The games.** The script rebuilt the game manifests from the raw file. They match the digest
recorded for the runs (`332ad25d…`). It then replayed each game's answers to recover which
animals were still possible at every step. In every game the true animal was still possible at
the end, as the closed-world argument says it must be.

| Measure | Result |
| --- | --- |
| Games won | 192 of 200 |
| Games lost | 8, all by a wrong guess |
| Wrong guesses where the guessed animal was still possible | 8 of 8 (7 with 2 animals left, 1 with 3) |
| Won, when the true animal's profile contains a high-confidence error | 19 of 20 |
| Won, when it does not | 173 of 180 |

**The 8 lost games.** The last column replays the same questions with the high-confidence
corrections applied.

| Game | True animal | Guessed | Other animals still possible, and what separates them from the true animal | Error involved? | Still possible with corrected values |
| --- | --- | --- | --- | --- | --- |
| dev-c16-00003 | crab | frog | frog: toothed, backbone, breathes | yes: crab legs = 4 kept the frog tied after "exactly 4 legs?" | crab, starfish |
| dev-c16-00129 | frog | crab | crab: toothed, backbone, breathes | yes: same pair, same reason | frog, toad |
| dev-c16-00032 | gnat | crayfish | flea: airborne; crayfish: airborne, aquatic, predator, breathes | yes: crayfish legs = 6 kept it in after "exactly 6 legs?" | gnat, flea |
| dev-c16-00036 | slug | gnat | gnat: airborne, legs | no | slug, gnat |
| dev-c16-00062 | gnat | flea | flea: airborne | no | gnat, flea |
| dev-c16-00132 | gnat | flea | flea: airborne | no | gnat, flea |
| dev-c16-00181 | rhea | vulture | vulture: airborne | no | rhea, vulture |
| dev-c16-00182 | vulture | rhea | rhea: airborne | no | rhea, vulture |

### Interpretation

- **The losses are early guesses, not cases of being misled by a wrong value.** In every lost
  game the model guessed while two or three animals were still possible. One more question
  would have separated them.
- **An error is involved in 3 of the 8 losses, but did not cause them.** With the corrected
  values and the same questions, each of the three games still ends in a two-way tie:
  - crab with starfish, instead of crab with frog;
  - frog with toad, because the corrected toad is a predator and is no longer ruled out;
  - gnat with flea, instead of gnat, flea and crayfish.

  So the errors changed which animals were tied, not whether there was a tie.
- **No sign that the model trusts its own knowledge over the table.** In the crab and frog pair,
  the model once guessed frog when the answer was crab, and once guessed crab when the answer was
  frog. If its knowledge ("crabs do not have 4 legs") were overriding the table, both guesses
  would have gone towards the frog. Two cases are very little evidence either way.
- **Overall:** the data errors do not explain the model's losses.

### Caveats

- **Small numbers.** There are only 8 losses, and only 20 games have a true animal with a
  high-confidence error.
- **Which policy.** The replay is the SFT starting point, with greedy decoding. It is not a
  GRPO-trained policy, and not the temperature-1 sampling used in training. The closed-world
  argument holds for any policy, but the "no sign of trusting its own knowledge" observation has
  only been checked for this one.
- **The correction counterfactual keeps the questions fixed.** A model playing on corrected
  data might ask different questions.
- **A cleaner test exists if it is ever needed.** To measure how much the model's own animal
  knowledge matters at all, play the same games with the anonymous variant of the data
  (`profiles_anonymous.csv`), where the names are hidden. The manifests pair the named and
  anonymous games exactly. This was not run.

## 4. Where the errors do matter: human players

The web game shows the animals' names and pictures. Human players answer from their own
knowledge of animals; the table of values is only in a facts panel that they must open. A player
who asks "Has a tail?" while the hidden animal is the aardvark will be misled, which is how this
error was found.

For human players, the errors that matter are the ones on displayed names:
- aardvark tail;
- seasnake breathes;
- clam aquatic and predator;
- crab legs and crayfish legs;
- squirrel legs;
- platypus venomous;
- toad toothed and predator.

Errors on hidden rows (the bear's tail, the lobster's legs, the seahorse's teeth) are invisible
to a player. For example, the haddock shown in the game really does have teeth.

The web game already has a way to warn players: `surprising_facts` in `configs/web_game.json`
on `feat/web-game`. It currently flags only crab legs and crab breathes. Adding the errors
above to it was offered and not taken.

The same point applies to any comparison of humans with the model. The model reads the table,
and humans do not, so humans are at a disadvantage on games that involve these animals.

## 5. What correcting the data would cost

Profiles are rows merged by identical values, so corrections change the profiles themselves.
With all the high-confidence corrections applied together:

| Change | Effect on the profiles |
| --- | --- |
| aardvark and bear get a tail | They join the boar profile (boar, cheetah, leopard, lion, …). The "aardvark" profile exists only because of the error. |
| squirrel gets 4 legs | It joins the hare profile (hare, vole). |
| crab, crayfish and lobster get 8 legs | They become a single profile. |
| seahorse loses its teeth | It leaves the haddock profile and becomes its own profile. |
| toad loses its teeth and becomes a predator | It stays its own profile. With only the predator fix it would join the frog. |

The profile count goes from 59 to 57. Any correction would mean:
- new profiles, new game manifests and a new manifest digest;
- new SFT demonstrations and a new SFT adapter;
- new probe states;
- no comparability with any run made so far.

The evidence in section 3 says the errors do not explain the model's losses. Recommendation:
**do not correct the training data mid-project.** If a corrected version is ever wanted, build
it as a separate, named dataset version that starts a new set of runs.

## 6. Two side observations (outside the scope of this audit)

**The SFT model almost never asks "airborne".**
- In 6 of the 8 lost games, "airborne" alone would have separated the true animal from every
  other remaining animal.
- The SFT model asks about `airborne` in 1 of its 200 dev games. The greedy controller whose
  games it was fine-tuned on asks it in 51.
- Smaller gaps exist for `toothed` (18 against 73 games) and `eggs` (14 against 68).

This looks like a blind spot that came from fine-tuning, and it is a more likely cause of the
model's losses than the data errors. It was not investigated further here.

**A stale hash in a committed data file.**
- `data/processed/uci_zoo/profile_audit.json` records `dataset_sha256` as `c8fa0228…`. That is
  the hash of `zoo.data` with Windows (CRLF) line endings.
- The manifests and `data/raw/PROVENANCE.md` record `cddc71c2…`, the hash of the file as
  committed, with LF line endings.
- The values in the file are not affected; only the recorded hash is stale. It was left as it
  is.

## Appendix: how the numbers were made

**Inputs:**
- `data/raw/zoo.data`, SHA-256 `cddc71c2…f0315`;
- `configs/datasets/uci_zoo.json`;
- the project code in `src/`;
- the SFT replay `results/web-replays/sft-3440aa4-dev-c16.json` (SHA-256 `a729cb9d…3ab0`,
  commit `7dd04bb` on `feat/web-game`);
- the greedy replay `results/web-replays/greedy-dev-c16.json` (SHA-256 `3da99518…e2e7`, commit
  `e08f696`).

**How to run it.** Run the script from the root of the `rl-experiments` worktree, with the
`web-game` worktree beside it:

```
PYTHONPATH=src uv run --no-sync python audit_checks.py
```

The script writes nothing. It rebuilds the profiles and the manifests in memory, and stops if
their digest does not match the one recorded for the runs.

```python
"""Read-only checks behind docs/findings-2026-12-15-dataset-common-sense-audit.md."""

import copy
import json
from collections import Counter
from pathlib import Path

from game_environment.dataset import load_dataset, load_spec
from game_environment.manifests import DataProtocol, generate_manifests, manifests_digest
from game_environment.profiles import audit_profiles

ROOT = Path(".")
REPLAY = ROOT / "../web-game/results/web-replays/sft-3440aa4-dev-c16.json"
RECORDED_MANIFESTS_SHA256 = "332ad25d4805aa8c211cdb5390f0edf1ef2d0d1aade692b37cea46cd3da46a3b"
# Every raw row named in the high-confidence error table of the findings doc.
ERROR_ROWS = {
    "aardvark", "bear", "seasnake", "clam", "crab", "crayfish", "lobster",
    "squirrel", "platypus", "seahorse", "toad",
}
TYPES = {1: "mammal", 2: "bird", 3: "reptile", 4: "fish", 5: "amphibian", 6: "bug", 7: "invertebrate"}

# 1. Rebuild the profiles and the game manifests in memory, from the raw file and the code,
#    exactly as build_data does, and check them against the recorded digest.
protocol = DataProtocol()
spec = load_spec(ROOT / protocol.spec_path)
pipeline_rows, schema, dataset_hash = load_dataset(spec, ROOT)
# A plain copy of the raw table, with the class label, for the checks in steps 2 to 4.
columns = spec["columns"]
raw = [line.split(",") for line in (ROOT / spec["source"]).read_text().splitlines() if line]
rows = [{c: (v if c == "animal_name" else int(v)) for c, v in zip(columns, r)} for r in raw]
audit = audit_profiles(
    pipeline_rows,
    schema,
    excluded_row_ids=list(protocol.excluded_row_ids),
    excluded_profile_ids=list(protocol.excluded_profile_ids),
    flag_names=list(spec["flag_names"]),
    anonymous_seed=protocol.anonymous_seed,
)
manifests = generate_manifests(
    audit,
    seed=protocol.manifest_seed,
    dataset_hash=dataset_hash,
    n_reserved=protocol.n_reserved_profiles,
    split_sizes=dict(protocol.split_sizes),
    candidate_counts=list(protocol.candidate_counts),
    reserved_games=protocol.reserved_games,
    reserved_candidate_count=protocol.reserved_candidate_count,
)
assert manifests_digest(manifests) == RECORDED_MANIFESTS_SHA256, "manifests differ from the runs"
print("raw zoo.data sha256:", dataset_hash)
print("rebuilt manifests match the recorded digest:", RECORDED_MANIFESTS_SHA256[:8])
print("rows:", len(rows), "profiles:", audit["n_profiles"])

# 2. Class label versus attributes.
for code, label in TYPES.items():
    members = [r for r in rows if r["type"] == code]
    print(f"{label:12s} n={len(members):2d} milk={Counter(r['milk'] for r in members)} "
          f"feathers={Counter(r['feathers'] for r in members)}")
attributes = [c for c in columns if c not in ("animal_name", "type")]
types_per_vector: dict[tuple[int, ...], set[int]] = {}
for r in rows:
    types_per_vector.setdefault(tuple(r[a] for a in attributes), set()).add(r["type"])
print("attribute vectors with more than one class:",
      [v for v in types_per_vector.values() if len(v) > 1])

# 3. Rule checks: combinations that common sense says cannot happen.
rules = {
    "breathes=0 but aquatic=0": lambda r: r["breathes"] == 0 and r["aquatic"] == 0,
    "fins=1 but aquatic=0": lambda r: r["fins"] == 1 and r["aquatic"] == 0,
    "backbone=0 but toothed=1": lambda r: r["backbone"] == 0 and r["toothed"] == 1,
    "vertebrate with tail=0": lambda r: r["backbone"] == 1 and r["tail"] == 0,
}
for rule, broken in rules.items():
    print(f"{rule}: {[r['animal_name'] for r in rows if broken(r)]}")

# 4. What applying the high-confidence corrections would do to the deduplicated profiles.
fixes = {
    ("aardvark", "tail"): 1, ("bear", "tail"): 1, ("seasnake", "breathes"): 1,
    ("clam", "aquatic"): 1, ("clam", "predator"): 0, ("crab", "legs"): 8,
    ("crayfish", "legs"): 8, ("lobster", "legs"): 8, ("squirrel", "legs"): 4,
    ("platypus", "venomous"): 1, ("seahorse", "toothed"): 0, ("toad", "toothed"): 0,
    ("toad", "predator"): 1,
}


def n_profiles(table: list[dict]) -> int:
    return len({tuple(r[a] for a in attributes) for r in table})


fixed = copy.deepcopy(rows)
by_name = {r["animal_name"]: r for r in fixed}  # Both frog rows share a name; none is fixed.
for (name, column), value in fixes.items():
    by_name[name][column] = value
print("profiles before / after the corrections:", n_profiles(rows), "/", n_profiles(fixed))
for (name, column), value in fixes.items():
    one = copy.deepcopy(rows)
    target = next(r for r in one if r["animal_name"] == name)
    target[column] = value
    vector = tuple(target[a] for a in attributes)
    twins = [r["animal_name"] for r in one if r is not target and
             tuple(r[a] for a in attributes) == vector]
    print(f"  {name}.{column}={value}: {n_profiles(one)} profiles, now identical to {twins[:3]}")

# 5. The SFT model's 200 dev games: rebuild each game's survivors from the answers it got.
profiles = {p["profile_id"]: p for p in audit["profiles"]}
display = {pid: p["display_name"] for pid, p in profiles.items()}
error_profiles = {pid for pid, p in profiles.items() if set(p["member_names"]) & ERROR_ROWS}
print("profiles that contain a high-confidence error:",
      sorted(display[pid] for pid in error_profiles))
dev = {g["game_id"]: g for g in manifests["games"]
       if g["split"] == "dev" and g["candidate_count"] == 16}
replay = json.loads(REPLAY.read_text())
assert replay["provenance"]["manifests_sha256"] == RECORDED_MANIFESTS_SHA256
assert len(replay["games"]) == len(dev) == 200


def holds(predicate: dict, pid: str, table: dict | None = None) -> bool:
    """Whether the predicate is true of a profile, in the game's table or in another one."""
    value = (table or {}).get(pid, profiles[pid]["attributes"])[predicate["attribute"]]
    expected = 1 if predicate["value"] is True else predicate["value"]
    return (value == expected) ^ predicate["negated"]


# The profile values with the step-4 corrections applied. A profile whose member rows would no
# longer agree (it would split) keeps its game values; the analysis below does not need those.
# Row IDs come from the pipeline's rows, which are in the same order as the raw file.
position = {row.row_id: i for i, row in enumerate(pipeline_rows)}
assert all(pipeline_rows[i].name == fixed[i]["animal_name"] for i in position.values())
corrected: dict[str, dict] = {}
for pid, p in profiles.items():
    member_vectors = {tuple(fixed[position[r]][a] for a in attributes) for r in p["member_row_ids"]}
    if len(member_vectors) == 1:
        corrected[pid] = dict(zip(attributes, member_vectors.pop()))


outcomes: Counter = Counter()
by_error_target: dict[bool, Counter] = {True: Counter(), False: Counter()}
wrong_guesses: Counter = Counter()
for game_id, record in replay["games"].items():
    game = dev[game_id]
    target = game["target_profile_id"]
    survivors = set(game["roster_profile_ids"])
    for parse, feedback in zip(record["parses"], record["feedback"]):
        action = parse["action"]
        if action and action["predicate"] and feedback in ("yes", "no"):
            survivors = {p for p in survivors if holds(action["predicate"], p) == (feedback == "yes")}
        if action and action["guess_id"] and feedback == "incorrect":
            guessed = [p for p in game["roster_profile_ids"] if display[p] == action["guess_id"]]
            assert len(guessed) == 1
            wrong_guesses[(guessed[0] in survivors, len(survivors))] += 1
        assert target in survivors, f"{game_id}: the target was ruled out"
    outcomes[record["end_reason"]] += 1
    by_error_target[target in error_profiles][record["end_reason"]] += 1
print("outcomes:", dict(outcomes))
print("target has an error:", dict(by_error_target[True]))
print("target has no error:", dict(by_error_target[False]))
print("wrong guesses as (guess still possible, survivors at the guess):", dict(wrong_guesses))

# 6. The lost games one by one: which attributes still separate the target from the other
#    survivors at the guess.
for game_id, record in replay["games"].items():
    if record["end_reason"] != "wrong_guess":
        continue
    game = dev[game_id]
    target = game["target_profile_id"]
    survivors = set(game["roster_profile_ids"])
    for parse, feedback in zip(record["parses"], record["feedback"]):
        action = parse["action"]
        if action and action["predicate"] and feedback in ("yes", "no"):
            survivors = {p for p in survivors if holds(action["predicate"], p) == (feedback == "yes")}
    separating = {
        display[p]: [a for a in attributes if profiles[p]["attributes"][a] != profiles[target]["attributes"][a]]
        for p in sorted(survivors - {target})
    }
    # The same questions, answered from the corrected values: who would still be possible?
    asked = [p["action"]["predicate"] for p, f in zip(record["parses"], record["feedback"])
             if p["action"] and p["action"]["predicate"] and f in ("yes", "no")]
    survivors_if_corrected = {
        c for c in game["roster_profile_ids"]
        if all(holds(q, c, corrected) == holds(q, target, corrected) for q in asked)
    }
    print(f"  {game_id}: target {display[target]}, guessed {record['parses'][-1]['action']['guess_id']}, "
          f"other survivors and what separates them: {separating}; "
          f"survivors if corrected: {sorted(display[c] for c in survivors_if_corrected)}")

# 7. How many of the 200 games ask about each attribute, for the SFT model and for the greedy
#    controller it was fine-tuned on.
for label, path in [("SFT model", REPLAY), ("greedy", REPLAY.with_name("greedy-dev-c16.json"))]:
    games_asking: Counter = Counter()
    for record in json.loads(path.read_text())["games"].values():
        games_asking.update({p["action"]["predicate"]["attribute"] for p in record["parses"]
                             if p["action"] and p["action"]["predicate"]})
    print(f"{label}: games that ask each attribute: {dict(sorted(games_asking.items()))}")
```

**Output** (abridged; the counts quoted in this report come from it):

```
raw zoo.data sha256: cddc71c26ab9bc82795b8f4ff114cade41885d92720c6af29ffb69bcf73f0315
rebuilt manifests match the recorded digest: 332ad25d
rows: 101 profiles: 59
mammal       n=41 milk=Counter({1: 41}) feathers=Counter({0: 41})
bird         n=20 milk=Counter({0: 20}) feathers=Counter({1: 20})
attribute vectors with more than one class: []
breathes=0 but aquatic=0: ['clam']
fins=1 but aquatic=0: []
backbone=0 but toothed=1: []
vertebrate with tail=0: ['aardvark', 'bear', 'cavy', 'frog', 'frog', 'girl', 'gorilla', 'seal', 'toad']
profiles before / after the corrections: 59 / 57
outcomes: {'correct_guess': 192, 'wrong_guess': 8}
target has an error: {'wrong_guess': 1, 'correct_guess': 19}
target has no error: {'correct_guess': 173, 'wrong_guess': 7}
wrong guesses as (guess still possible, survivors at the guess): {(True, 2): 7, (True, 3): 1}
SFT model: games that ask each attribute: {'airborne': 1, ..., 'eggs': 14, ..., 'toothed': 18, ...}
greedy: games that ask each attribute: {'airborne': 51, ..., 'eggs': 68, ..., 'toothed': 73, ...}
```
