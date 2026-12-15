# The web game

A public page where a player plays one Twenty Questions game against an opponent: our SFT
model or the greedy algorithm. Both sides play the same 16 animals with the same hidden
animal. At the end, the page compares the two games move by move, with how much
information each question gained.

The opponents never play live. Each opponent's games were recorded once on all 200 dev
games (a "replay"), and the server replays them. So the site needs no GPU and no model, and
it costs almost nothing to run.

What is where:

- `src/web_game/`: the server (`app.py`) and the game logic it uses.
- `webapp/static/`: the page (HTML, CSS, JavaScript and images).
- `webapp/data/dev_c16_pool.json`: the 200 dev games, made by `scripts/build_web_data.py`.
- `configs/web_game.json`: the site settings (difficulty switches, opponents, labels).
- `results/web-replays/`: the opponents' replays.

Sections:

1. Making a model's replay on Colab
2. Cloud Run: one-time setup, then deploying
3. Switching or adding a model
4. Taking the site down
5. Running the site on your own machine

## 1. Making a model's replay on Colab

The greedy algorithm's replay is made on your own machine by
`scripts/build_web_data.py`. A model's replay needs a GPU, so it is made on Colab by
`notebooks/08_web_replays.ipynb` and then checked on your own machine.

The notebook fetches the project's code from GitHub at the commit in its setup cell
(`GIT_REF`). That commit must be pushed before you start.

1. **Open the notebook.** In Colab: File → Open notebook → GitHub. Enter the repository,
   choose the branch `feat/web-game` and open `notebooks/08_web_replays.ipynb`.
2. **Choose a GPU.** Runtime → Change runtime type → T4 GPU → Save.
3. **Run it.** Runtime → Run all. Allow Google Drive access when asked: the notebook
   reads the SFT adapter from `MyDrive/egrpo-shared/` and saves its result there.
4. **If it stops with "Packages changed. Restart the runtime"**, do that (Runtime →
   Restart session), then Run all again. If you pushed new code since your last run,
   restart the session first as well, because Colab otherwise keeps the old code loaded.
5. **Wait about 15 minutes** for the "Play" cell. The next cell prints a first look at the
   numbers: E3 recorded 124 wins and a mean M of 8.73 on the first 128 games.
6. **Download the zip.** The last cell prints its path in
   `MyDrive/egrpo-shared/web-replays/` (named `web-replay-<opponent>-<time>.zip`).
   Download it from Google Drive.
7. **Convert and check it on your own machine**, from the repository root:

   ```sh
   uv run --locked --extra cpu python scripts/convert_model_replay.py \
       --zip <path to the downloaded zip> --opponent-id sft-3440aa4 \
       --out results/web-replays/sft-3440aa4-dev-c16.json
   ```

   It re-plays every game and compares the first 128 games with E3's numbers (124 wins,
   mean M 8.73, 44 repeated questions in 13 games, 5 games of 20 moves). It must end with
   "E3 check passed". If it prints "E3 check failed", nothing is written: keep the zip and
   look at the differences before going further.
8. **Add the opponent** to `configs/web_game.json` (section 3), commit the replay file and
   the config, and deploy (section 2).

**For a future model**, change `ADAPTER` and `OPPONENT_ID` in the notebook's "Inputs and
paths" cell. Two things are not built yet:

- The converter's check compares with E3's numbers, which exist only for the SFT adapter.
  A new model needs its own reference numbers, or a decision to skip the check.
- A GRPO adapter is trained on top of the merged SFT model, so loading it needs the SFT
  merge step first. The notebook loads one adapter only.
