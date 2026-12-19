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
- `scripts/stage_webapp.py` and `webapp/Dockerfile`: the container Cloud Run runs.

Sections:

1. Making a model's replay on Colab
2. Cloud Run: one-time setup, then deploying (2b)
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
   choose the branch `main` and open `notebooks/08_web_replays.ipynb`.
2. **Choose a GPU.** Runtime → Change runtime type → T4 GPU → Save.
3. **Run it.** Runtime → Run all. Allow Google Drive access when asked: the notebook
   reads the SFT adapter from `MyDrive/egrpo-shared/` and saves its result there. To set up
   that folder, see `docs/REPRODUCING.md`, section 4.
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

   Run it on a T4, as E3 was. Another GPU type computes float16 slightly differently, which
   can flip the model's choice where two questions are nearly tied, and then the check
   fails. To publish such a run anyway, add `--accept-e3-differences "<reason>"`: the
   replay's provenance then records the check's result, each differing number and the
   reason. The SFT replay on the site was made this way (an A100 run; see its `e3_check`).
8. **Add the opponent** to `configs/web_game.json` (section 3), commit the replay file and
   the config, and deploy (section 2).

**For a future model**, change `ADAPTER` and `OPPONENT_ID` in the notebook's "Inputs and
paths" cell. Two things are not built yet:

- The converter's check compares with E3's numbers, which exist only for the SFT adapter.
  A new model needs its own reference numbers, or a decision to skip the check.
- A GRPO adapter is trained on top of the merged SFT model, so loading it needs the SFT
  merge step first. The notebook loads one adapter only.

## 2. Cloud Run: one-time setup

Cloud Run runs the site as a container and starts it only when someone visits, so an idle
site costs nothing. You need a Google account with billing turned on. Every command below
runs from the repository root, in PowerShell or a terminal.

1. **Install the Google Cloud CLI** from cloud.google.com/sdk, then open a new terminal.
2. **Sign in:**

   ```sh
   gcloud auth login
   ```

3. **Create or choose a project.** Make one with `gcloud projects create <project-id>` (or
   in the console), then make it the default:

   ```sh
   gcloud config set project <project-id>
   ```

4. **Link billing.** In the console: Billing → Link a billing account.
5. **Turn on the three services** the deploy uses:

   ```sh
   gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
   ```

6. **Pick a region** close to your visitors, for example `us-central1` or `europe-west1`:

   ```sh
   gcloud config set run/region <region>
   ```

7. **Create a budget.** In the console: Billing → Budgets & alerts → Create budget. Set the
   amount to USD 10, with alerts at 50%, 90% and 100%. An alert only emails you, often
   hours after the spending, and it stops nothing. The instance cap in the deploy command
   (one instance at most) limits the computing time, but not the whole bill: Cloud Run also
   charges for each request and for the data it sends out. A script that downloads the
   page's pictures over and over could cost far more than USD 10 in a day. While the link
   is public, look at the Billing page once a day, and take the site down (section 4) if
   the cost jumps.

## 2b. Deploying

1. **Stage the site.** This copies only what the server needs into `build/webapp`
   (git-ignored): the game code, the page, the game pool, the settings and each listed
   opponent's replay. Add `--site-url <URL>` once you know the site's address (step 4).

   ```sh
   uv run --locked --extra cpu python scripts/stage_webapp.py --out build/webapp
   ```

2. **Deploy.** Cloud Build builds the container from `build/webapp/Dockerfile`, and Cloud
   Run serves it. The first time, it asks to create an Artifact Registry repository: answer
   yes. It takes a few minutes.

   ```sh
   gcloud run deploy twenty-questions --source build/webapp --allow-unauthenticated --min-instances 0 --max-instances 1 --cpu 1 --memory 512Mi
   ```

3. **Check it.** Open the printed `https://…run.app` URL. Open `<URL>/api/opponents`
   (it lists the opponents), then play one game on a laptop and one on a phone.
4. **First deploy only: make the link preview work.** Link previews (LinkedIn's among
   them) need the picture's full address, which is known only now. Stage again with the
   URL, then deploy again (step 2):

   ```sh
   uv run --locked --extra cpu python scripts/stage_webapp.py --out build/webapp --site-url <URL>
   ```

   From now on, always stage with `--site-url <URL>`.
5. **Check the preview card.** Paste the URL into LinkedIn's Post Inspector
   (linkedin.com/post-inspector). It also refreshes LinkedIn's saved copy of the card.

## 3. Switching or adding a model

1. **Make its replay** (section 1).
2. **Add it to `opponents`** in `configs/web_game.json`. The first entry is the landing
   page's default choice, so put the model at the top. For the SFT model:

   ```json
   {
     "id": "sft-3440aa4",
     "label": "Our trained model",
     "short_name": "the model",
     "description": "Qwen2.5-1.5B, fine-tuned (SFT) on the greedy algorithm's games.",
     "replay": "results/web-replays/sft-3440aa4-dev-c16.json"
   }
   ```

   The `id` must match the replay file's own opponent ID; the server refuses to start
   otherwise. To remove an opponent, delete its entry.
3. **Commit, then deploy** (section 2b, steps 1 and 2). The site restarts. A player who
   was in the middle of a game against a removed opponent is sent back to the landing page.

## 4. Taking the site down

- **Delete it** (the page stops working at once):

  ```sh
  gcloud run services delete twenty-questions
  ```

  The built container images stay in Artifact Registry and cost a little storage. This
  repository holds every image that `gcloud run deploy --source` built in this project and
  region, for any service: delete it only if this site is the only one you deployed that
  way.

  ```sh
  gcloud artifacts repositories delete cloud-run-source-deploy --location <region>
  ```

- **Or keep it, but make it private** (visitors get "403 Forbidden"):

  ```sh
  gcloud run services remove-iam-policy-binding twenty-questions --member=allUsers --role=roles/run.invoker
  ```

The site keeps no player data. Cloud Logging, however, keeps Cloud Run's request logs,
including visitors' IP addresses, for 30 days by default.

## 5. Running the site on your own machine

From the repository root:

```sh
uv run --locked --extra cpu uvicorn --factory web_game.app:app_from_env --app-dir src
```

Then open http://localhost:8000. The server reads the files in the repository directly, so
a change to the page shows after a browser refresh; a change to the Python code or the
settings needs a restart (Ctrl+C, then the same command).
