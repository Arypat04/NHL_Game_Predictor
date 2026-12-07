# Model history — three eras of the predictor, and why it ended at Elo

Line Lab's current model is an Elo rating system ([`MODELING.md`](MODELING.md)).
It got there in three steps, each simpler than the last:

| Era | Model | Features | Persistence | Where to read it |
|---|---|---|---|---|
| **1 — first Python version** | RF + GradientBoosting + XGBoost ensemble (0.2/0.4/0.4) | ~75 rolling box-score + rest/categorical | local `models.pkl` (joblib) | [`history/predictor.py`](history/predictor.py), [`history/train_and_evaluate.py`](history/train_and_evaluate.py) |
| **2 — the RandomForest stack** | single calibrated RandomForest | ~75 rolling, search-tuned (+ MLB pitchers) | pickle cached in MongoDB | git `b5e35d0^` (see below) |
| **3 — now** | Elo ratings (no ML) | two team ratings + margin + rest | none — rebuilt on load | [`../backend/elo.py`](../backend/elo.py) |

The arc is the point: it started as a three-model ensemble on ~75 engineered
features, got pared to a single RandomForest, and finally to **two numbers per
team** — and the simplest version is the one that wins out of sample. This doc
walks each era and shows the measurement that settled the final switch.

**Snapshots you can open:** Era 1's two files are preserved verbatim in
[`history/`](history/) (with a provenance banner — they are not live code). Era
2 lives only in git; to read it:

```bash
git show b5e35d0^:backend/nhl_matchup.py          # NHL feature builder
git show b5e35d0^:backend/mlb_matchup.py          # MLB feature builder (+ pitchers)
git show b5e35d0^:backend/model_search.py         # the hyperparameter/feature search
git show b5e35d0^:backend/nhl_train_and_evaluate.py
git checkout b5e35d0^ -- backend/                 # or check the whole thing out
```

`b5e35d0` is the commit *"Replace RandomForest models with Elo ratings"*, so
`b5e35d0^` (its parent) is the last commit where the RF model was live.

---

## Iteration 1 — the first Python version (a three-model ensemble)

This is the moment the project left the notebook: the first commit (`ee8b675`,
*"initial commit"*, 2026-03-18), whose `train_and_evaluate.py` opens with the
line **"Replaces Prediction.ipynb."** Both files are in
[`history/`](history/) so you can show them directly.

It was **NHL-only** and console-first (`predict_games("today")` printed a table) —
no MLB, no FastAPI wiring, no de-vig, no market edges yet.

### The model — a weighted three-model ensemble
```python
# three calibrated classifiers, blended by fixed weights
RandomForestClassifier(n_estimators=726, max_depth=8, ...)       # weight 0.2
GradientBoostingClassifier(n_estimators=331, learning_rate=0.013, ...)  # weight 0.4
XGBClassifier(n_estimators=177, learning_rate=0.031, ...)        # weight 0.4
ENSEMBLE_WEIGHTS = {"rf": 0.2, "gb": 0.4, "xgb": 0.4}
```
Each was wrapped in `CalibratedClassifierCV(cv=3, method="sigmoid")` and their
probabilities were summed by weight — calibration was there from day one, because
the goal was always a trustworthy *probability*, not just a pick.

### Features — ~75, hand-built
23 rolling box-score stats (offense, possession `CF%`/`FF%`, special teams,
faceoffs, luck `PDO`) over **3/5/10**-game windows, plus categorical encodings
(`Team_code`, `Opponent_code`, `Arena_code`, `Day_code`, `OT_code`) and
hand-built rest flags (`days_rest`, `back_to_back`, `well_rested`). The
leakage-safe `rolling(window, closed="left")` trick that every later version kept
is already here.

### Persistence — a local pickle
Trained models were saved to a local **`models.pkl`** with `joblib`, guarded by a
"retrain only if the training CSV is newer than the pickle" check (`_should_retrain`).
This is the direct ancestor of Era 2's problem: once deployed to Render's
ephemeral disk, that same pickle had to be pushed into MongoDB to survive a
spin-down — the model cache that Elo eventually deleted entirely.

### Evaluation
A single temporal split at `2024-06-30`, printing per-model and ensemble
precision / accuracy / AUC / Brier, a **calibration curve** (predicted vs actual
win rate per bucket), per-team accuracy, and feature importance grouped by rolling
window. The disciplined-evaluation instinct is visible from the start; Era 2
formalized it into full walk-forward CV (`model_search.py`).

> **What changed into Era 2:** the three-model ensemble was pared to a *single*
> calibrated RandomForest (the search found GB/XGB didn't justify their cost),
> MLB and starting-pitcher features were added, windows moved to 5/10/20, and the
> local pickle became a MongoDB-cached one. Same shape (~75 features, trained
> forest, calibrated) — leaner.

---

## Iteration 2 — the RandomForest stack (in detail)

### 1. Data shape — one row per game

Both sports reshaped per-team game logs into a **one-row-per-game matchup matrix**:

```
target   = home_win  (1 if the home team won)
features = home-team features  +  away-team features  +  context
```

The build (`build_matchup`) took each team's game log, computed rolling features,
then self-joined the home side to the away side on `(Date, home, away)`.

### 2. Features — rolling box-score averages

For each team it computed trailing means over several **windows**, with
`rolling(window, closed="left")` so a game's own stats never leaked into its own
features:

**NHL** — 12 stats × 3 windows (5/10/20 games), for both teams, + context:

```python
TEAM_ROLL_COLS = ["GF", "GA", "SOG", "SOG_OPP", "CF%", "FF%", "PDO", "oZS%",
                  "PPG", "PPO", "PIM", "FO%"]
TEAM_WINDOWS   = [5, 10, 20]
CONTEXT_COLS   = ["dow", "home_rest", "away_rest"]
```

That is 12 × 3 × 2 = 72 team features + 3 context ≈ **75 features per game** —
offense (GF/GA/SOG), possession (Corsi `CF%`, Fenwick `FF%`), luck (`PDO`), zone
starts (`oZS%`), special teams (`PPG`/`PPO`/`PIM`), and faceoffs (`FO%`).

**MLB** — team *offense* over longer windows (10/20/40, since baseball team stats
stabilize slowly) **plus the actual starting pitchers' rolling form**:

```python
TEAM_ROLL_COLS = ["RD", "R", "OBP", "SLG", "BABIP", "HR"]   # offense only
TEAM_WINDOWS   = [10, 20, 40]
# + home/away starting-pitcher features (ERA/WHIP/K9/… over the SP's recent starts)
```

The starting-pitcher features were the reason for the (now-deleted)
`mlb_pitchers.py` module — it collected per-pitcher game logs, cached them per
season, and pivoted each game's two probable starters into features.

### 3. The model — a calibrated RandomForest

Despite the name "ensemble", the deployed NHL model was a **single, lean,
probability-calibrated RandomForest**:

```python
ENSEMBLE_WEIGHTS = {"rf": 1.0}

RandomForestClassifier(n_estimators=200, max_depth=7, min_samples_leaf=15,
                       n_jobs=-1, random_state=42)
# wrapped in CalibratedClassifierCV(cv=3, method="sigmoid")
```

Calibration matters here: raw RF probabilities are over-confident, and the whole
point of the product is a **trustworthy probability** to compare against the
market, not just a win/lose call.

### 4. How the config was chosen — `model_search.py`

The feature sets, windows, model family, and hyperparameters weren't guessed —
they came from an exhaustive/random search scored by **season walk-forward
cross-validation** (train on all prior seasons, test on each held-out season,
average):

- Model zoo: logistic regression, RandomForest, ExtraTrees, GradientBoosting,
  HistGradientBoosting, and (dev-only) XGBoost.
- Feature sets from minimal (5 stats) to rich (23 stats); windows from
  `[3,5,10]` to `[10,20,40]`.

Two findings drove the final shape, and both are worth showing:

1. **Bagged trees beat boosting here**, and richer feature sets did *not* help —
   every strong config sat inside the ~0.017 season-to-season noise band. So the
   search *deliberately* landed on a lean RF with a modest feature set, because
   adding complexity bought nothing real.
2. Multi-season CV was used on purpose: tuning on one or two seasons overfits
   their noise, which is exactly how a "better" config scores *worse* live.

That second point is the same discipline the Elo model is tuned with today — it
is the lesson the old model taught.

### 5. Deployment pain (the part Elo deleted)

Because Render's free tier has an **ephemeral filesystem**, a trained pickle
didn't survive a spin-down. The workaround was to **pickle the model into
MongoDB** (`save_model`/`load_model`) and restore it on cold start. That added a
model cache, a size budget, and a cold-start restore path — all of which existed
only to carry a trained artifact across restarts.

---

## Iteration 3 — Elo (now), in one paragraph

Elo gives every team a single rating (start 1500). Before a game, the home win
probability is a logistic function of the rating gap plus a home-ice bump; after
a game, both ratings move toward the result, scaled by margin of victory (and, in
the NHL, adjusted for rest). There is no training, no feature matrix, and no saved
model — the ratings are rebuilt in one cheap pass over completed games, *as of*
each prediction date. Full math, parameters, and the research survey are in
[`MODELING.md`](MODELING.md).

---

## Why we switched

### The measurement

On the same held-out seasons, a plain Elo **matched or beat** the RandomForest
stack — NHL AUC improved by about **+0.0095** — with none of the training cost.
That's the entire case: the simpler model was not a compromise, it was *better*
out of sample.

### Why that isn't surprising

- **The forest's best features were team strength, which Elo *is*.** Possession
  and goal-differential rolling averages are proxies for "how good is this team" —
  Elo estimates that directly from results, and updates it every game.
- **Noisy box-score features invite overfitting.** 75 features on ~1–2k games per
  season is a lot of room to fit noise; the search kept having to *fight* that.
  Elo has ~6 parameters and nothing to overfit.
- **Luck features leaked noise.** `PDO` (NHL) and `BABIP` (MLB) are shooting/BABIP
  luck that regresses to the mean — predictive of the *past*, not the future.
  They were in the RF feature set; Elo drops them entirely.
- **Position signals were redundant for *who wins*.** The MLB starting-pitcher
  features (and a later NHL goalie experiment) added real-looking signal but no
  out-of-sample lift, because a results-based team rating already prices in how
  well the team's goalies/pitchers actually played. (See the scorecard in
  [`MODELING.md`](MODELING.md).)

### What it bought operationally

No training step, no pickled artifact, no MongoDB model cache, no 512 MB memory
pressure, and a cold start that is just a quick data load. The engine is small
enough to read top to bottom (`backend/elo.py`), which is the other reason it's
easier to trust.

---

## Talking points (for walking someone through it)

1. **Open with the arc.** Three eras, each simpler: three-model ensemble →
   single RandomForest → Elo. Complexity went *down*, accuracy didn't.
2. **Show Era 1 ([`history/predictor.py`](history/predictor.py)).** "This is the
   day it left the notebook" — a 3-model ensemble on ~75 features saved to a local
   pickle. Point out calibration and the leakage-safe rolling were there from day
   one.
3. **Show the two data shapes.** ~75 engineered features per game vs. one number
   per team. That contrast is the whole story.
4. **Show `model_search.py`'s conclusion**, not just its code: "we searched
   hundreds of configs and the honest answer was *lean RF, and even that barely
   beats simple*." That's what justified trying Elo.
5. **Show the result**, then the operational win. Lead with "+0.0095 AUC, and it
   deleted the entire training/caching stack" (the pickle that started as a local
   file in Era 1 and became a MongoDB cache in Era 2).
6. **Land the general lesson:** engineered features that *feel* informative
   (PDO, pitcher form, goalies) were largely redundant with a results-based team
   rating. Measure out of sample; prefer the model you can read.
