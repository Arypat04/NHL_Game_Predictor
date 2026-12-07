# Model history — the old RandomForest model, and why Elo replaced it

Line Lab's current model is an Elo rating system ([`MODELING.md`](MODELING.md)).
Before that it ran a **RandomForest-on-rolling-features** stack. This doc explains
the old model on its own terms, then puts the two side by side and shows the
measurement that settled the switch — the whole thing is a worked example of
*choosing the simpler model when it wins out of sample*.

The old code is not in the tree anymore (it would be dead weight), but it is
preserved in git. To read it:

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

## At a glance

| | **Old: RandomForest** | **New: Elo** |
|---|---|---|
| Unit of prediction | one row per game, ~75 engineered features | two team ratings (one float each) |
| What it learns from | rolling box-score averages (offense, possession, special teams) | game results (+ margin, + rest) |
| Fitting | train a calibrated RandomForest on historical games | no fit — ratings updated game-by-game in one pass |
| Model artifact | a pickled sklearn model (~MB), cached in MongoDB | none — a dict of floats, rebuilt on load |
| Cold start | load/retrain the pickle | load game logs, replay Elo (seconds) |
| Tuning | exhaustive search over windows × features × model × params | ~6 interpretable params, walk-forward tuned |
| Luck features (PDO/BABIP) | in the feature set | dropped |
| NHL out-of-sample AUC | baseline | **+0.0095** vs the RF |

The headline: a model with **two numbers per team** matched or beat a model with
**~75 features and a trained forest** — on the same held-out seasons — while
erasing the training cost and the free-tier memory/cold-start problems the RF
created.

---

## The old model in detail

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

## The new model, in one paragraph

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

1. **Show the two data shapes.** 75 engineered features per game vs. one number
   per team. That contrast is the whole story.
2. **Show `model_search.py`'s conclusion**, not just its code: "we searched
   hundreds of configs and the honest answer was *lean RF, and even that barely
   beats simple*." That's what justified trying Elo.
3. **Show the result**, then the operational win. Lead with "+0.0095 AUC, and it
   deleted the entire training/caching stack."
4. **Land the general lesson:** engineered features that *feel* informative
   (PDO, pitcher form, goalies) were largely redundant with a results-based team
   rating. Measure out of sample; prefer the model you can read.
