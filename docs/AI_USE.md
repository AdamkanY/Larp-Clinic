# Use of AI in Trial-Radar

## 1. Tools

| Tool | Provider | Models | Used for |
|---|---|---|---|
| Claude Code (coding agent, on the laptop and in coding sessions started from claude.ai) | Anthropic | Claude Sonnet 5.5, Claude Opus 5.5, Claude Fable 5.2 | Writing and changing code, tests and documentation in this repository, running the tests, committing; setting the contribution matrix as a table (the team decided the roles itself) |
| Claude (chat on claude.ai) | Anthropic | Claude Opus 5.5 | Explaining concepts (Git, APIs, leakage, calibration) to the team, planning, reviewing the project against the grading scheme |

## 2. Who wrote the code

**We did not write the code ourselves. We handed the craft of programming to the AI.** Claude Code wrote the code, the
tests and most of the documentation. Our part was to commission the work, steer it, check it and correct it: we set
the requirements and the rules, chose between options, reviewed and tested what the AI produced, and had it corrected
where it was wrong. We are responsible for the result.

This is declared in the code itself: every source file says so in its first line ("AI use"), and every function
carries an AI note under its docstring.

A measurement per file, taken from the git history, is in the appendix. It shows a little less than 100% for a few
files. That is an effect of how git counts (early uploads through the GitHub website carry no AI tag) and not a sign
that those lines were written by hand.

## 3. What the AI was asked (prompts)

### 3.1 Standing instructions

The `CLAUDE.md` files are instructions that Claude Code reads before every task. They are our most important
prompts, because they encode the decisions the team made: the label definition, the leakage rules, the date split,
the metrics, one feature function for training and the app, the folder structure and the conventions. They are in
the repository word for word:

- `CLAUDE.md` (root): project goal, grading priorities, non-negotiables, roadmap, conventions
- `src/CLAUDE.md`, `app/CLAUDE.md`, `tests/CLAUDE.md`, `models/CLAUDE.md`, `notebooks/CLAUDE.md`,
  `data/raw/CLAUDE.md` (field list with leakage tags), `data/processed/CLAUDE.md`, `data/examples/CLAUDE.md`,
  `tools/CLAUDE.md`

The first versions were written on 2026-11-03 ("Set up folder structure and CLAUDE.md guides for agents",
"Claude.md for efficiency gains") and updated with every change, as the root `CLAUDE.md` requires.

The prompts of the first sessions (2026-11-03 to 2026-11-05), in which most of the code was written, are in the
session history of Claude Code and are not copied here. Sections 3.2 to 3.7 quote the prompts of the later sessions.

### 3.2 The session of 2026-11-10 (branch `grading-readiness`)

Matteo asked Claude (Opus 5.5, a coding session on claude.ai) to grade the project against the official grading scheme as a strict
examiner, and then: *"Du bist jetzt der Projektverantwortliche. Gehe die To Dos genau durch, und führe jeden Punkt in
Ruhe, genau und vollständig durch."* ("You are now the project lead. Go through the to-dos carefully and carry out
every point calmly, precisely and completely.") Claude then wrote, on this branch:

- the corrected deadlines (upload Thursday Dec 10, 23:59, not Dec 16) in `CLAUDE.md`
- the "Who it is for" band on the Home page and "The problem" section with cited prior work in the README
- three new charts: the two-trait heatmap (Explore), the review-budget gain curve with a slider and the score
  distributions (How the model works), with tests
- the explanation of the test-year tilt (model page, README)
- the offline fallback for the search (`src/save_examples.py`, `search_examples`) and a fix for records with a null
  phase list, which crashed `summarize`
- block comments in every app page and `src/` module (a script checked that the code itself did not change: the
  syntax tree before and after is identical)
- the "AI use" header in every source file, `tools/ai_provenance.py` and this file

All 41 tests of that time passed on the branch.

### 3.3 The session of 2026-11-23 (branch `course-alignment`)

Simon asked Claude (Opus 5.5, a coding session on claude.ai with access to his browser) to read the CS course summary on Ecoreps and
the Data Science Fundamentals (DSF) course on Canvas, compare both with our code and report without changing
anything. After the report he asked: *"kannst du die sachen einbauen?"* ("can you build these things in?").
Claude then wrote, on this branch:

- time-ordered cross-validation (`TimeSeriesSplit`, expanding window) instead of shuffled folds for tuning, the
  decision threshold and the ablations (DSF decks 10 and 16), and retrained all models with it
- `src/horse_race.py` and the tab "Which model won?": baseline, logistic regression, decision tree, random forest,
  k-nearest neighbours (CS course 6.4.4) and gradient boosting on the same folds, default vs tuned, with the fold
  spread (DSF decks 16 and 17)
- a cost slider on the model page that sets the yes/no line from the costs of the two errors (DSF deck 11) and shows
  the confusion matrix it leads to (CS course 6.4.2, DSF deck 12)
- the wording "Which single change lowers the estimate?" instead of "What would lower the risk?" (prediction, not
  cause: DSF deck 01 and the DSF project rules)
- `tests/test_model.py`, and updates to the README and the `CLAUDE.md` files

Pull request #23 was merged on 2026-11-23.

Then Simon asked about the grading criterion "API or database" and, after the explanation, for the database.
Claude wrote, on the branch `sql-database` (on top of `course-alignment`): `src/database.py` (SQLite file with the
tables `trials` and `trial_conditions`, keys and the first normal form, queries with `?` parameters), the Explore
page reading its numbers with SQL and showing the queries in an "Under the hood" box, and tests for both.

Later the same evening Simon asked whether the limitations could be changed and chose to check the test-year tilt.
Claude counted, from Simon's browser, the interventional trials per start year and status on ClinicalTrials.gov,
saved them (`data/processed/open_trials_by_year.csv`, script `src/open_trials.py`) and added the check to the model
page and the README. Result: the tilt is real but explains about half of the gap, not all of it.

### 3.4 The review of 2026-11-23 (branch `docs/stale-numbers`)

Matteo gave Claude (Claude Code, Sonnet 5.5) the official assignment slides and the course material and asked: *"Gehe jetzt das
ganze Projekt step-by-step durch. [...] Gib mir eine maximal ehrliche und auch kritische Meinung dazu"* ("Go through
the whole project step by step. Give me a maximally honest and critical opinion."), then: *"Ja, korrigieren"* ("Yes,
correct them") for the outdated numbers the review found. Claude changed, on this branch:

- "42% at 20%" instead of 43% in the team's notes for the video and the Q&A, which are not part of the submission
  (the model was retrained on 2026-11-23)
- the test count (47 at that time) and the re-measured table (now in the appendix)
- the comparison group of "riskier than X%": 95,500 trials that started 2009-2016, not all 114,600 training trials
  (risk card, bar caption, model page, docstrings in `src/predict.py`)
- `tests/test_pages.py` can be run directly again (`python tests/test_pages.py`)

All 47 tests of that time passed. No model, data or feature code changed.

### 3.5 Simpler code (2026-11-23)

Matteo asked Claude (Claude Code, Fable 5.2): *"Jetzt bitte das ganze Projekt in der Struktur durchgehen und versuchen den Code
und die Struktur generell zu vereinfachen [...]. Das Endprodukt soll dasselbe sein, aber der Code/Struktur halt
simpler"* ("Go through the whole project and simplify the code and the structure. The end product should stay the
same, but the code should be simpler"). The reason: everyone has to be able to explain their part in the Q&A, and
the code was written above the level of the course.

Claude rewrote the Python files in `src/`, `app/`, `tests/` and `tools/` in a plainer style: normal loops and
if/else instead of nested one-liners, short docstrings, no type hints, no `lru_cache` or lookup tables of
functions. What the code does did not change. How this was checked:

- old and new code were run side by side on the same inputs and compared for exact equality (for example 68,157
  feature rows, scores and explanations for 3,000 trials with all five saved models);
- the whole model pipeline (training v1 and v2, evaluation, horse race) was run with the old and the new code on
  a fifth of the data: all 16 files in `models/` came out identical;
- every page was opened in Streamlit's test runner and clicked through 19 states: everything shown is identical;
- all tests pass. `python tests/test_app.py` now also runs the database and the palette test, which it skipped
  before.

The saved models and the data were not changed.

### 3.6 Docstrings and comments in the lecturer's format (2026-11-26)

After the lecturer's feedback (via Simon's list of to-dos), Matteo asked Claude (Claude Code, Sonnet 5.5) to bring every Python
file to one format: the module docstring on line 1 (the "AI use:" citation is now its first line, because Python only
reads a docstring that comes first), a docstring on every function with a one-line summary, an `Input:` paragraph and
an `Output:` paragraph, a comment before each block, and a comment on every import saying what the library is for.
Functions inside functions stay where they are and only got docstrings. Claude added `tools/check_docstrings.py`,
which checks these rules, and changed `tools/ai_provenance.py --check` so that a Python file must start with the
citation on line 1.

Only docstrings and comments changed, no code. How this was checked: every file was compared with the version on
`main` after removing the docstrings (the syntax trees are identical), `tools/check_docstrings.py` and
`tools/ai_provenance.py --check` pass, and all five test files pass.

**Every function is marked as AI-written.** Directly under the docstring of each of the 307 functions stands the
comment `# AI use: written with Claude Code (Anthropic), see docs/AI_USE.md` (added on 2026-11-26, comments only, no
code changed).

### 3.7 The documents for the submission (2026-12-09)

Matteo asked Claude (Claude Code, Opus 5.5 and Fable 5.2) to shorten the documents in `docs/` to what the course asks
for, to put the list of aids into a table of its own (`docs/HILFSMITTELVERZEICHNIS.md`), and then: *"gehe sonst auch
überall den ganzen Text durch und aktualisiere Unklarheiten/Widersprüche"* ("go through all the text everywhere and
fix what is unclear or contradictory"). Claude compared the README, the documents in `docs/`, every `CLAUDE.md` and the
comments in the code with each other and with the repository, and corrected what no longer matched: the roadmap, the
file tables, the test count, the table of AI-assisted lines and references to files that no longer exist. The contribution
matrix itself was written by the team; Claude only set it as a table. No code, model or data changed (only comments
and the "AI use" header line); the tests and both format checks pass.

On 2026-12-11, at Matteo's request, Claude moved that table to the appendix and made section 2 say plainly that the
team did not write the code but commissioned, steered, checked and corrected it.

## 4. How we checked the AI's work

Facts from the repository:

- **Rules first.** The leakage rules, the label and the split were fixed in `CLAUDE.md` before the model code was
  written, so the AI could not choose features that leak.
- **Tests.** 50 offline tests check the feature function (leaky fields are ignored), the predictions, the chart
  helpers and every page in Streamlit's test runner. `tests/test_app.py` also checks that no colour is hard-coded
  outside `app/ui.py` and that every source file carries the AI header.
- **Pull requests.** Most work arrived on branches as pull requests before it was merged into `main`.
- **Rules fixed before results.** The promotion bar for model v2 (+0.005 test ROC-AUC) was set before v2 was trained;
  v2 missed it and was not used, even though its numbers were slightly better.
- **Checking a suggestion against the model.** SHAP was the first approach for per-trial explanations. It was tested
  and rejected because its values missed the model's own log-odds by up to 2.2 (docstring of `src/predict.py`).

The checks available before a merge were the offline tests (`pytest tests`), which include the page tests that open
every page of the app. Since 2026-11-26 there are also the docstring format check (`tools/check_docstrings.py`) and,
for rewrites, a comparison of the syntax trees before and after.

## 5. Reflection: what worked, what did not, what we changed

Written from the repository history.

**What worked**

- Speed: data pipeline, model, five app pages and tests within about three days (2026-11-03 to 2026-11-05).
- Explicit rules in `CLAUDE.md` kept the AI consistent across many sessions and several team members (one feature function,
  one colour palette, the leakage rules).
- Asking the AI for tests together with the code caught problems early (the page tests click through every page).

**What did not work**

- **Confident text that was too strong.** Several pull requests were needed only to make the app's wording honest
  ("app/honest-wording", "app/explain-honest"): the first drafts presented percentages as more exact than they are.
- **Wrong facts copied forward.** The deadline in `CLAUDE.md` said Dec 16; the course slides say the upload is due
  Dec 10. The AI repeated what it was told; nobody checked it against the slides until the review on 2026-11-10.
- **Plausible but wrong methods.** SHAP looked like the standard answer for explanations but did not match the model.
- **Many redesign rounds.** The look changed four times in two days (pull requests #11, #12, #16, #17). In hindsight
  only the last rounds paid off: they gave the single palette and Plotly template in `app/ui.py` that every page
  uses now. The earlier rounds were mostly churn: a change of look is not covered by tests, so every round had to be
  checked by eye.
- **Gaps the tests did not cover.** A record with a null phase list crashed the search card code; found only when the
  offline fallback was written.
- **Understanding lags behind the code.** The large files were written almost entirely by the AI (for example
  `app/pages/4_How_the_Model_Works.py` with 1,342 lines and `src/train.py` with 691). Each area has a lead who
  answers for its idea and its decisions (the contribution matrix says whose area is which), but the leads
  did not write these files line by line. To close the gap we wrote the Input and Output of
  every function and the AI note under every function.

**How we adapted**

- After the first sessions: the `CLAUDE.md` guides, so every new session starts from the same rules.
- Every change to `app/` or `src/` must update the folder's `CLAUDE.md` in the same commit.
- Fixed decision rules before experiments (model v2).
- Machine checks instead of trust: for the rewrites of 2026-11-23 and 2026-11-26 the old and the new code were compared
  by script (identical syntax trees) and the tests were run, instead of relying on the AI's own summary.
- Big jobs were split among several AI helpers (sub-agents) that each owned different files, and the result was
  checked with the same script.

**How we will use AI in future projects**

- Write down the rules and the facts (deadlines, grading criteria) first, and check them against the source.
- Treat every number and every claim the AI writes as a draft until someone has checked it.
- Keep a short prompt log from day one; reconstructing it at the end is hard.
- Write the simple parts ourselves and let the AI do the repetitive work (docstrings, tests, moving code around), so
  that every member can explain every part of the code in the Q&A.
- Ask for small tasks and read every change before it is merged, and let a script check it where possible. For the
  rewrite of 2026-11-23 and the docstrings of 2026-11-26 we compared the old and the new code by machine, so we knew
  that nothing but the style had changed.
- Say in the project from the start which parts are AI-written, instead of measuring it at the end.

## Appendix: lines from AI-assisted commits per file

Claude Code adds a `Co-Authored-By: Claude ...` line to every commit it makes, so git records which commits were
AI-assisted. `python tools/ai_provenance.py` turns that into the table below.

How to read it: `git blame` attributes each line to the last commit that changed it. "Lines from AI-assisted commits"
therefore means lines that the AI wrote or last changed. Commits made in the GitHub web interface (file uploads and
pull-request merges) carry no trailer, so their lines are not counted as AI-assisted even though the text came from
the AI as well. `app/style.css` and parts of `src/api_client.py` and of four app files came in through such web
uploads. The table therefore understates the AI's share: as section 2 says, the team did not write the code.

Measured on 2026-12-09 at commit ff7f376 (160 of 218 commits are AI-assisted).

| File | Lines | Lines from AI-assisted commits |
|---|---|---|
| `.streamlit/config.toml` | 44 | 100% |
| `app/Home.py` | 189 | 99% |
| `app/pages/1_Find_a_Trial.py` | 435 | 97% |
| `app/pages/2_Check_Your_Trial.py` | 490 | 90% |
| `app/pages/3_Explore_Data.py` | 370 | 100% |
| `app/pages/4_How_the_Model_Works.py` | 1342 | 97% |
| `app/pages/5_Game.py` | 357 | 100% |
| `app/risk_gauge.py` | 289 | 93% |
| `app/style.css` | 298 | 6% |
| `app/ui.py` | 349 | 100% |
| `notebooks/01_eda.ipynb` | 899 | 100% |
| `src/api_client.py` | 231 | 85% |
| `src/build_dataset.py` | 238 | 100% |
| `src/database.py` | 356 | 100% |
| `src/evaluate.py` | 629 | 100% |
| `src/features.py` | 509 | 100% |
| `src/fetch_data.py` | 229 | 100% |
| `src/game.py` | 179 | 100% |
| `src/horse_race.py` | 307 | 100% |
| `src/labels.py` | 161 | 100% |
| `src/open_trials.py` | 119 | 100% |
| `src/predict.py` | 291 | 100% |
| `src/save_examples.py` | 84 | 100% |
| `src/train.py` | 691 | 100% |
| `src/viz.py` | 634 | 100% |
| `tests/test_app.py` | 605 | 100% |
| `tests/test_features.py` | 273 | 100% |
| `tests/test_model.py` | 132 | 100% |
| `tests/test_pages.py` | 557 | 100% |
| `tests/test_predict.py` | 241 | 100% |
| `tools/ai_provenance.py` | 188 | 100% |
| `tools/check_docstrings.py` | 136 | 100% |
