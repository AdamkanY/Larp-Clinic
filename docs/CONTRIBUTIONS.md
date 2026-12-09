# Contribution matrix

Who was how much involved in what, how we organised the work and why (grading criterion 7).

![Who did what](contribution_matrix.jpg)

| Area | Adam Kanouni | Simon Seidl | Dominic Haibach | Matteo Kaufmann | Raphael Schmid |
|---|---|---|---|---|---|
| Problem & idea (what we solve, for whom) | Support | **Lead** | | | Support |
| API & data (ClinicalTrials.gov, live + training) | Support | **Lead** | | | |
| Visualisations (heatmap, distributions, calibration) | | | Support | **Lead** | |
| Interactivity (multipage app, search, what-if, game) | | | | Support | **Lead** |
| ML model (gradient boosting, calibration) | **Lead** | Support | | | |
| Code & documentation (docstrings, comments, README), with Claude Code | Support | | **Lead** | **Lead** | |
| Teamwork (planning, calls, decisions) | Shared | Shared | Shared | Shared | Shared |
| Video (script, recording, editing) | Support | Support | Support | Support | **Lead** |

**Lead:** owns the area, did or directed most of the work. **Support:** a clear smaller part, reviews, tests.
**Shared:** all five equally. An empty cell means not involved.

## How we organised the work, and why

- **Two strands in parallel.** Our tutor advised starting the data and a simple model while building the app on the
  live API. A data-and-model strand and an app strand met at one interface: `build_features` and `src/predict.py`.
  Neither strand had to wait for the other.
- **One lead per area.** The lead decides and answers for the area in the Q&A, so nothing falls between two people.
- **Branches and pull requests.** Work happened on branches named after the area and reached `main` through pull
  requests.
- **Written rules.** The `CLAUDE.md` files hold the decisions (label, leakage rules, split, conventions), so every
  member and every AI session worked from the same rules.

## What the git history shows

| GitHub account | Commits (with merges) | Of which AI-assisted |
|---|---|---|
| `matteo-kaufmann` (Matteo) | 148 | 111 |
| `AdamkanY` (Adam, owner of the repository) | 20 | 10 |
| `simonbse` / `Simon Seidl` (Simon) | 9 | 6 |
| `Claude` (AI agent, run by a team member) | 30 | 30 |

Counted on 2026-11-26 over all branches. Dominic and Raphael have no commits under their own accounts. Calls,
reviews, testing and the video leave no commits, and an AI session commits for the person who ran it, so git does not
show everything.

## Why each area sits with its person

### Adam Kanouni

The model is the part where wrong choices stay invisible in the app: a leaking feature or a random split would only
show up as numbers that look too good. It needed one owner who keeps the rules in one place and decides what counts as
a better model, so training, tuning and calibration sit with Adam.

### Simon Seidl

Everything starts from the data. The download, the label and the 2008-2019 window decide what the model can learn, so
they needed one owner. Simon also took the questions that sit between the data and the evaluation: the time-ordered
cross-validation, the model race and the SQL database of the Explore page.

### Dominic Haibach

A model is only useful if people can see how far to trust it. Testing on the later years, the metrics, the calibration
and the per-trial explanations are kept apart from training, so the person who checks the model is not the one who
built it.

### Matteo Kaufmann

The app is where all parts meet and where users judge the project. The live search, the design checker and the model
page need one view of wording, look and what a number means, so that the app never claims more than the model can.

### Raphael Schmid

Charts, the game and the video are how people understand the model without reading code, and the grading looks at
them as parts of their own. One owner keeps them in one visual language and tells one story from the idea to the demo.
