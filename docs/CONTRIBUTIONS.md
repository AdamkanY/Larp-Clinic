# Contribution matrix

Who was how much involved in what (grading criterion 7). We decided the roles and the split of the work
ourselves; Claude was used only as a tool to lay out this overview.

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

## How we organised the work

One lead per area, who decides and answers for it in the Q&A. Work happened on branches and reached `main` through
pull requests. The rules (label, leakage, split, conventions) are written in the `CLAUDE.md` files, so everyone worked
from the same rules.

## What the git history shows

| GitHub account | Commits (with merges) | Of which AI-assisted |
|---|---|---|
| `matteo-kaufmann` (Matteo) | 148 | 111 |
| `AdamkanY` (Adam, owner of the repository) | 20 | 10 |
| `simonbse` / `Simon Seidl` (Simon) | 9 | 6 |
| `Claude` (AI agent, run by a team member) | 30 | 30 |

Counted on 2026-11-26. Dominic and Raphael have no commits under their own accounts; calls, reviews, testing and the
video leave no commits.

## Why each area sits with its person

**[team]** One or two sentences per person.
