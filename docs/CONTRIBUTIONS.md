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

Every area has a lead who decides and answers for it in the Q&A (code and documentation has two). Work happened on branches and reached `main` through
pull requests. The rules (label, leakage, split, conventions) are written in the `CLAUDE.md` files, so everyone worked
from the same rules.
