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

## Who did what, and why

One owner per area, chosen by what each of us could do and explain best. The lead decides and answers for the area;
the others support with a clear smaller part. Every chapter in the video is spoken by its lead.

### Adam Kanouni

*Lead: ML model. Support: problem, API, code, video.*

The model is where the data has to prove something: choosing gradient boosting, tuning and calibrating it, and testing
it on trials it had never seen. Supporting the API and data work on the side meant knowing exactly what went into the
model before trusting what came out. Supporting the problem came from closer to home: his sister studies biology.

### Simon Seidl

*Lead: problem & idea, API & data. Support: ML model, video.*

The idea came from Simon. A prediction is only as good as the question and the table behind it. That is why the
problem and the data belong together: who the tool is for, which trials count, why we stop at 2019, and which fields
would leak the answer. Supporting the model followed naturally, since that is where every filter has to hold up.

### Dominic Haibach

*Lead: code & documentation (with Claude Code). Support: visualisations, video.*

Code and documentation went to me because I had the most practice working with Claude Code. The goal was a
repository a stranger can read: a docstring in every function, a README that explains the decisions, and written rules
so every member and every AI session worked from the same conventions. Supporting the visualisations came from
my time in investment banking, where a chart has to convince at a glance.

### Matteo Kaufmann

*Lead: visualisations, code & documentation. Support: interactivity, video.*

Charts are where the data becomes an argument, so the visualisations needed one owner: the heatmap, the
distributions and the calibration plot have to be honest and readable at a glance. Sharing the code lead came from
running most of the AI-assisted sessions, which made me the one who knew where generated code needed checking.

### Raphael Schmid

*Lead: interactivity, video. Support: problem & idea.*

I took the lead on interactivity because I enjoy translating complex analytical concepts into intuitive, user-friendly
applications with practical value. Leading the video production allowed me to combine my strengths in structured
communication and storytelling to present our solution in a compelling and accessible way.

## How we organised the work

Every area has a lead who decides and answers for it in the Q&A (code and documentation has two). Work happened on branches and reached `main` through
pull requests. The rules (label, leakage, split, conventions) are written in the `CLAUDE.md` files, so everyone worked
from the same rules.
