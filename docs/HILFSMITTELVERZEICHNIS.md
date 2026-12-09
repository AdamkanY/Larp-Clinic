# Hilfsmittelverzeichnis (list of aids)

The aids we used, as referred to in the declaration of authorship (`docs/II.A.07_Eigenständigkeitserklärung.pdf`).
How the AI was used in detail is in `docs/AI_USE.md`.

| Aid | Used for | Where in the project |
|---|---|---|
| **AI** | | |
| Claude Code with Claude Sonnet 5.5 (Anthropic) | Writing and changing code, tests and documentation: the app pages (2026-11-03 to 2026-11-05), the review of the numbers (2026-11-23), the docstrings and comments (2026-11-26) | `app/`, `src/`, `tests/`, `data/`, README, `CLAUDE.md` files |
| Claude Code with Claude Opus 5.5 (Anthropic) | Writing and changing code, models and documentation: data and model (2026-11-03 to 2026-11-05), grading readiness (2026-11-10), course alignment, SQL database and tilt check (2026-11-23), the documents for the submission (2026-12-09) | `src/`, `models/`, `app/`, `tests/`, `docs/`, README |
| Claude Code with Claude Fable 5.2 (Anthropic) | Making the code simpler (2026-11-23, same behaviour); checking all texts against each other and correcting them (2026-12-09) | `src/`, `app/`, `tests/`, `tools/`; README, `docs/`, `CLAUDE.md` files |
| Claude chat (claude.ai) with Claude Opus 5.5 (Anthropic) | Explaining concepts (Git, APIs, leakage, calibration), planning, reviewing the project against the grading scheme, laying out the contribution matrix as an overview | No code of its own; `docs/CONTRIBUTIONS.md` (layout of the overview) |
| **Data** | | |
| ClinicalTrials.gov API v2 (U.S. National Library of Medicine), https://clinicaltrials.gov/data-api/api | All trial data: training data and the live search. Public records; the project is not endorsed by the NLM | `src/fetch_data.py`, `src/api_client.py`, `data/` |
| **Language and libraries** | | |
| Python 3.12 | The programming language of the whole project | all `.py` files |
| pandas, NumPy, PyArrow | Loading, cleaning and saving the data | `src/`, `app/` |
| scikit-learn, joblib | Training, evaluating and saving the models | `src/train.py`, `src/evaluate.py`, `src/horse_race.py`, `models/` |
| Streamlit | The web app | `app/` |
| Plotly, Matplotlib | Charts | `src/viz.py`, `app/pages/`, `notebooks/` |
| requests | Calls to the ClinicalTrials.gov API | `src/fetch_data.py`, `src/api_client.py` |
| SQLite (part of Python) | The database of the Explore page | `src/database.py`, `app/pages/3_Explore_Data.py` |
| pytest | Tests | `tests/` |
| **Tools** | | |
| Git, GitHub, GitHub Desktop | Version control, branches and pull requests | the whole repository |
| Visual Studio Code | Editor | the whole repository |
| Streamlit Community Cloud | Hosting the app | the deployed app |
| **Fonts** | | |
| Bricolage Grotesque and IBM Plex Sans (SIL Open Font License), from Google Fonts | Headings and body text of the app | `app/static/fonts/`, `app/style.css`, `.streamlit/config.toml` |
| **Literature** | | |
| Williams et al. (2015), Elkin & Zhu (2021), Kavalci & Hartshorn (2023), Kaushik (2026) | Background, the numbers we compare with, prior work | README, "The problem" [1]-[4] |
| **Course material** | | |
| Slides and exercises of the Computer Science and the Data Science Fundamentals courses | Methods (time-ordered cross-validation, horse race, SQL, docstring format) | `src/train.py`, `src/horse_race.py`, `src/database.py`, every function's docstring |
