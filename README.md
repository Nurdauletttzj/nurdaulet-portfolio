# Nurdaulet Pernebek — Data Science Portfolio

A responsive, entirely static professional portfolio website featuring **three runnable data-analysis case studies**, and two engineering projects.

## Site contents
- `index.html` — main page with bio, skills, project links, work experience and contact-section alternative.
- `projects/gapminder.html` — logistic regression classification, model comparison, metrics and supporting code.
- `projects/speech.html` — archived speech-emotion model comparison with runnable results analysis.
- `projects/football.html` — sports analytics data-quality and readiness pilot (not a completed recommender).
- `notebooks/` — runnable Jupyter notebooks for all three projects.
- `data/` — CSV datasets or accessible standalone pilot data.
- `code/` — stand-alone `.py` for Gapminder.
- `assets/` — images, CSS and responsive navigation script.

## Publish to GitHub Pages (NO login needed for viewers)
1. Sign in to https://github.com/ and create a **public** repository e.g. `data-science-portfolio`.
2. Upload **the contents of this folder**, preserving `index.html` at the repository root and all subdirectories.
3. Repository → Settings → Pages → Build and deployment → Deploy from a branch; branch `main`, folder `/ (root)`; Save.
4. Copy the published address shown on GitHub Pages, typically `https://YOUR-USERNAME.github.io/data-science-portfolio/`.
5. Open that exact address in an Incognito / Private window. Click each of the three projects and check code/data download links.
6. Submit the actual public **website URL** to Moodle, not a local file or repository zip URL.

**Homework 3 deadline update (instructor email):** website Moodle link **December 2, 2026 at 23:59**; one-minute video via Google Form **December 3, 2026 at 12:00**.

## Verify code
In the notebooks folder, place each required `.csv` alongside the notebook before executing. The Football notebook embeds data directly. Requirements: `pandas`, `numpy`, `matplotlib`, `scikit-learn`, and optionally `plotly` for Gapminder fallback.

## Integrity notes
- The speech results are taken from a recorded experiment log; the portable notebook reproduces reported model comparisons, not audio-model training.
- The football analysis is an explicitly *preliminary data audit*; price modeling and similarity ranking were **not** performed.
- The Gapminder study is historical and associative. The selected C is based on training-only CV; country-group testing is a separate diagnostic.

## Website technology
No backend, API key, account login, build system or external JS dependency. CSS uses Google Fonts with system fallback.

## Additional portfolio projects
- `projects/speech.html`: speech-emotion model comparison based on **archived model evaluation metrics**; the accompanying notebook reproduces the comparison analysis, not raw audio training.
- `projects/nurbilim.html`: independent mathematics practice prototype (live link must be independently checked).
- `projects/animal.html`: Animal Shelter database work co-developed by Nurdaulet Pernebek and Dauren (@daurenoralbek); the original shared GitHub repository is hosted by Dauren.

## Important GitHub upload tip
Unzip the downloadable ZIP, then upload the **contents** (index.html, assets/, data/, notebooks/, code/, projects/, etc.). Do not upload the ZIP as a single file and expect Pages to extract it.
