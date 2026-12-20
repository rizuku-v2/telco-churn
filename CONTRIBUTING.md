# Contributing

Solo portfolio project, so the bar is simple: keep the app green and the diffs small.

## Run and test

```bash
pip install -r requirements.txt
python train.py
python -m pytest tests/ -q
streamlit run app.py
```

`python train.py` regenerates `model_churn.joblib`, the `hasil_*.csv` tables, and the `gambar/` plots. Run it before the tests whenever training code or data changes.

## Pull requests

- One topic per PR; do not mix a model change with an app rewrite.
- Check the PR template boxes: `pytest tests/ -q` green, plus a browser pass (desktop + mobile) if the UI changed.
- Do not commit raw customer data, secrets, releases, or generated artifacts beyond what the repo already tracks (`model_churn.joblib`, `hasil_*.csv`, `gambar/`, `social-preview.png`).

## Commit style

This repo uses short prefixed subjects in imperative mood, for example:

- `Feat: ...` for new user-facing behaviour
- `Audit: ...` for hardening, error handling, and test coverage
- `Fix: ...` for bug fixes

Keep the subject under ~70 chars; explain the why in the body when it is not obvious.

## Out of scope

Do not rename the repo, change its visibility, delete files or releases, or touch the CI workflow without the owner's approval.
