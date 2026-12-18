# Regression tests

They answer one question: does a change to scritmo leave the results as they were?
Run from the repo root.

| command | what | time | needs |
|---|---|---|---|
| `pytest` | unit tests + seeded cases against `reference/` | 40 s | nothing |
| `pytest -m paper` | published files rebuilt from the saved models | 15 min | `context_repo`, GPU for some |
| `pytest -m slow` | Fig 1 simulations, trained from scratch | 4 min | `context_repo`, GPU |

Use `conda run -n xatlas python -m pytest ...`. `context_repo` is expected next to this
repo, or at `$SCRITMO_CONTEXT_REPO`; nothing is written there.

- `cases.py`: the seeded cases. They pin what the code does, known oddities included.
- `reference/`: their output on commit 545185b, before the refactor. If a change of
  results is intended, rewrite only those cases with `make_reference.py --cases NAME`.
- `test_paper.py`: the published results. The paper ran with torch 2.4 (conda env `torch`);
  there the seeded GPU runs match strictly, with other versions the tolerance is looser.
