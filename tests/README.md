# Tests

Run from the repository root, after installing the dependencies:
```bash
python -m pip install -r requirements.txt -r playground/requirements.txt
python -m pytest -q
```

- `test_lab.py`: staged R&D lab, measurement boundary, training, proposals.
- `test_benchmark_playground.py`: classical simulator API.
- `test_rpd.py`, `test_extended.py`: original scientific regressions.
- `test_v3.py`, `test_v4.py`: historical regressions, opt-in.

```bash
python -m pytest -q tests/test_lab.py
python -m pytest -q -m slow
python -m pytest -q -m legacy
python -m pytest -q -m "slow or legacy or not (slow or legacy)"
```

The default suite excludes the full 50-split reproduction and V3/V4 historical tests. Scientific code, notebooks and data are preserved.
