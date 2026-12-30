# Contributing

Thanks for improving the wall-ball counter. Bug reports with a short, consented side-on clip and matching diagnostics CSV are especially useful. Remove audio and unrelated people before sharing recordings.

## Development setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

## Quality checks

Run the same checks used by continuous integration:

```bash
ruff check .
pytest --cov=wallball --cov-report=term-missing
```

Keep changes focused, add tests for altered behaviour, and do not commit workout recordings, diagnostics, model caches, credentials, or virtual environments.

## Reporting bugs

Include the operating system, Python version, camera type, command used, expected result, actual result, and relevant log output. Never upload footage of someone without their permission.

## Code of conduct

Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).
