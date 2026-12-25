"""Allow ``python -m svc`` to run the CLI."""

from svc.cli import app

if __name__ == "__main__":
    app()
