"""Streamlit entry point: ``python -m streamlit run apps/streamlit_app.py``."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:  # allow running from a source checkout without installation
    sys.path.insert(0, str(_SRC))

from svc.validation.streamlit_app import main  # noqa: E402

main()
