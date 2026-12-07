"""
Shared filesystem anchors.

The sport packages live under ``backend/sports/<sport>/`` but the data CSVs and
the ``.env`` file live at the project root (one level above ``backend/``). This
module computes those locations once from its own path so individual modules
never hard-code ``../..`` hops that break when files move.

``import paths`` resolves because ``backend/`` is always on ``sys.path`` — uvicorn
runs from ``backend/``, ``tests/conftest.py`` inserts it, and dev runs set
``PYTHONPATH=backend`` (the same mechanism ``elo``/``seasons`` rely on).
"""

import os

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BACKEND_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
ENV_PATH = os.path.join(PROJECT_ROOT, ".env")
