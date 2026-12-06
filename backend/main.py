"""FastAPI entrypoint alias (re-exports `app` from `backend.api`)."""

from backend.api import app

__all__ = ["app"]
