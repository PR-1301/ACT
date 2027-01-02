"""Local Carbon Bridge / ACT FastAPI server entrypoint.

Run from ``server/src``:
    ..\\.venv\\Scripts\\python.exe -m uvicorn main:app --reload
"""

from act.api import create_default_app

app = create_default_app()
