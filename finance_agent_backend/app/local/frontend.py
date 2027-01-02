"""Serves the built frontend from the backend, so that the local app is one program on one address."""

import mimetypes
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.routing import APIRoute
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.local.errors import LocalAppError

LOCAL_HOSTS = ["localhost", "127.0.0.1"]
# Windows lets any program redefine these, and a browser refuses scripts and styles of another type
FILE_TYPES = {".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}


def serve_frontend(app: FastAPI, folder: Path) -> None:
    """Call it after every router is added: the API's routes keep their place, and the files answer what is left."""
    page = folder / "index.html"
    if not page.is_file():
        raise LocalAppError(f"The frontend is not built: {page} is missing. Run `bun run build:local` in the frontend.")

    for ending, file_type in FILE_TYPES.items():
        mimetypes.add_type(file_type, ending)

    def home() -> FileResponse:
        return FileResponse(page, headers={"Cache-Control": "no-cache"})  # so an update shows at once

    app.router.routes.insert(0, APIRoute("/", home, methods=["GET"], include_in_schema=False))  # before the API's own "/"
    app.mount("/", StaticFiles(directory=folder), name="frontend")
    # A website could point its own name at this computer and call the app from the visitor's browser
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)
