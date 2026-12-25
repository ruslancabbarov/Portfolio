"""Cloudflare Python Worker entry point."""

import anyio
from workers import asgi

from main import app


# Cloudflare snapshots top-level imports, keeping AnyIO's backend import off requests.
if "asyncio" not in anyio.get_available_backends():
    raise RuntimeError("The AnyIO asyncio backend is required by this Worker.")

Default = asgi.entrypoint(app)
