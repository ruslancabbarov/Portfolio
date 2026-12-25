import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from anyio._core._eventloop import loaded_backends


WORKER_PATH = BACKEND_DIR / "src" / "worker.py"


class WorkerBootstrapTests(unittest.TestCase):
    def test_worker_preloads_anyio_asyncio_backend(self):
        cached_backends = loaded_backends.copy()
        loaded_backends.pop("asyncio", None)
        workers_module = ModuleType("workers")
        entrypoint_calls = []

        def entrypoint(app):
            entrypoint_calls.append("asyncio" in loaded_backends)
            return "worker-entrypoint"

        workers_module.asgi = SimpleNamespace(
            entrypoint=entrypoint
        )

        try:
            spec = importlib.util.spec_from_file_location(
                "worker_bootstrap_test", WORKER_PATH
            )
            worker_module = importlib.util.module_from_spec(spec)

            with patch.dict(
                sys.modules,
                {
                    "workers": workers_module,
                },
            ):
                spec.loader.exec_module(worker_module)

            self.assertIn("asyncio", loaded_backends)
            self.assertEqual(
                loaded_backends["asyncio"].__module__,
                "anyio._backends._asyncio",
            )
            self.assertEqual(entrypoint_calls, [True])
            self.assertEqual(worker_module.Default, "worker-entrypoint")
        finally:
            loaded_backends.clear()
            loaded_backends.update(cached_backends)


if __name__ == "__main__":
    unittest.main()
