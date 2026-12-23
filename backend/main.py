import sys

from src import main as _main

sys.modules[__name__] = _main
