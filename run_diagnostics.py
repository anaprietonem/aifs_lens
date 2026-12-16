"""Run the AIFS attention diagnostics (aifs_laplacian_entrophy.ipynb as a script).

Works from a checkout without installing the package::

    python run_diagnostics.py run --dates 2026-10-07T00 2026-10-08T00
    python run_diagnostics.py run --dates 2026-10-07T00 --stages encoder decoder
    python run_diagnostics.py list -v
    python run_diagnostics.py report --out runs

The same as ``aifs-diagnostics`` / ``python -m aifs_jlens.diagnostics``;
see ``src/aifs_jlens/diagnostics/cli.py`` for all options.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from aifs_jlens.diagnostics.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
