"""Which anemoi-models each AIFS Single checkpoint needs, and a check of it.

A checkpoint is a pickle of the model classes of the anemoi-models version
that trained it, so it loads and runs only with a matching version:

    AIFS Single 1.0  ->  anemoi-models 0.3.x / 0.4.x  (installs 0.3.1)
    AIFS Single 1.1  ->  anemoi-models 0.5.x          (installs 0.5.0)

Only one version can be installed at a time. ``check`` raises before a
checkpoint is loaded with the wrong one; the command line installs the
right one::

    python -m aifs_lens.models.versions                    # check, default checkpoint (1.1)
    python -m aifs_lens.models.versions --ckpt X.ckpt      # check for a local checkpoint
    python -m aifs_lens.models.versions --install          # install the right version if needed
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import zipfile
from importlib import metadata
from typing import Optional

from packaging.specifiers import SpecifierSet
from packaging.version import Version

# AIFS version -> (versions that work, version to install)
REQUIREMENTS = {
    "1.0": (SpecifierSet(">=0.3,<0.5"), "0.3.1"),
    "1.1": (SpecifierSet(">=0.5,<0.6"), "0.5.0"),
}
# The checkpoint the diagnostics download when no --ckpt is given.
DEFAULT_AIFS = "1.1"


def _from_metadata(ckpt: str) -> Optional[str]:
    """The AIFS version from the anemoi-models version recorded in the checkpoint, if any."""
    try:
        with zipfile.ZipFile(ckpt) as z:
            name = next((n for n in z.namelist() if n.endswith("anemoi-metadata/ai-models.json")), None)
            if name is None:
                return None
            meta = json.loads(z.read(name))
    except (OSError, zipfile.BadZipFile, ValueError):
        return None
    versions = (meta.get("provenance_training") or {}).get("module_versions") or {}
    trained = versions.get("anemoi.models") or versions.get("anemoi-models")
    if not trained:
        return None
    # Training used development builds: AIFS 1.1 records 0.4.2.post64, i.e. the
    # 1.1 API before it was released as 0.5. So the cut is after 0.4.2 itself.
    return "1.0" if Version(str(trained).split("+")[0]) <= Version("0.4.2") else "1.1"


def aifs_version(ckpt: Optional[str] = None) -> str:
    """The AIFS Single version of a checkpoint ("1.0" or "1.1"); the default download without one."""
    if not ckpt:
        return DEFAULT_AIFS
    m = re.search(r"(?<![\d.])1[.\-_]([01])(?![\d])", ckpt.rsplit("/", 1)[-1])
    if m:
        return f"1.{m.group(1)}"
    found = _from_metadata(ckpt)
    if found:
        return found
    raise ValueError(
        f"cannot tell the AIFS version of {ckpt} (no anemoi-models version in its "
        f"metadata, no 1.0/1.1 in its name); rename it to say which"
    )


def installed() -> Optional[str]:
    try:
        return metadata.version("anemoi-models")
    except metadata.PackageNotFoundError:
        return None


def problem(ckpt: Optional[str] = None) -> Optional[str]:
    """A message saying what is wrong, or None when the installed anemoi-models fits."""
    aifs = aifs_version(ckpt)
    spec, pin = REQUIREMENTS[aifs]
    have = installed()
    if have is not None and Version(have) in spec:
        return None
    return (
        f"AIFS Single {aifs} needs anemoi-models {spec}, but "
        + (f"{have} is installed" if have else "it is not installed")
        + f".\nInstall it with:  python -m aifs_lens.models.versions --install"
        + (f" --ckpt {ckpt}" if ckpt else "")
        + f"\n             or:  pip install anemoi-models=={pin}"
    )


def check(ckpt: Optional[str] = None) -> str:
    """Raise if the installed anemoi-models cannot load this checkpoint; return its AIFS version."""
    msg = problem(ckpt)
    if msg:
        raise RuntimeError(msg)
    return aifs_version(ckpt)


def install(ckpt: Optional[str] = None) -> None:
    """Install the anemoi-models version this checkpoint needs into the running Python."""
    pin = REQUIREMENTS[aifs_version(ckpt)][1]
    if shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable]
    else:
        cmd = [sys.executable, "-m", "pip", "install"]
    cmd.append(f"anemoi-models=={pin}")
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m aifs_lens.models.versions", description=__doc__.split("\n")[0])
    p.add_argument("--ckpt", help="A local checkpoint (default: the AIFS Single 1.1 download).")
    p.add_argument("--install", action="store_true", help="Install the right anemoi-models if it does not fit.")
    args = p.parse_args(argv)

    aifs = aifs_version(args.ckpt)
    msg = problem(args.ckpt)
    if msg is None:
        print(f"✓ AIFS Single {aifs}: anemoi-models {installed()} fits")
        return 0
    if not args.install:
        print(msg, file=sys.stderr)
        return 1
    print(msg.split("\n")[0], flush=True)
    install(args.ckpt)
    # metadata of the running process may be stale; ask a fresh one
    return subprocess.call([sys.executable, "-m", "aifs_lens.models.versions"]
                           + (["--ckpt", args.ckpt] if args.ckpt else []))


if __name__ == "__main__":
    sys.exit(main())
