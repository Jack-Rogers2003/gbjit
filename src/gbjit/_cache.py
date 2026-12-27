"""Where numba's compiled-code cache lives, and whether it is warm.

Kept free of numba imports so it can run before numba is loaded (the cache
location has to be chosen first) and so the launcher can ask "will starting
take a while?" without paying for the import.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path


def jit_enabled() -> bool:
    return os.environ.get("NUMBA_DISABLE_JIT", "0") in ("", "0")


def fingerprint(package_dir: Path | None = None) -> str:
    """Hash of this package's source: any edit yields a new cache directory."""
    digest = hashlib.sha256()
    for path in sorted((package_dir or Path(__file__).parent).glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _root() -> Path:
    base = os.environ.get("GBJIT_CACHE_DIR") or str(Path.home() / ".cache" / "gbjit")
    return Path(base) / "numba"


def select_cache_dir() -> None:
    """Point numba at a cache directory named after the source hash.

    numba invalidates a cached function when *its own file* changes, but not
    when a function it calls in another file changes, so editing ``apu.py``
    could leave a stale ``core.py`` kernel in use. Giving every distinct source
    tree its own cache directory makes that impossible. An explicit
    ``NUMBA_CACHE_DIR`` (Docker, CI) is always respected.
    """
    if os.environ.get("NUMBA_CACHE_DIR") or not jit_enabled():
        return
    root = _root()
    target = root / fingerprint()
    try:
        target.mkdir(parents=True, exist_ok=True)
        os.environ["NUMBA_CACHE_DIR"] = str(target)
        others = sorted(
            (d for d in root.iterdir() if d.is_dir() and d != target),
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        )
        for old in others[2:]:  # keep the two most recent other versions
            shutil.rmtree(old, ignore_errors=True)
    except OSError:
        pass  # unwritable home directory: fall back to numba's default location


def resolved_cache_dir() -> Path:
    env = os.environ.get("NUMBA_CACHE_DIR")
    return Path(env) if env else _root() / fingerprint()


def warm_marker() -> Path:
    return resolved_cache_dir() / f"warm-{fingerprint()}.ok"


def is_warm() -> bool:
    """True when starting up will not trigger a long compile."""
    return (not jit_enabled()) or warm_marker().exists()


def mark_warm() -> None:
    """Record that every kernel the launchers use has been compiled and cached."""
    if not jit_enabled():
        return
    try:
        marker = warm_marker()
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
    except OSError:
        pass
