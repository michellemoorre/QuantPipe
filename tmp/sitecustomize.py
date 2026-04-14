from __future__ import annotations

from logging.handlers import RotatingFileHandler
from pathlib import Path


_real_init = RotatingFileHandler.__init__


def _patched_init(self, filename, *args, **kwargs):
    try:
        return _real_init(self, filename, *args, **kwargs)
    except OSError:
        fallback_dir = Path("/tmp/thestage_logs")
        fallback_dir.mkdir(parents=True, exist_ok=True)
        fallback_path = fallback_dir / Path(str(filename)).name
        return _real_init(self, fallback_path, *args, **kwargs)


RotatingFileHandler.__init__ = _patched_init
