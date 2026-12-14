"""audio-ears: help Claude understand songs."""
__version__ = "0.1.0"

import os as _os

# Hugging Face warns about symlinks on every Windows model download; copies work fine.
_os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
