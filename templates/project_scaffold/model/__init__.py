"""Model package. `build_model(cfg, n_items)` is the stable entrypoint used by
run.py / trainer / sanity check, regardless of which architecture is generated."""
from .seqrec import SeqRecModel, build_model

__all__ = ["SeqRecModel", "build_model"]
