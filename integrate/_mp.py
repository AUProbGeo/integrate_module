"""Start method of the multiprocessing pools."""

import os
import sys


def _jax_is_running():
    """True if JAX has started its (multithreaded) runtime in this process."""
    if 'jax' not in sys.modules:
        return False
    try:
        from jax._src import xla_bridge
        return bool(xla_bridge.backends_are_initialized())
    except Exception:
        return True   # not known: assume it has


def pool_start_method():
    """
    Start method for a multiprocessing pool: 'fork' or 'spawn'.

    'spawn' on Windows and macOS (required for correctness), and on Linux once
    JAX is running: forking a process with JAX's threads can deadlock the
    workers. Otherwise 'fork', which starts faster.
    """
    if os.name == 'nt' or os.uname().sysname == 'Darwin' or _jax_is_running():
        return 'spawn'
    return 'fork'
