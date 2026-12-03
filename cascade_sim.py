"""Run the analytical GPU, CASCADE, or AMMA+Rubin inference simulator."""

import sys

from cascade_simulator import simulator


def __getattr__(name):
    """Forward imports from the original simulator module to the package."""
    if name.startswith("__"):
        raise AttributeError(name)
    return getattr(simulator, name)


if __name__ == "__main__":
    sys.exit(simulator.main())
