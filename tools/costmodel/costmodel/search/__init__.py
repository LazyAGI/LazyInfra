"""Candidate enumeration, bounds, ranking and durable search sessions."""

__all__ = ["CostModel", "SearchSession"]


def __getattr__(name):
    # Importing a standalone decision or bound should not load the simulator.
    if name in __all__:
        from . import search
        return getattr(search, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
