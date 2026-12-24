"""Candidate enumeration, bounds, ranking and durable search sessions."""

__all__ = ["CostModel", "SearchSession"]


def __getattr__(name):
    # Importing a standalone decision or bound should not load the simulator.
    if name == "CostModel":
        from .search import CostModel
        return CostModel
    if name == "SearchSession":
        from .search import SearchSession
        return SearchSession
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
