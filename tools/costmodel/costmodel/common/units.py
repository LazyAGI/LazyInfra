"""Exact conversion of decimal quantities and relative times."""
from fractions import Fraction


NS_PER_MS = 1_000_000
NS_PER_SECOND = 1_000_000_000


def ratio(x):
    """Read a decimal as written, avoiding its binary floating-point expansion."""
    return Fraction(str(x))


def ms_to_ns(milliseconds):
    value = ratio(milliseconds)
    if value < 0:
        raise ValueError("negative time")
    return round(value * NS_PER_MS)
