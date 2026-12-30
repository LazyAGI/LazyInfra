"""Exact conversion of decimal quantities and relative times."""
from fractions import Fraction


NS_PER_MS = 1_000_000
NS_PER_SECOND = 1_000_000_000


def ratio(x):
    """Read a decimal as written, avoiding its binary floating-point expansion."""
    # Keep Python's decimal conversion limits for unusually large inputs.
    if type(x) is int and x.bit_length() <= 2048:
        return Fraction(x)
    if (type(x) is Fraction and type(x.numerator) is int and type(x.denominator) is int
            and x.numerator.bit_length() <= 2048 and x.denominator.bit_length() <= 2048):
        return x
    try:
        return Fraction(str(x))
    except ZeroDivisionError as error:
        raise ValueError("zero denominator") from error
