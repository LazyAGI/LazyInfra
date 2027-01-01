"""Python copies whose host allocation must follow the last reference."""

from fractions import Fraction


class Batch(tuple):
    """The native binding fills the tuple in place and attaches its lease."""

    def __reduce__(self):
        return tuple, (tuple(self),)


class Table(dict):
    __slots__ = ("_storage",)

    def __reduce__(self):
        return dict, (dict(self),)


class Key(str):
    __slots__ = ("_storage",)

    def __reduce__(self):
        return str, (str(self),)


class _Integer(int):
    def __new__(cls, number):
        part = int.__new__(cls, number)
        part._storage = None
        return part

    def __reduce__(self):
        return int, (int(self),)


class _Ratio(Fraction):
    """Supply two individually chargeable integers to Fraction(Rational)."""

    __slots__ = ()

    @property
    def numerator(self):
        return _Integer(super().numerator)

    @property
    def denominator(self):
        return _Integer(super().denominator)


def fraction(value):
    return Fraction(_Ratio(value))
