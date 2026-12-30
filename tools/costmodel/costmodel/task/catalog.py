"""Versioned immutable rule declarations, independent of per-candidate state."""
from collections.abc import Mapping

from ..common.contracts import Failure, FrozenRecord, digest, freeze, sort_key, validate, value_key
from ..model.operators import OpRegistry


def _field(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _op(value):
    if isinstance(value, list):
        value = tuple(value)
    if not isinstance(value, (tuple, str)):
        value = _field(value, "op"), _field(value, "version", 1)
    return OpRegistry._key(value)


def _rule_key(ref):
    return (isinstance(ref, (list, tuple)) and len(ref) == 2
            and all(type(v) in (str, int) for v in ref))


def matches(rule, fields, subject):
    for key, expected in rule.get("match", {}).items():
        actual = fields[key] if key in fields else _field(subject, key, ...)
        if actual is ... or value_key(actual) != value_key(expected):
            return False
    return True


class RuleCatalog(FrozenRecord):
    version: str
    rules: Mapping
    layout_index: Mapping
    kernel_index: Mapping
    exchange_ids: tuple
    scheduling: Mapping
    source: str = "synthetic"

    @classmethod
    def build(cls, descriptions):
        if isinstance(descriptions, cls):
            return descriptions
        version = descriptions.get("version")
        validate(version is not None, "version", "catalog")
        rules = {}
        indexes = {"layouts": {}, "kernels": {}, "exchanges": {}}
        for family, index in indexes.items():
            for raw in descriptions.get(family, ()):
                ref = raw["id"], raw["version"]
                validate(_rule_key(ref), "rule_key", family, ref)
                validate(ref not in rules, "duplicate_rule", family, ref, "unique versioned id")
                rules[ref] = freeze(dict(raw, family=family))
                op = None if family == "exchanges" else _op(raw["op"])
                index.setdefault(op, []).append(ref)
            for ids in index.values():
                ids.sort(key=sort_key)
        return cls(version, rules, indexes["layouts"], indexes["kernels"],
                   indexes["exchanges"].get(None, ()), descriptions.get("scheduling", {}),
                   descriptions.get("source", "synthetic"))

    fingerprint = property(digest)

    def layouts(self, op_key):
        return tuple(self.rules[k] for k in self.layout_index.get(_op(op_key), ()))

    def kernels(self, local, device):
        fields = {"device": _field(device, "id", device)}
        return tuple(self.rules[k] for k in self.kernel_index.get(_op(local), ())
                     if matches(self.rules[k], fields, local))

    def exchanges(self, demand, group):
        members = _field(group, "members", group)
        fields = {"size": len(members), "members": members}
        return tuple(self.rules[k] for k in self.exchange_ids if matches(self.rules[k], fields, demand))

    def choose(self, options, ref, location, work=None, lower=None, violation=None):
        """Known illegal choices reject. Missing declarations affect only this request."""
        if violation is not None:
            return Failure("REJECTED", violation, location, work=work, lower=lower, actual=ref)
        if not _rule_key(ref):
            return Failure("REJECTED", "rule_key", location, work=work, lower=lower, actual=ref)
        ref = tuple(ref)
        if ref in self.rules and self.rules[ref] in options:
            return self.rules[ref]
        if not any(k[0] == ref[0] for k in self.rules):
            return Failure("PENDING", "missing_implementation", location, work=work, lower=lower, actual=ref)
        reason = "incompatible" if ref in self.rules else "version"
        return Failure("REJECTED", reason, location, work=work, lower=lower, actual=ref)
