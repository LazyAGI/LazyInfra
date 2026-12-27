"""Versioned immutable rule declarations, independent of per-candidate state."""
from collections.abc import Mapping

from ..common.contracts import Failure, FrozenRecord, digest, freeze, sort_key, validate


def _field(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _op(value):
    if isinstance(value, str):
        return (value, 1)
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return _field(value, "op"), _field(value, "version", 1)


def _matches(rule, fields, subject):
    return all(freeze(fields.get(key, _field(subject, key))) == expected
               for key, expected in rule.get("match", {}).items())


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
                validate(None not in ref and ref not in rules, "duplicate_rule", family, ref, "unique versioned id")
                rules[ref] = freeze(dict(raw, family=family))
                op = None if family == "exchanges" else _op(raw["op"])
                if op is not None:
                    validate(len(op)==2 and None not in op, "op_key", family, op)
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
                     if _matches(self.rules[k], fields, local))

    def exchanges(self, demand, group):
        members = _field(group, "members", group)
        fields = {"size": len(members), "members": members}
        return tuple(self.rules[k] for k in self.exchange_ids if _matches(self.rules[k], fields, demand))

    def choose(self, options, ref, location, work=None, lower=None, violation=None):
        """Known illegal choices reject. Missing declarations affect only this request."""
        if violation is not None:
            return Failure("REJECTED", violation, location, work=work, lower=lower, actual=ref)
        ref = tuple(ref)
        if ref in self.rules and self.rules[ref] in options:
            return self.rules[ref]
        if not any(k[0] == ref[0] for k in self.rules):
            return Failure("PENDING", "missing_implementation", location, work=work, lower=lower, actual=ref)
        reason = "incompatible" if ref in self.rules else "version"
        return Failure("REJECTED", reason, location, work=work, lower=lower, actual=ref)
