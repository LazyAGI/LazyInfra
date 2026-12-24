"""Versioned immutable rule declarations, independent of per-candidate state."""
from collections.abc import Mapping
from dataclasses import dataclass

from ..common.contracts import Failure, InputError, Record, digest, freeze, sort_key


def _field(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _op(value):
    if isinstance(value, str):
        return (value, 1)
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return _field(value, "op"), _field(value, "version", 1)


def _matches(rule, fields, subject):
    for key, expected in rule.get("match", {}).items():
        if freeze(fields.get(key, _field(subject, key))) != expected:
            return False
    return True


@dataclass(frozen=True)
class RuleCatalog(Record):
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
        if version is None:
            raise InputError("version", "catalog")
        rules = {}
        indexes = {"layouts": {}, "kernels": {}}
        exchanges = []
        for family in ("layouts", "kernels", "exchanges"):
            for raw in descriptions.get(family, ()):
                ref = raw["id"], raw["version"]
                if None in ref or ref in rules:
                    raise InputError("duplicate_rule", family, ref, "unique versioned id")
                rules[ref] = freeze(dict(raw, family=family))
                if family == "exchanges":
                    exchanges.append(ref)
                else:
                    op = _op(raw["op"])
                    if len(op) != 2 or None in op:
                        raise InputError("op_key", family, op)
                    indexes[family].setdefault(op, []).append(ref)
        for index in indexes.values():
            for ids in index.values():
                ids.sort(key=sort_key)
        return cls(version, rules, indexes["layouts"], indexes["kernels"],
                   tuple(sorted(exchanges, key=sort_key)), descriptions.get("scheduling", {}),
                   descriptions.get("source", "synthetic"))

    @property
    def fingerprint(self):
        return digest(self)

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
        if ref not in self.rules:
            reason = "missing_implementation"
            if any(k[0] == ref[0] for k in self.rules):
                return Failure("REJECTED", "version", location, work=work, lower=lower, actual=ref)
            return Failure("PENDING", reason, location, work=work, lower=lower, actual=ref)
        if self.rules[ref] not in options:
            return Failure("REJECTED", "incompatible", location, work=work, lower=lower, actual=ref)
        return self.rules[ref]
