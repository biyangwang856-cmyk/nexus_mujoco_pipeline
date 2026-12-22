"""Resolve a logical instrument target to its addresses in the compiled workcell."""
from nexus.core.errors import ValidationError


def instrument_target(meta: dict, target: str, category: str, *required: str) -> dict:
    instance, _, key = target.rpartition(".")
    matches = [info[category][key] for name, info in meta["instruments"].items()
               if (not instance or instance == name) and key in info[category]]
    if not matches:
        raise ValidationError(f"No instrument declares {target} in {category}")
    if len(matches) > 1:
        raise ValidationError(f"Ambiguous target {target}, specify <instance>.{key}")
    if missing := {"body", *required} - matches[0].keys():
        raise ValidationError(f"Target {target} must declare {sorted(missing)}")
    return matches[0]
