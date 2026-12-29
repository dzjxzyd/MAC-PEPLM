"""Training-time augmentation: cyclic shift, bridge renumbering, monomer unzip, BPE dropout and <noop> canvas (spec 5.1, 5.2 B)."""
import re

_MARK = re.compile(r"%9[1-9]")
_HEAD = re.compile(r"^(N|O|S)((?:%9[1-9])*)")
BUCKETS = (6, 8, 12, 16)


def closure_mark(slots):
    """Bridge mark that closes a head-to-tail ring (shared by the first atom of residue 1 and the exit carbonyl of residue L)."""
    if slots[0] or slots[-1] or len(slots) < 4:
        return None
    head, tail = _HEAD.match(slots[1]), re.search(r"C\(=O\)((?:%9[1-9])+)$", slots[-2])
    if not head or not tail:
        return None
    common = set(_MARK.findall(head.group(2))) & set(_MARK.findall(tail.group(1)))
    return min(common) if common else None


def cyclic_shift(slots, k):
    """Open the backbone ring in front of residue k + 1 instead of residue 1."""
    mark = closure_mark(slots)
    if mark is None:
        return list(slots)
    core = list(slots[1:-1])
    core[0] = core[0].replace(mark, "", 1)
    i = core[-1].rindex(mark)
    core[-1] = core[-1][:i] + core[-1][i + 3:]
    core = core[k:] + core[:k]
    core[0] = core[0][0] + mark + core[0][1:]
    core[-1] += mark
    return ["", *core, ""]


def permute_bridges(slots, rng):
    """Rename the bridge marks to a uniformly random subset of %91..%99."""
    used = sorted({m for s in slots for m in _MARK.findall(s)})
    if not used:
        return list(slots)
    new = dict(zip(used, (f"%{91 + int(x)}" for x in rng.permutation(9)[:len(used)])))
    return [_MARK.sub(lambda m: new[m.group()], s) if "%" in s else s for s in slots]


def augment(slots, rng, p_shift=0.5):
    if closure_mark(slots) is not None and rng.random() < p_shift:
        slots = cyclic_shift(slots, int(rng.integers(0, len(slots) - 2)))
    return permute_bridges(slots, rng)


def canvas(slot_ids, tok, rng, p=0.5):
    """Pad half of the <m> blocks with <noop> to a random bucket so that the number of <mask> does not reveal the group size."""
    out = []
    for t in slot_ids:
        inner = len(t) - 2
        fits = [b for b in BUCKETS if b >= inner]
        if inner > 0 and t[0] == tok.open and fits and rng.random() < p:
            t = [*t[:-1], *[tok.noop] * (fits[int(rng.integers(len(fits)))] - inner), tok.close]
        out.append(t)
    return out
