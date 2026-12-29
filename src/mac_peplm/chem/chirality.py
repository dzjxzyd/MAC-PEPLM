"""SMILES writer for one slot with exact stereo bookkeeping.

The parity rule of spec 2.4 step 4 ("swap @/@@ when the bridge mark jumps over an odd number of branches") is the special case
of the general rule used here: the @/@@ symbol follows from the permutation between RDKit's stored neighbour order and the order
in which the neighbours appear in the emitted text (preceding atom, implicit H, ring marks, branches, next atom)."""
from rdkit import Chem

BT, CT = Chem.BondType, Chem.ChiralType
ORGANIC = {"B": (3,), "C": (4,), "N": (3, 5), "O": (2,), "P": (3, 5), "S": (2, 4, 6), "F": (1,), "Cl": (1,), "Br": (1,), "I": (1,)}


class WriteError(ValueError):
    pass


def parity(a, b):
    """0 if the permutation taking list a to list b is even, else 1."""
    pos = [a.index(x) for x in b]
    if sorted(pos) != list(range(len(a))):
        raise WriteError("neighbour lists differ")
    swaps = 0
    for i in range(len(pos)):
        while pos[i] != i:
            j = pos[i]
            pos[i], pos[j] = pos[j], pos[i]
            swaps += 1
    return swaps & 1


def chiral_mark(atom, written):
    """'@' / '@@' / '' for an atom whose explicit neighbours are written in this order; written[0] is None if nothing precedes."""
    tag = atom.GetChiralTag()
    if tag not in (CT.CHI_TETRAHEDRAL_CCW, CT.CHI_TETRAHEDRAL_CW):
        return ""
    ref = [n.GetIdx() for n in _bond_order_neighbours(atom)]
    if len(ref) == 3:                                   # implicit H (or lone pair) sits right after the first neighbour
        ref = [ref[0], "H", *ref[1:]]
        written = ["H", *written[1:]] if written[0] is None else [written[0], "H", *written[1:]]
    elif written[0] is None:
        written = written[1:]
    if len(ref) != 4:
        raise WriteError("stereocentre without four positions")
    ccw = (tag == CT.CHI_TETRAHEDRAL_CCW) ^ bool(parity(ref, written))
    return "@" if ccw else "@@"


def _bond_order_neighbours(atom):
    return [b.GetOtherAtom(atom) for b in atom.GetBonds()]


def atom_text(atom, mark):
    sym, arom, h, q = atom.GetSymbol(), atom.GetIsAromatic(), atom.GetTotalNumHs(), atom.GetFormalCharge()
    bare = not mark and not q and sym in ORGANIC
    if bare and arom:
        bare = h == 0 if sym != "C" else h == 3 - atom.GetDegree()
    elif bare:
        v = sum(int(b.GetBondTypeAsDouble()) for b in atom.GetBonds())
        default = next((d for d in ORGANIC[sym] if d >= v), None)
        bare = default is not None and default - v == h
    text = sym.lower() if arom else sym
    if bare:
        return text
    hs = "" if not h else "H" if h == 1 else f"H{h}"
    charge = "" if not q else ("+" if q > 0 else "-") * abs(q) if abs(q) < 3 else f"{q:+d}"
    return f"[{text}{mark}{hs}{charge}]"


def bond_text(bond, begin, dirs):
    t = bond.GetBondType()
    if t == BT.SINGLE:
        side = dirs.get(bond.GetIdx())
        if side:                                         # side = (atom, +1/-1): is the other atom above (+1) this atom
            up = side[1] if side[0] == begin else -side[1]
            return "/" if up > 0 else "\\"
        return "-" if bond.GetBeginAtom().GetIsAromatic() and bond.GetEndAtom().GetIsAromatic() else ""
    if t == BT.AROMATIC:
        return ""
    if t == BT.DOUBLE:
        return "="
    if t == BT.TRIPLE:
        return "#"
    raise WriteError(f"bond type {t}")


class SlotTree:
    """Traversal of one slot: fixed main path, every other atom hangs in branches, back edges become ring digits."""

    def __init__(self, mol, atoms, path, order, open_end=False):
        self.mol, self.path = mol, path
        self.children = {a: [] for a in atoms}           # branch roots in writing order (main-path successor excluded)
        self.closures = {a: [] for a in atoms}           # ring-bond partners inside the slot
        self.tail = {}                                   # last child of a branch atom: written without parentheses
        self.tree_bonds = set()
        used = set()

        def bond(i, j):
            return mol.GetBondBetweenAtoms(i, j).GetIdx()

        def close(i, j):
            if bond(i, j) not in used:
                used.add(bond(i, j))
                self.closures[i].append(j)
                self.closures[j].append(i)
        for i, j in zip(path, path[1:]):
            used.add(bond(i, j))
            self.tree_bonds.add(bond(i, j))
        index = {a: k for k, a in enumerate(path)}
        nbr = {a: sorted((n.GetIdx() for n in mol.GetAtomWithIdx(a).GetNeighbors() if n.GetIdx() in atoms), key=order.get) for a in atoms}
        for i in path:
            for j in nbr[i]:
                if j in index:
                    close(i, j)
        # Components left after removing the path; each hangs on the last path atom it touches.
        seen, comps = set(path), []
        for a in sorted(atoms, key=order.get):
            if a in seen:
                continue
            comp, stack = {a}, [a]
            seen.add(a)
            while stack:
                for n in nbr[stack.pop()]:
                    if n not in seen:
                        seen.add(n)
                        comp.add(n)
                        stack.append(n)
            anchor = max((index[n] for c in comp for n in nbr[c] if n in index), default=None)
            if anchor is None:
                raise WriteError("slot is not connected")
            comps.append((path[anchor], comp))
        visited = set(path)
        for anchor, comp in sorted(comps, key=lambda c: (index[c[0]], len(c[1]), min(order[x] for x in c[1]))):
            root = min((c for c in comp if anchor in nbr[c]), key=order.get)
            self.children[anchor].append(root)
            used.add(bond(anchor, root))
            self.tree_bonds.add(bond(anchor, root))
            visited.add(root)
            stack = [(root, anchor, iter(nbr[root]))]
            while stack:
                a, parent, it = stack[-1]
                for n in it:
                    if n == parent or bond(a, n) in used:
                        continue
                    if n in visited:
                        close(a, n)
                        continue
                    visited.add(n)
                    used.add(bond(a, n))
                    self.tree_bonds.add(bond(a, n))
                    self.children[a].append(n)
                    stack.append((n, a, iter(nbr[n])))
                    break
                else:
                    stack.pop()
        size = {}

        def weigh(a):
            stack = [(a, False)]
            while stack:
                x, done = stack.pop()
                if done:
                    size[x] = 1 + sum(size[k] for k in self.children[x])
                else:
                    stack.append((x, True))
                    stack.extend((k, False) for k in self.children[x])

        # Reading order of the spec table: short branches first, then =O/=N, then heteroatoms (C(=O)N, [C@H](O)C, C(=N)N).
        for i in path:
            for k in self.children[i]:
                weigh(k)
        for a, kids in self.children.items():
            kids.sort(key=lambda k: (size[k], mol.GetBondBetweenAtoms(a, k).GetBondType() != BT.DOUBLE,
                                     mol.GetAtomWithIdx(k).GetAtomicNum() == 6, order[k]))
            if kids and (a not in index or (open_end and a == path[-1])):
                self.tail[a] = kids.pop()

    def write(self, before, after, links, dirs):
        """before/after: neighbouring atoms in the adjacent slots (or None); links: atom -> [(mark, partner, write_bond)]."""
        mol, out, digit_of, free = self.mol, [], {}, list("123456789")
        rank, folded = {}, set()

        def number(a):
            rank[a] = len(rank)

        def emit(a, prev, follow):
            number(a)
            atom = mol.GetAtomWithIdx(a)
            marks, partners, released = [], [], []
            link_text, link_partner = [], []
            for mark, partner, bond_mark in links.get(a, ()):
                b = mol.GetBondBetweenAtoms(a, partner)
                link_text.append((bond_text(b, a, dirs) if bond_mark else "") + mark)
                link_partner.append(partner)
            closing = sorted((p for p in self.closures[a] if p in rank and p != a), key=lambda p: digit_of[frozenset((a, p))])
            opening = [p for p in self.closures[a] if p not in rank]
            for p in closing:
                d = digit_of[frozenset((a, p))]
                marks.append(d)
                partners.append(p)
                released.append(d)
            for p in opening:
                if not free:
                    raise WriteError("more than nine open local rings")
                d = free.pop(0)
                digit_of[frozenset((a, p))] = d
                marks.append(bond_text(mol.GetBondBetweenAtoms(a, p), a, dirs) + d)
                partners.append(p)
            free.extend(released)
            free.sort()
            kids = self.children[a]
            # Spec form C(=O)%9k: the bridge mark of an exit carbonyl follows its =O branch.
            tail = self.tail.get(a)
            if tail is not None and link_text and not kids and mol.GetBondBetweenAtoms(a, tail).GetBondType() == BT.DOUBLE:
                kids, tail = [tail], None                # side-chain lactam carbonyl: C(=O)%9k as well
                folded.add(a)
            late = tail is None and bool(link_text) and atom.GetChiralTag() == CT.CHI_UNSPECIFIED and any(
                mol.GetBondBetweenAtoms(a, k).GetBondType() == BT.DOUBLE for k in kids)
            order = [prev, *([] if late else link_partner), *partners, *kids, *(link_partner if late else [])]
            nxt = follow if tail is None else tail
            if nxt is not None:
                order.append(nxt)
            out.append(atom_text(atom, chiral_mark(atom, order)))
            if not late:
                out.extend(link_text)
            out.extend(marks)
            for k in kids:
                out.append("(")
                walk(k, a)
                out.append(")")
            if late:
                out.extend(link_text)

        def walk(a, prev):
            while a is not None:
                out.append(bond_text(mol.GetBondBetweenAtoms(prev, a), prev, dirs))
                emit(a, prev, None)
                prev, a = a, None if a in folded else self.tail.get(a)

        prev = before
        if before is not None:                            # direction mark of a vinyl cap: ...C(=O) + /C=C/...
            out.append(bond_text(mol.GetBondBetweenAtoms(before, self.path[0]), before, dirs))
        for k, a in enumerate(self.path):
            if k:
                out.append(bond_text(mol.GetBondBetweenAtoms(self.path[k - 1], a), self.path[k - 1], dirs))
            emit(a, prev, self.path[k + 1] if k + 1 < len(self.path) else after)
            prev = a
        if self.path[-1] in self.tail and self.path[-1] not in folded:
            walk(self.tail[self.path[-1]], self.path[-1])
        return "".join(out)


def double_bond_sides(mol, tree_bonds):
    """Assign / and \\ sides for every stereo double bond, preferring bonds that are written directly (not as ring marks)."""
    sides, todo = {}, []
    for b in mol.GetBonds():
        st = b.GetStereo()
        if b.GetBondType() != BT.DOUBLE or st in (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY):
            continue
        cis = st in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)
        ends = []
        for centre, other, ref in ((b.GetBeginAtom(), b.GetEndAtomIdx(), b.GetStereoAtoms()[0]),
                                   (b.GetEndAtom(), b.GetBeginAtomIdx(), b.GetStereoAtoms()[1])):
            cand = [x for x in centre.GetBonds() if x.GetOtherAtomIdx(centre.GetIdx()) != other and x.GetBondType() == BT.SINGLE]
            if not cand:
                raise WriteError("stereo bond without a single-bonded neighbour")
            ends.append((centre.GetIdx(), ref, cand))
        todo.append((cis, ends))

    def get(bidx, centre):
        atom, up = sides[bidx]
        return up if atom == centre else -up
    progress = True
    while todo:
        todo.sort(key=lambda t: not any(x.GetIdx() in sides for e in t[1] for x in e[2]))
        cis, ends = todo.pop(0)
        chosen = []
        for centre, ref, cand in ends:
            x = min(cand, key=lambda x: (x.GetIdx() not in sides, x.GetIdx() not in tree_bonds, x.GetIdx()))
            chosen.append((centre, x, 1 if x.GetOtherAtomIdx(centre) == ref else -1))
        (c1, x1, f1), (c2, x2, f2) = chosen
        rel = (1 if cis else -1) * f1 * f2
        if x1.GetIdx() in sides and x2.GetIdx() in sides:
            if get(x1.GetIdx(), c1) * get(x2.GetIdx(), c2) != rel:
                raise WriteError("conflicting double-bond marks")
        elif x2.GetIdx() in sides:
            sides[x1.GetIdx()] = (c1, rel * get(x2.GetIdx(), c2))
        else:
            sides.setdefault(x1.GetIdx(), (c1, 1))
            sides[x2.GetIdx()] = (c2, rel * get(x1.GetIdx(), c1))
    return sides
