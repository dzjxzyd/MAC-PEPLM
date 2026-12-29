"""Whole-molecule SMILES -> MAC-SMILES slots (spec 2.4). Pure graph algorithm; no string surgery on SMILES.

slots[0] = N-terminal cap, slots[1..L] = backbone monomers, slots[L+1] = C-terminal cap; "".join(slots) is a valid SMILES of
the same stereoisomer, which decompose() asserts before returning."""
from collections import namedtuple
import heapq

from rdkit import Chem

from .chirality import SlotTree, WriteError, double_bond_sides
from .standardize import StandardizeError, canonical, standardize

BT = Chem.BondType
MAX_BRIDGES, SMALL_RING, MAX_PATH = 9, 8, 16
Decomposition = namedtuple("Decomposition", "slots cyclic bridges smiles")


class DecomposeError(ValueError):
    pass


def _carbonyl_o(c):
    for b in c.GetBonds():
        if b.GetBondType() == BT.DOUBLE and b.GetOtherAtom(c).GetAtomicNum() == 8:
            return b.GetOtherAtom(c).GetIdx()
    return None


class _Graph:
    """Candidate backbone bonds, entry atoms, exit carbonyls and the directed monomer nodes between them."""

    def __init__(self, mol):
        self.mol = mol
        self.rings = [tuple(r) for r in Chem.GetSymmSSSR(mol)]
        in_small6 = {frozenset((r[i], r[i - 1])) for r in self.rings if len(r) <= 6 for i in range(len(r))}
        self.edges, self.exits = {}, {}                  # exit c -> entry atoms; exit c -> True
        self.cut = set()
        for c in mol.GetAtoms():
            if c.GetAtomicNum() != 6 or c.GetIsAromatic() or c.GetDegree() > 3:
                continue
            o = _carbonyl_o(c)
            if o is None:
                continue
            others = [n for n in c.GetNeighbors() if n.GetIdx() != o]
            hetero = [n for n in others if n.GetAtomicNum() in (7, 8, 16)]
            if len(hetero) > 1:                          # urea, carbamate, carbonate
                continue
            self.exits[c.GetIdx()] = True
            for x in hetero:
                if x.GetDegree() < 2 or x.GetIsAromatic() or frozenset((c.GetIdx(), x.GetIdx())) in in_small6:
                    continue
                if x.GetAtomicNum() != 7 and x.GetDegree() != 2:
                    continue
                self.edges.setdefault(c.GetIdx(), []).append(x.GetIdx())
                self.cut.add(mol.GetBondBetweenAtoms(c.GetIdx(), x.GetIdx()).GetIdx())
        self.entered = {x for v in self.edges.values() for x in v}
        self.rank = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
        self.nodes = {}
        for a in mol.GetAtoms():
            z, i = a.GetAtomicNum(), a.GetIdx()
            if a.GetIsAromatic() or z not in (7, 8, 16) or any(b.GetBondType() != BT.SINGLE for b in a.GetBonds()):
                continue
            if i in self.entered or z == 7 or (z == 8 and a.GetDegree() == 1):
                n = self._node_paths(i)
                if z != 7 and i not in self.entered:     # a free hydroxyl starts a chain only as an alpha-hydroxy acid
                    n = [p for p in n if len(p) == 3]
                if n:
                    self.nodes[i] = n

    def _node_paths(self, start):
        """Shortest paths (2..16 bonds) from an entry atom to each exit carbonyl without crossing another backbone bond."""
        mol, prev, frontier, found = self.mol, {start: None}, [start], []
        for depth in range(1, MAX_PATH + 1):
            nxt = []
            for a in sorted(frontier, key=self.rank.__getitem__):
                for b in mol.GetAtomWithIdx(a).GetBonds():
                    n = b.GetOtherAtomIdx(a)
                    if n in prev or b.GetIdx() in self.cut:
                        continue
                    if mol.GetAtomWithIdx(a).GetAtomicNum() == 16 and mol.GetAtomWithIdx(n).GetAtomicNum() == 16:
                        continue                         # never run a backbone through a disulfide
                    prev[n] = a
                    nxt.append(n)
                    if n in self.exits and depth >= 2:
                        path = [n]
                        while path[-1] != start:
                            path.append(prev[path[-1]])
                        found.append(tuple(reversed(path)))
            frontier = nxt
        return sorted(found, key=lambda p: (len(p) != 3, len(p), self.rank[p[-1]]))[:6]

    def best_path(self):
        """Maximum-weight simple path of monomer nodes (alpha type 10, other 3); a closed cycle wins ties."""
        alpha = sum(1 for v in self.nodes.values() if len(v[0]) == 3 and self.mol.GetAtomWithIdx(v[0][0]).GetAtomicNum() == 7)
        preds = {x for c, v in self.edges.items() if any(p[-1] == c for n in self.nodes.values() for p in n) for x in v}
        first = sorted((i for i in self.nodes if i not in preds), key=lambda i: self.rank[i])
        best, budget = (None, ()), 60000

        def search(starts):
            nonlocal best, budget
            for s in starts:
                stack = [(p, (p,), frozenset(p), 10 if len(p) == 3 else 3) for p in reversed(self.nodes[s])]
                while stack and budget:
                    budget -= 1
                    p, chain, used, w = stack.pop()
                    closed = s in self.edges.get(p[-1], ()) and len(chain) >= 2
                    # nitrogen entries, closed cycles and N-terminal amines are preferred among equal weights
                    score = (w, closed, self.mol.GetAtomWithIdx(s).GetAtomicNum() == 7, -self.rank[s])
                    if best[0] is None or score > best[0]:
                        best = (score, chain)
                    for x in self.edges.get(p[-1], ()):
                        for q in reversed(self.nodes.get(x, ())):
                            if used.isdisjoint(q):
                                stack.append((q, chain + (q,), used | frozenset(q), w + (10 if len(q) == 3 else 3)))
        search(first)
        if best[0] is None or best[0][0] < 10 * alpha:
            search(sorted((i for i in self.nodes if i not in first), key=lambda i: self.rank[i]))
        if best[0] is None:
            raise DecomposeError("no backbone")
        if not budget:
            raise DecomposeError("backbone search budget exceeded")
        chain = [list(p) for p in best[1]]
        return chain, chain[0][0] in self.edges.get(chain[-1][-1], ()) and len(chain) >= 2


def _reroute(path, rings, atoms):
    """Send the main path the long way round a small ring that contains a backbone bond at its start (Pro: N1CCC[C@H]1C(=O))."""
    a, b = path[0], path[1]
    small = [r for r in rings if len(r) <= SMALL_RING and a in r and b in r]
    small = [r for r in small if not set(r) & set(path[2:]) and atoms.issuperset(r)]
    if not small:
        return path
    ring = min(small, key=len)
    k = ring.index(a)
    walk = list(ring[k:] + ring[:k])
    return ([walk[0], *walk[1:]] if walk[-1] == b else [walk[0], *reversed(walk[1:])]) + path[2:]


def _cap_path(mol, atoms, end, rings, order):
    """N-cap main path: from the most distant atom to the atom that binds the first residue."""
    prev, frontier, last = {end: None}, [end], [end]
    while frontier:
        last = frontier
        nxt = []
        for a in sorted(frontier, key=order.get):
            for n in mol.GetAtomWithIdx(a).GetNeighbors():
                if n.GetIdx() in atoms and n.GetIdx() not in prev:
                    prev[n.GetIdx()] = a
                    nxt.append(n.GetIdx())
        frontier = nxt
    path = [min(last, key=lambda a: (mol.GetAtomWithIdx(a).GetAtomicNum() != 6, order[a]))]
    while path[-1] != end:
        path.append(prev[path[-1]])
    ring = next((r for r in sorted(rings, key=len) if len(r) <= SMALL_RING and path[0] in r and set(r) <= atoms), None)
    if ring:                                             # start next to the ring exit and walk the whole ring
        k = max(i for i, a in enumerate(path) if a in ring)
        j = ring.index(path[k])
        walk = list(ring[j + 1:] + ring[:j + 1])
        alt = list(reversed(ring[j:] + ring[:j]))
        path = min((walk, alt), key=lambda w: [order[a] for a in reversed(w)]) + path[k + 1:]
    return path


def _assign(mol, graph, chain, sources, fixed_cut):
    """Give every atom to the nearest slot; small rings stay whole, amide/ester and S-S bonds are expensive to cross."""
    parent = list(range(mol.GetNumAtoms()))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for r in graph.rings:
        bonds = [mol.GetBondBetweenAtoms(r[i], r[i - 1]).GetIdx() for i in range(len(r))]
        if len(r) <= SMALL_RING and not graph.cut.intersection(bonds):
            for i in r[1:]:
                parent[find(i)] = find(r[0])
    group = {}
    for i in range(mol.GetNumAtoms()):
        group.setdefault(find(i), []).append(i)
    owner, heap = {}, []
    tie = [min(graph.rank[a] for a in src) for src in sources]
    for s, src in enumerate(sources):
        for a in src:
            heapq.heappush(heap, (0, tie[s], graph.rank[a], a, s))
    while heap:
        d, t, _, a, s = heapq.heappop(heap)
        if a in owner:
            if d == 0 and owner[a] != s:                 # a backbone atom already claimed through a shared ring
                raise DecomposeError("a small ring spans two slots")
            continue
        for m in group[find(a)]:
            if owner.setdefault(m, s) != s:
                raise DecomposeError("a small ring spans two slots")
            for b in mol.GetAtomWithIdx(m).GetBonds():
                n = b.GetOtherAtomIdx(m)
                if n in owner or b.GetIdx() in fixed_cut:
                    continue
                ss = mol.GetAtomWithIdx(m).GetAtomicNum() == 16 and mol.GetAtomWithIdx(n).GetAtomicNum() == 16
                heapq.heappush(heap, (d + (60 if b.GetIdx() in graph.cut else 20 if ss else 1), t, graph.rank[n], n, s))
    return owner


def _reaches(mol, start, blocked, targets):
    seen, stack = {start, blocked}, [start]
    while stack:
        for n in mol.GetAtomWithIdx(stack.pop()).GetNeighbors():
            i = n.GetIdx()
            if i not in seen:
                if i in targets:
                    return True
                seen.add(i)
                stack.append(i)
    return False


def decompose_mol(mol, flips=()):
    """Slots for a standardised molecule (no round-trip check)."""
    if mol.GetNumAtoms() > 900:
        raise DecomposeError("too large")
    graph = _Graph(mol)
    chain, cyclic = graph.best_path()
    backbone = {a for p in chain for a in p}
    first, last = chain[0][0], chain[-1][-1]
    n_cap = c_cap = None
    if not cyclic:
        for b in mol.GetAtomWithIdx(first).GetBonds():
            x = b.GetOtherAtom(mol.GetAtomWithIdx(first))
            acyl = x.GetAtomicNum() in (6, 15, 16) and not x.GetIsAromatic() and any(
                y.GetBondType() == BT.DOUBLE and y.GetOtherAtom(x).GetAtomicNum() in (7, 8, 16) for y in x.GetBonds())
            if x.GetIdx() not in backbone and acyl and not _reaches(mol, x.GetIdx(), first, backbone - {first}) and not b.IsInRing():
                if n_cap is None or graph.rank[x.GetIdx()] < graph.rank[n_cap]:
                    n_cap = x.GetIdx()
        o = _carbonyl_o(mol.GetAtomWithIdx(last))
        for b in mol.GetAtomWithIdx(last).GetBonds():
            x = b.GetOtherAtomIdx(last)
            if x not in backbone and x != o and not b.IsInRing() and not _reaches(mol, x, last, backbone - {last}):
                c_cap = x
    chain_bonds = {mol.GetBondBetweenAtoms(p[-1], q[0]).GetIdx() for p, q in zip(chain, chain[1:])}
    if cyclic:
        chain_bonds.add(mol.GetBondBetweenAtoms(last, first).GetIdx())
    fixed = set(chain_bonds)
    if n_cap is not None:
        fixed.add(mol.GetBondBetweenAtoms(n_cap, first).GetIdx())
    if c_cap is not None:
        fixed.add(mol.GetBondBetweenAtoms(last, c_cap).GetIdx())
    sources = [*chain, *([[n_cap]] if n_cap is not None else []), *([[c_cap]] if c_cap is not None else [])]
    owner = _assign(mol, graph, chain, sources, fixed)
    if len(owner) != mol.GetNumAtoms():
        raise DecomposeError("unassigned atoms")
    L = len(chain)
    members = [set() for _ in sources]
    for a, s in owner.items():
        members[s].add(a)
    bridges = []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if owner[i] != owner[j] and b.GetIdx() not in fixed:
            bridges.append((i, j))
    if len(bridges) + cyclic > MAX_BRIDGES:
        raise DecomposeError("more than nine bridges")

    flat = Chem.Mol(mol)
    Chem.RemoveStereochemistry(flat)
    trees = []
    for s, atoms in enumerate(members):
        root = sources[s][0]
        Chem.MolFragmentToSmiles(flat, atomsToUse=sorted(atoms), rootedAtAtom=root, canonical=True)
        out = [int(x) for x in flat.GetProp("_smilesAtomOutputOrder").strip("[],").split(",") if x]
        order = {a: k for k, a in enumerate(out)}
        for a in sorted(atoms):
            order.setdefault(a, len(order))
        if s < L:
            path = _reroute(chain[s], graph.rings, atoms)
        elif n_cap is not None and s == L:
            path = _cap_path(mol, atoms, n_cap, graph.rings, order)
        else:
            path = [c_cap]
        trees.append(SlotTree(mol, atoms, path, order, open_end=c_cap is not None and s == len(members) - 1))
    dirs = double_bond_sides(mol, {b for t in trees for b in t.tree_bonds} | chain_bonds)
    for k in flips:                                      # retry aid for the rare double bond whose marks sit on ring closures
        b = sorted(dirs)[k % len(dirs)] if dirs else None
        if b is not None:
            dirs[b] = (dirs[b][0], -dirs[b][1])

    def ends(s):
        """Neighbouring atoms of slot s in the joined string."""
        if s < L:
            before = chain[s - 1][-1] if s else n_cap
            after = chain[s + 1][0] if s + 1 < L else c_cap
            return before, after
        return (None, first) if n_cap is not None and s == L else (last, None)

    def write(s, links):
        return trees[s].write(*ends(s), links, dirs)

    if cyclic:                                           # choose the rotation with the smallest label-free monomer sequence
        generic = {}
        for i, j in bridges:
            generic.setdefault(i, []).append(("%90", j, False))
            generic.setdefault(j, []).append(("%90", i, False))
        keys = []
        for s in range(L):
            prv, nxt = chain[s - 1][-1], chain[(s + 1) % L][0]
            keys.append(trees[s].write(prv, nxt, generic, dirs))
        shift = min(range(L), key=lambda k: keys[k:] + keys[:k])
        chain[:] = chain[shift:] + chain[:shift]
        trees[:L] = trees[shift:L] + trees[:shift]
        members[:L] = members[shift:L] + members[:shift]
        first, last = chain[0][0], chain[-1][-1]
    # Number the bridges in order of first appearance.
    position = {}
    seq = ([L] if n_cap is not None else []) + list(range(L)) + ([len(trees) - 1] if c_cap is not None else [])
    for s in seq:
        for a in _written_order(trees[s]):
            position[a] = len(position)
    pairs = [tuple(sorted(p, key=position.get)) for p in bridges + ([(first, last)] if cyclic else [])]
    links = {}
    for k, (i, j) in enumerate(sorted(pairs, key=lambda p: (position[p[0]], position[p[1]]))):
        links.setdefault(i, []).append((f"%{91 + k}", j, True))
        links.setdefault(j, []).append((f"%{91 + k}", i, False))
    slots = [""] + [write(s, links) for s in range(L)] + [""]
    if n_cap is not None:
        slots[0] = write(L, links)
    if c_cap is not None:
        slots[-1] = write(len(trees) - 1, links)
    return slots, cyclic, len(pairs)


def _written_order(tree):
    out = []

    def walk(a):
        while a is not None:
            out.append(a)
            for k in tree.children[a]:
                walk(k)
            a = tree.tail.get(a)
    for a in tree.path:
        out.append(a)
        for k in tree.children[a]:
            walk(k)
    return out


def joined_canonical(slots):
    mol = Chem.MolFromSmiles("".join(slots))
    return None if mol is None else canonical(mol)


def decompose(smiles, min_residues=2):
    """Standardise, split, and assert the round trip; raises DecomposeError/StandardizeError/WriteError otherwise."""
    mol = standardize(smiles)
    reference = canonical(mol)
    error = "round trip mismatch"
    for flips in ((), (0,), (1,), (2,), (0, 1)):
        slots, cyclic, bridges = decompose_mol(mol, flips)
        if len(slots) - 2 < min_residues:
            raise DecomposeError("fewer residues than required")
        got = joined_canonical(slots)
        if got == reference:
            return Decomposition(slots, cyclic, bridges, reference)
        error = "joined string invalid" if got is None else "round trip mismatch"
        if "/" not in reference and "\\" not in reference:
            break
    raise DecomposeError(f"{error}: {''.join(slots)}")


FAILURES = (DecomposeError, StandardizeError, WriteError)
