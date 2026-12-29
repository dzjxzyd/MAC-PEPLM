"""Deterministic packed batches: batch k depends only on (seed, stage, k), so training resumes exactly where it stopped."""
import zlib

import numpy as np
import torch

from ..chem.canonical_monomers import AA_ORDER, AA_SMILES
from ..chem.descriptors import NAMES, natural_descriptors, transform
from ..tokenizer.dynamic_unzip import augment, canvas
from ..tokenizer.tokenizer import MacTokenizer
from ..tokenizer.vocab import _BRIDGE, split_bridges
from ..training.losses import A, B, VIEW_A, VIEW_B
from ..training.masking import Masker, stratified_t
from .sources import BUILT
from .stores import ModStore, NaturalStore

N_VALID_NATURAL, N_VALID_REAL, N_VALID_VIRTUAL = 20000, 2000, 2000
VARIANTS = 256
VIEW_DROPOUT = (0.15, 0.3, 0.6, 1.0)                    # view B: from mostly motifs to fully atomised, equally often


class Encoder:
    """Slot tokenisation with up to 256 cached BPE-dropout variants per string (the draw itself is the slow part). Variant j of a
    string is seeded by the string and j, so it does not depend on the worker or on what was encoded before."""

    def __init__(self, tok, dropout):
        self.tok, self.dropout = tok, dropout
        self.pool = {}
        self.aa_text = [AA_SMILES[a] for a in AA_ORDER]

    def chem(self, text, rng):
        out = []
        for seg in split_bridges(text):
            if _BRIDGE.fullmatch(seg):
                out.append(self.tok.id[seg])
            elif not self.dropout:
                out.extend(self.tok.encode_chem(seg))
            else:
                key = seg, int(rng.integers(VARIANTS))
                ids = self.pool.get(key)
                if ids is None:
                    ids = self.tok.encode_chem(seg, self.dropout, np.random.default_rng([zlib.crc32(seg.encode()), key[1]]))
                    if len(self.pool) < 300000:
                        self.pool[key] = ids
                out.extend(ids)
        return out

    def natural(self, codes, p1, rng):
        tok, out = self.tok, [[self.tok.n_cap[""]]]
        flags = rng.random(len(codes)) < p1
        for c, u in zip(codes.tolist(), flags.tolist()):
            out.append([tok.open, *self.chem(self.aa_text[c], rng), tok.close] if u else [tok.first_aa + c])
        out.append([tok.c_cap["O"]])
        return out

    def slots(self, slots, p1, rng):
        tok, out, last = self.tok, [], len(slots) - 1
        for i, s in enumerate(slots):
            m = tok.macro(s, i, last)
            if m is None or (0 < i < last and rng.random() < p1):
                out.append([tok.open, *self.chem(s, rng), tok.close])
            else:
                out.append([m])
        return out


class Pretraining(torch.utils.data.Dataset):
    """mix: {"natural": w, "virtual": w, "real": w}. __getitem__(k) builds the k-th micro-batch."""

    def __init__(self, stage, seed, mix, p1, p2, samples, vocab=None, align_share=0.15, valid=False, root=BUILT, limit=None, max_tokens=None):
        self.stage, self.seed, self.p1, self.p2, self.n = stage, seed, p1, p2, samples
        self.align_share, self.valid, self.max_tokens = align_share, valid, max_tokens
        self.tok = MacTokenizer(vocab or root / "vocab.json")
        self.masker = Masker(self.tok)
        self.natural, self.mods = NaturalStore(root), {k: ModStore(k, root) for k in ("virtual", "real") if mix.get(k)}
        stats = np.load(root / "descriptor_stats.npz")
        self.W, self.mean, self.std = stats["W"], stats["mean"], stats["std"]
        held = {"natural": N_VALID_NATURAL, "real": N_VALID_REAL, "virtual": N_VALID_VIRTUAL}
        self.range = {}
        for k, w in mix.items():
            if w:
                n = len(self.natural) if k == "natural" else len(self.mods[k])
                lo, hi = (0, held[k]) if valid else (held[k], n)
                self.range[k] = (lo, min(hi, lo + (limit or {}).get(k, n)))
        self.names = list(self.range)
        self.share = np.array([mix[k] for k in self.names], float)
        self.share /= self.share.sum()
        self.order, self.enc = {}, None

    def _index(self, name, position):
        """Shuffled pass over a source; a new permutation starts after every complete pass."""
        lo, hi = self.range[name]
        size = hi - lo
        epoch, at = divmod(position, size)
        key = name, epoch
        if key not in self.order:
            for old in [k for k in self.order if k[0] == name and k[1] < epoch - 1]:
                del self.order[old]
            self.order[key] = np.random.default_rng([self.seed, self.stage, self.names.index(name), epoch]).permutation(size).astype(np.int32)
        return lo + int(self.order[key][at])

    def __getitem__(self, k):
        if self.enc is None:
            self.enc = Encoder(self.tok, self.p2)
            self.views = [Encoder(self.tok, d) for d in VIEW_DROPOUT]
            self.plain = Encoder(self.tok, 0.0)
        rng = np.random.default_rng([self.seed, self.stage, k, int(self.valid)])
        per = np.floor(self.share * self.n).astype(int)
        per[np.argmax(self.share)] += self.n - per.sum()
        samples = []
        for name, c in zip(self.names, per):
            samples += [(name, self._index(name, k * int(c) + j)) for j in range(int(c))]
        samples = [samples[i] for i in rng.permutation(len(samples))]
        half = len(samples) // 2
        ts = stratified_t(len(samples) - half, rng)
        n_align = round(self.align_share * len(samples))
        rows, desc, views = [], [], []
        for i, (name, idx) in enumerate(samples):
            if name == "natural":
                codes = self.natural[idx]
                ids = self.enc.natural(codes, self.p1, rng)
                desc.append(natural_descriptors(codes, self.W))
                raw = codes
            else:
                raw = self.mods[name][idx]
                raw = augment(raw, rng)
                ids = self.enc.slots(raw, self.p1, rng)
                desc.append(self.mods[name].desc[idx])
            if i < half:
                x, r, l, s = self.tok.assemble(ids)
                x, y = self.masker.span(x, ids, rng)
                rows.append((x, r, l, s, y, len(ids), A, 1.0))
            else:
                ids = canvas(ids, self.tok, rng)
                x, r, l, s = self.tok.assemble(ids)
                t = float(ts[i - half])
                x, y, s = self.masker.diffusion(x, r, s, ids, t, rng)
                rows.append((x, r, l, s, y, len(ids), B, t))
            if i % max(1, len(samples) // max(n_align, 1)) == 0 and len(views) < 2 * n_align:
                a = self.plain.natural(raw, 0, rng) if name == "natural" else self.plain.slots(raw, 0, rng)
                view = self.views[int(np.random.default_rng([self.seed, self.stage, k, int(self.valid), i]).integers(len(self.views)))]
                b = view.natural(raw, 0.5, rng) if name == "natural" else view.slots(raw, 0.5, rng)
                changed = [j for j, (u, v) in enumerate(zip(a, b)) if len(u) == 1 and len(v) > 1]
                for ids, br in ((a, VIEW_A), (b, VIEW_B)):
                    x, r, l, s = self.tok.assemble(ids)
                    views.append((x, r, l, s, np.full(len(x), -100, np.int64), len(ids), br, 1.0, changed))
        return self._collate(rows, views, desc)

    def _collate(self, rows, views, desc):
        if self.max_tokens:                              # memory guard: drop trailing main samples of an unusually long batch
            size = np.cumsum([len(r[0]) for r in rows]) + sum(len(v[0]) for v in views)
            while size[len(rows) - 1] > self.max_tokens and len(rows) > 8:
                j = len(rows) - 1 if len(rows) % 2 else next(i for i in range(len(rows)) if rows[i][6] == A)
                rows, desc = rows[:j] + rows[j + 1:], desc[:j] + desc[j + 1:]
                size = np.cumsum([len(r[0]) for r in rows]) + sum(len(v[0]) for v in views)
        everything = rows + [v[:8] for v in views]
        b = pack(everything, self.tok)
        b["branch"] = torch.tensor([r[6] for r in everything])
        b["t"] = torch.tensor([r[7] for r in everything], dtype=torch.float32)
        z = np.full((len(everything), len(NAMES)), np.nan, np.float32)
        z[:len(rows)] = np.clip((transform(np.stack(desc)) - self.mean) / self.std, -6, 6)
        b["desc"] = torch.from_numpy(z)
        b["use_desc"] = (b["branch"] == A) | ((b["branch"] == B) & (b["t"] <= 0.25))
        first = np.concatenate([[0], np.cumsum([r[5] for r in everything])])
        a_ids, b_ids = [], []
        for j in range(0, len(views), 2):
            u = len(rows) + j
            a_ids += [first[u] + c for c in views[j][8]]
            b_ids += [first[u + 1] + c for c in views[j][8]]
        b["align_a"], b["align_b"] = torch.tensor(a_ids, dtype=torch.long), torch.tensor(b_ids, dtype=torch.long)
        return b


def pack(rows, tok):
    """rows of (input_ids, r, l, s, labels, n_slots, ...) -> flat tensors with cu_seqlens and slot bookkeeping."""
    lengths = [len(r[0]) for r in rows]
    cat = [torch.from_numpy(np.concatenate([r[j] for r in rows]).astype(np.int64)) for j in range(5)]
    seq = np.repeat(np.arange(len(rows)), lengths)
    n_slots = np.array([r[5] for r in rows])
    first = np.concatenate([[0], np.cumsum(n_slots)])
    ids, r = cat[0].numpy(), cat[1].numpy()
    outside = (ids == tok.bos) | (ids == tok.eos) | (ids == tok.sep) | (ids == tok.pad)
    slot = np.where(outside, 0, first[seq] + r - 1)
    return {"input_ids": cat[0], "r_idx": cat[1], "l_idx": cat[2], "s_idx": cat[3], "labels": cat[4], "seq": torch.from_numpy(seq),
            "slot": torch.from_numpy(slot), "valid": torch.from_numpy(~outside & (ids != tok.noop)), "n_slots": int(first[-1]),
            "slot_owner": torch.from_numpy(np.repeat(np.arange(len(rows)), n_slots)), "n_seq": len(rows),
            "cu_seqlens": torch.from_numpy(np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32))}


def encode_batch(tok, slot_lists):
    """Unmasked, unaugmented batch for embeddings and fine-tuning (p1 = p2 = 0)."""
    rows = []
    for slots in slot_lists:
        ids = tok.slot_tokens(slots)
        x, r, l, s = tok.assemble(ids)
        rows.append((x, r, l, s, np.full(len(x), -100, np.int64), len(ids)))
    return pack(rows, tok)


def to_device(b, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in b.items()}
