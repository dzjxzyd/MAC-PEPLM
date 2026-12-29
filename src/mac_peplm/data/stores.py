"""Memory-mapped corpora: natural sequences as residue codes, modified peptides as '|'-joined slot strings plus descriptors."""
import numpy as np

from .sources import BUILT


class NaturalStore:
    def __init__(self, root=BUILT):
        self.codes = np.memmap(root / "natural.bin", np.uint8, "r")
        self.off = np.load(root / "natural.off.npy", mmap_mode="r")

    def __len__(self):
        return len(self.off) - 1

    def __getitem__(self, i):
        return self.codes[self.off[i]:self.off[i + 1]]


class ModStore:
    def __init__(self, name, root=BUILT):
        self.text = np.memmap(root / f"{name}.bin", np.uint8, "r")
        self.off = np.load(root / f"{name}.off.npy", mmap_mode="r")
        self.desc = np.load(root / f"{name}.desc.npy", mmap_mode="r")

    def __len__(self):
        return len(self.off) - 1

    def __getitem__(self, i):
        return bytes(self.text[self.off[i]:self.off[i + 1]]).decode().split("|")


def write_mod_store(name, slot_lists, desc, root=BUILT):
    blobs = ["|".join(s).encode() for s in slot_lists]
    np.frombuffer(b"".join(blobs), np.uint8).tofile(root / f"{name}.bin")
    np.save(root / f"{name}.off.npy", np.concatenate([[0], np.cumsum([len(b) for b in blobs])]).astype(np.int64))
    np.save(root / f"{name}.desc.npy", np.asarray(desc, np.float32))
