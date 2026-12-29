"""Same molecule, differently written SMILES -> same slots? (otherwise the string comparison with the corpus would miss matches)"""
import json, random
from rdkit import Chem, RDLogger
from mac_peplm.inference.embedder import smiles_slots
from prepare_pepbench import CACHE
RDLogger.DisableLog("rdApp.*"); random.seed(0); n = bad = 0
for d in ("nc-cpp_pampa", "nc-hemolytic", "nc-antimicrobial"):
    c = json.loads((CACHE / f"{d}.json").read_text()); keys = [s for s in c["slots"] if s not in c["lost"]]
    for s in random.sample(keys, 60):
        t = Chem.MolToRandomSmilesVect(Chem.MolFromSmiles(s), 1, randomSeed=random.randrange(1 << 30))[0]; n += 1
        if smiles_slots(t) != c["slots"][s]: bad += 1; print(d, s[:100])
print("rewritten molecules", n, "with different slots", bad)
