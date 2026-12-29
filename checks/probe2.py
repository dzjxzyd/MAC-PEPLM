"""Frozen ridge probe of one checkpoint on both PAMPA splits. Same numbers as probe.py, but every molecule is embedded once
and the slots and the Morgan+RDKit baseline are cached. usage: probe2.py CKPT (model.pt or a running stage's last.pt)"""
import json, pathlib, sys, time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
import numpy as np, torch
from sklearn.metrics import r2_score
from gate_m4 import bootstrap, fingerprints, ridge_predict
from mac_peplm.data.sources import BUILT
from mac_peplm.inference.downstream import permeability_data, slot_table
from mac_peplm.inference.embedder import embed
from mac_peplm.model.backbone import MacConfig
from mac_peplm.model.heads import MacPepLM
from mac_peplm.tokenizer.tokenizer import MacTokenizer
CACHE = pathlib.Path("/workspace/diag/probe_cache")
TASKS = ("permeability_pampa_random", "permeability_pampa_scaffold")


def chunks(x, n):
    return [x[i::n] for i in range(n)]


if __name__ == "__main__":
    t0 = time.time()
    CACHE.mkdir(exist_ok=True)
    data = {t: permeability_data(t) for t in TASKS}
    smiles = list(dict.fromkeys(s for d in data.values() for s in d[0] + d[4]))
    slots, base = CACHE / "slots.json", {t: CACHE / f"{t}.npy" for t in TASKS}
    if not (slots.exists() and all(p.exists() for p in base.values())):
        with Pool(4) as pool:
            table = {k: v for part in pool.map(slot_table, chunks(smiles, 4)) for k, v in part.items()}
            parts = chunks(smiles, 4)
            fp = {s: row for part, rows in zip(parts, pool.map(fingerprints, parts)) for s, row in zip(part, rows)}
        slots.write_text(json.dumps(table))

        def baseline(t):
            tr_s, tr_y, _, _, te_s, _ = data[t]
            np.save(base[t], ridge_predict(np.stack([fp[s] for s in tr_s]), tr_y, np.arange(len(tr_y)), np.stack([fp[s] for s in te_s])))
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(baseline, TASKS))
        print("cache built %.0f s" % (time.time() - t0), flush=True)
    table = json.loads(slots.read_text())
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.2)  # never crowd out the training run
    state = torch.load(sys.argv[1], map_location="cpu", weights_only=True, mmap=True)
    model = MacPepLM(MacConfig(**(state.get("model_config") or vars(MacConfig(**state["config"].get("model", {}))))))
    model.load_state_dict(state["model"])
    step = state["step"]
    E = embed(model.to(device).eval(), MacTokenizer(BUILT / "vocab.json"), [table[s] for s in smiles], device).numpy()
    peak = torch.cuda.max_memory_reserved() / 2 ** 30
    del model, state
    torch.cuda.empty_cache()
    E = dict(zip(smiles, E))

    def probe(t):
        tr_s, tr_y, _, _, te_s, te_y = data[t]
        p = ridge_predict(np.stack([E[s] for s in tr_s]), tr_y, np.arange(len(tr_y)), np.stack([E[s] for s in te_s]))
        b = np.load(base[t])
        lo, hi = bootstrap(te_y, p, b)
        return "%-28s probe R2 %.3f | Morgan+RDKit ridge %.3f | difference %+.3f [%.3f, %.3f]" % (t, r2_score(te_y, p), r2_score(te_y, b), r2_score(te_y, p) - r2_score(te_y, b), lo, hi)
    print("step", step, sys.argv[1])
    with ThreadPoolExecutor(2) as ex:
        print(*ex.map(probe, TASKS), sep="\n")
    print("%.0f s, peak %.1f GB" % (time.time() - t0, peak), flush=True)
