"""Same held-out natural peptides, same stage 2a masking: stage 1 model against the current stage 2a model. usage: forget.py CONFIG CKPT..."""
import sys, time, torch, yaml
from mac_peplm.data.dataset import Pretraining
from mac_peplm.model.backbone import MacConfig
from mac_peplm.model.heads import MacPepLM
from mac_peplm.training.trainer import evaluate
if __name__ == "__main__":
    t0 = time.time()
    torch.cuda.set_per_process_memory_fraction(0.25)  # never crowd out the training run
    torch.manual_seed(0)
    c = yaml.safe_load(open(sys.argv[1])); device = torch.device("cuda")
    data = Pretraining(seed=c["seed"], stage=c["stage"], mix={"natural": 1}, p1=c["p1"], p2=c["p2"], vocab=c.get("vocab"),
                       samples=c["samples_per_batch"], valid=True, max_tokens=c["max_tokens"])
    for path in sys.argv[2:]:
        s = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        m = MacPepLM(MacConfig(**(s.get("model_config") or vars(MacConfig(**s["config"].get("model", {})))))); m.load_state_dict(s["model"])
        r = evaluate(m.to(device), data, c["eval_batches"], device)
        print(path.split("/")[-2], "step", s["step"], {k: round(r[k], 3) for k in ("loss", "span", "mdlm", "acc_span", "acc_mdlm") if k in r}, "%.0f s" % (time.time() - t0), flush=True)
        del m, s; torch.cuda.empty_cache()
