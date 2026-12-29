"""L = L_span + L_mdlm + 0.10 L_mtr + 0.05 L_align (spec 5)."""
import torch
import torch.nn.functional as F

A, B, VIEW_A, VIEW_B = 0, 1, 2, 3                        # sample branches
W_MTR, W_ALIGN = 0.10, 0.05


def alignment_loss(va, vb, temperature=0.1):
    """Contrastive form of the alignment term: every residue has to find its own other view among all residues of the batch.
    Pulling pairs together without negatives collapsed twice: the plain cosine of the spec was met by one constant vector shared by all
    residues (random pairs at 0.997), the centred cosine by a single direction holding 98.6 % of the variance. Here both cost log N.
    Also returned for monitoring: cosine of true pairs, cosine of random pairs, retrieval rate, effective number of dimensions."""
    zero = va.new_zeros(())
    if len(va) < 4:
        return va.sum() * 0, {"cos_pair": zero, "cos_random": zero, "align_hit": zero, "slot_dims": zero}
    with torch.autocast(va.device.type, enabled=False):
        x, y = F.normalize(va.float(), dim=-1), F.normalize(vb.float(), dim=-1)
        s = x @ y.T
        own = torch.arange(len(x), device=x.device)
        loss = (F.cross_entropy(s / temperature, own) + F.cross_entropy(s.T / temperature, own)) / 2
        with torch.no_grad():
            n = len(x)
            c = va.float() - va.float().mean(0)
            g = c.T @ c if n > c.shape[1] else c @ c.T
            extra = {"cos_pair": s.diagonal().mean(), "cos_random": (s.sum() - s.diagonal().sum()) / (n * (n - 1)),
                     "align_hit": (s.argmax(1) == own).float().mean(), "slot_dims": g.trace() ** 2 / g.pow(2).sum().clamp(min=1e-30)}
    return loss, extra


def pretraining_loss(model, b):
    """One packed batch holds span samples, diffusion samples and the unmasked view pairs, so a single forward serves all terms."""
    hidden = model.encode(b)
    keep = b["labels"] >= 0
    logits = model.lm_head(hidden[keep]).float()
    ce = F.cross_entropy(logits, b["labels"][keep], reduction="none")
    seq = b["seq"][keep]
    branch = b["branch"][seq]
    span = ce[branch == A].mean()
    n = b["n_seq"]
    # Spec 5.2: per-sample mean over the masked tokens, times 1/t. (The unbiased ELBO would divide by the maskable length instead.)
    total = ce.new_zeros(n).index_add(0, seq, ce)
    count = ce.new_zeros(n).index_add(0, seq, torch.ones_like(ce))
    is_b = b["branch"] == B
    mdlm = (total[is_b] / count[is_b].clamp(min=1) / b["t"][is_b]).mean()

    slots = model.slots(hidden, b)
    target = b["desc"]
    use = b["use_desc"]
    pred = model.mtr(model.pooled(slots, b)[use]).float()
    ok = torch.isfinite(target[use])
    mtr = F.smooth_l1_loss(pred[ok], target[use][ok])

    va, vb = slots[b["align_a"]], slots[b["align_b"]]
    align, extra = alignment_loss(va, vb)
    loss = span + mdlm + W_MTR * mtr + W_ALIGN * align
    with torch.no_grad():
        top = logits.argmax(-1) == b["labels"][keep]
        log = {"loss": loss, "span": span, "mdlm": mdlm, "mtr": mtr, "align": align, **extra, "acc_span": top[branch == A].float().mean(),
               "acc_mdlm": top[branch == B].float().mean()}
    return loss, {k: v.detach().float() for k, v in log.items()}
