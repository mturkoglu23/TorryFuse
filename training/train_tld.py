"""TLD measurement expert (and two Torrymeter-supervised variants): ResNet-50 at 224 px trained on the measured
Torrymeter reading, 5-fold CV x 4 seeds.

Every image has its Torrymeter reading t in {2..15} (cache/phase2/inputs.npz "torrymeter"; bands: Very Fresh 12-15,
Fresh 7-11, Near Spoiled 4-6, Spoiled 2-3). Both models output a distribution over the 14 levels, from which
  4-class probabilities = sum of the level probabilities inside each band,
  binary (unmarketable)  = P(Near Spoiled) + P(Spoiled),
  Torrymeter estimate    = expected level.
Variants (key_s<seed>), all settings fixed before the experiment (no tuning on the results):
  tld      14-way softmax; loss = KL(Gaussian soft label around t, sigma 1 | p) + CE(log band probabilities, class)
  tld_ord  13 ordinal thresholds P(t > k), k = 2..14, each a binary task over ALL images (BCE), made monotone by a
           cumulative minimum; loss = mean BCE + CE(log band probabilities, class)
  reg      plain Torrymeter regression: one output t_hat = 8.5 + 6.5 * z, loss = MSE((t_hat - t) / 6.5) only (no class
           loss). Level probabilities = Normal(t_hat, sigma 1) integrated over [k - 0.5, k + 0.5] (open ends), so the
           class is the band containing t_hat (boundaries 3.5 / 6.5 / 11.5); Torrymeter estimate = t_hat clipped to 2..15
tld is the TLD expert of TorryFuse; tld_ord and reg are only needed for Table S1 (earlier SAM-only input).
The ResNet-50 baseline is r50 of training/train_r50.py (same folds, seeds and protocol).

Protocol identical to every earlier run: resnet50.tv_in1k, AdamW lr 1e-4 / wd 0.01, batch 16, cosine T_max 100,
max 100 epochs, early stopping on validation 4-class macro-F1 (patience 15), bf16, shared augmentation, seeds 42 + s.
Input (environment variable FFR_INPUT): sq = cleaned square input (main, TAG k5_tld_sq), pad = padded input
(TAG k5_tld_pad), unset = earlier SAM-only input (TAG k5_tld).
Outputs: results/fold_results/<TAG>/<key>/fold<f>/{metrics.json, history.csv, DONE},
  results/predictions/<TAG>/<key>_fold<f>.csv, results/<TAG>/probs/<key>_fold<f>.npz (all images: 4-class probs,
  level probs, Torrymeter estimate), checkpoints/<TAG>/<key>/fold<f>_best.pt
Usage: FFR_DATASET=<tam_boy|goz|solungac_bg> FFR_INPUT=sq python training/train_tld.py --models tld
       [--seeds 0 1 2 3] [--folds 0 1 2 3 4]
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
from ffr_augment import POLICY, augment  # noqa: E402
from ffr_common import load_config, p, seed_everything, write_json  # noqa: E402
from ffr_metrics import compute_metrics  # noqa: E402

# FFR_INPUT=pad: aspect-preserving white-padded inputs from the full-resolution cleaned images (preprocessing/prepare_pad.py);
# results, checkpoints and logs go under <TAG>_pad
# FFR_INPUT=sq: full-frame squash of the same cleaned images (main input); outputs under <TAG>_sq
PAD = {"pad": "_pad", "sq": "_sq"}.get(os.environ.get("FFR_INPUT", ""), "")
TAG, BACKBONE = "k5_tld" + PAD, "resnet50.tv_in1k"
LEVELS = torch.arange(2, 16).float()                       # 14 Torrymeter levels
BAND = torch.tensor([0 if t >= 12 else 1 if t >= 7 else 2 if t >= 4 else 3 for t in range(2, 16)])  # level -> class
SIGMA = 1.0
LOG = None


def log(msg):
    line = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


class Data:
    def __init__(self, dev):
        zw = np.load(p(f"cache/phase2/inputs_regions_white{PAD}.npz")); z0 = np.load(p("cache/phase2/inputs.npz"))
        self.rel = zw["rel_path"].tolist()
        assert z0["rel_path"].tolist() == self.rel
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)  # noqa: E731
        self.X = t(zw["whole224w"]).permute(0, 3, 1, 2).contiguous()
        self.y = t(z0["label"]).long()
        self.t = t(z0["torrymeter"]).float()
        assert (BAND.to(dev)[(self.t - 2).long()] == self.y).all(), "Torrymeter value outside its class band"
        self.idx = {r: i for i, r in enumerate(self.rel)}


class TLD(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.f = timm.create_model(BACKBONE, pretrained=True, num_classes=0, global_pool="")
        self.fc = nn.Linear(2048, {"tld": 14, "tld_ord": 13, "reg": 1}[kind])

    def forward(self, x):
        return self.fc(self.f(x).float().mean((2, 3)))


def t_hat(logits):
    return 8.5 + 6.5 * logits[:, 0]


def level_probs(logits, kind):
    """Distribution over the 14 levels (B x 14)."""
    if kind == "tld":
        return torch.softmax(logits, 1)
    if kind == "reg":
        edges = torch.arange(2.5, 15.0, device=logits.device)            # 13 inner edges 2.5..14.5
        cdf = torch.distributions.Normal(t_hat(logits)[:, None], SIGMA).cdf(edges[None])
        one, zero = torch.ones_like(cdf[:, :1]), torch.zeros_like(cdf[:, :1])
        return (torch.cat([cdf, one], 1) - torch.cat([zero, cdf], 1)).clamp_min(0)
    gt = torch.cummin(torch.sigmoid(logits), 1).values                  # P(t > k), k = 2..14, monotone
    one, zero = torch.ones_like(gt[:, :1]), torch.zeros_like(gt[:, :1])
    return (torch.cat([one, gt], 1) - torch.cat([gt, zero], 1)).clamp_min(0)


def class_probs(pl):
    return torch.stack([pl[:, BAND.to(pl.device) == c].sum(1) for c in range(4)], 1)


def loss_fn(logits, y, t, kind):
    logits = logits.float(); lv = LEVELS.to(logits.device)
    if kind == "reg":
        return F.mse_loss((t_hat(logits) - t) / 6.5, torch.zeros_like(t))
    pl = level_probs(logits, kind)
    ce = F.nll_loss(class_probs(pl).clamp_min(1e-6).log(), y)
    if kind == "tld_ord":
        tgt = (t[:, None] > lv[None, :13]).float()
        return F.binary_cross_entropy_with_logits(logits, tgt) + ce
    soft = torch.exp(-0.5 * ((lv[None] - t[:, None]) / SIGMA) ** 2); soft = soft / soft.sum(1, keepdim=True)
    return F.kl_div(F.log_softmax(logits, 1), soft, reduction="batchmean") + ce


@torch.no_grad()
def predict(model, X, idx, norm):
    model.eval(); L = []
    for i in range(0, len(idx), 32):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            L.append(model(norm(X[idx[i:i + 32]])).float())
    L = torch.cat(L); pl = level_probs(L, model.kind)
    te = t_hat(L).clamp(2, 15) if model.kind == "reg" else (pl * LEVELS.to(pl.device)).sum(1)
    return class_probs(pl), pl, te


def train_one(kind, seed, fold, data, folds, cfg, classes, smoke):
    key = f"{kind}_s{seed}"
    rdir = p(f"results/fold_results/{TAG}/{key}/fold{fold}")
    if (rdir / "DONE").exists():
        log(f"skip {key} fold{fold}: done"); return
    tcfg = cfg["training"]; dev = data.y.device; n = len(classes)
    s = tcfg["seed"] + seed; seed_everything(s, tcfg["deterministic"])
    d = folds[folds.fold == fold]
    pick = lambda r: torch.tensor([data.idx[x] for x in d.loc[d.role == r, "rel_path"]], device=dev)  # noqa: E731
    tr, va, te = pick("train"), pick("val"), pick("test")
    model = TLD(kind).to(dev)
    pc = model.f.pretrained_cfg
    mean = torch.tensor(pc["mean"], device=dev).view(1, 3, 1, 1); std = torch.tensor(pc["std"], device=dev).view(1, 3, 1, 1)
    norm = lambda x: (x.float() / 255.0 - mean) / std  # noqa: E731
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"], betas=tuple(tcfg["betas"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tcfg["scheduler_t_max"], eta_min=tcfg["scheduler_eta_min"])
    gen = torch.Generator().manual_seed(s); agen = torch.Generator().manual_seed(s + 1000)
    bs, max_ep = tcfg["batch_size"], 2 if smoke else tcfg["max_epochs"]
    best, bad, hist, t0 = {"f1": -1, "loss": 1e9, "ep": 0, "state": None}, 0, [], time.perf_counter()
    for ep in range(1, max_ep + 1):
        model.train(); perm = tr[torch.randperm(len(tr), generator=gen).to(dev)]; tl = 0.0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) == 1:
                continue
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = model(norm(augment(data.X[b], agen)))
            loss = loss_fn(lo, data.y[b], data.t[b], kind)
            loss.backward(); opt.step(); tl += loss.item() * len(b)
        sched.step()
        pv, _, _ = predict(model, data.X, va, norm)
        vf1 = f1_score(data.y[va].cpu().numpy(), pv.argmax(1).cpu().numpy(), average="macro", labels=list(range(n)), zero_division=0)
        vl = F.nll_loss(pv.clamp_min(1e-8).log(), data.y[va]).item()
        hist.append({"epoch": ep, "train_loss": tl / len(tr), "val_loss": vl, "val_macro_f1": vf1})
        if vf1 > best["f1"] + 1e-12 or (abs(vf1 - best["f1"]) <= 1e-12 and vl < best["loss"]):
            best.update(f1=vf1, loss=vl, ep=ep, state={k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}); bad = 0
        else:
            bad += 1
        if bad >= tcfg["early_stopping_patience"]:
            break
    model.load_state_dict(best["state"])
    allidx = torch.arange(len(data.y), device=dev)
    P, PL, TE = predict(model, data.X, allidx, norm)
    probs = P[te].cpu().numpy(); yt = data.y[te].cpu().numpy(); yp = probs.argmax(1)
    met = compute_metrics(yt, yp, probs, classes)
    tt, tp_ = data.t[te].cpu().numpy(), TE[te].cpu().numpy()
    met["torry_mae"] = float(np.abs(tp_ - tt).mean()); met["torry_spearman"] = float(spearmanr(tp_, tt)[0])
    out = p(f"results/{TAG}/probs"); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{key}_fold{fold}.npz", probs=P.cpu().numpy(), level_probs=PL.cpu().numpy(),
                        torry_pred=TE.cpu().numpy(), torry=data.t.cpu().numpy(), y=data.y.cpu().numpy(),
                        tr=tr.cpu().numpy(), va=va.cpu().numpy(), te=te.cpu().numpy())
    rp = [data.rel[i] for i in te.cpu().numpy()]
    pr = pd.DataFrame({"model": key, "fold": fold, "rel_path": rp, "true_label": yt, "pred_label": yp, "correct": yt == yp,
                       "torrymeter": tt, "torrymeter_pred": tp_})
    for i, c in enumerate(classes):
        pr[f"prob_{c}"] = probs[:, i]
    pp = p(f"results/predictions/{TAG}/{key}_fold{fold}.csv"); pp.parent.mkdir(parents=True, exist_ok=True); pr.to_csv(pp, index=False)
    rdir.mkdir(parents=True, exist_ok=True); pd.DataFrame(hist).to_csv(rdir / "history.csv", index=False)
    ck = p(f"checkpoints/{TAG}/{key}/fold{fold}_best.pt"); ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best["state"], "kind": kind, "seed": seed, "fold": fold}, ck)
    write_json(rdir / "metrics.json", {
        "model_key": key, "kind": kind, "sigma": SIGMA, "seed": s, "fold": fold, "k": TAG, "backbone": BACKBONE,
        "n_params": sum(t.numel() for t in model.parameters()), "best_epoch": best["ep"], "stopped_epoch": hist[-1]["epoch"],
        "best_val_macro_f1": best["f1"], "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "train_time_s": time.perf_counter() - t0, "augmentation": POLICY, "finished": dt.datetime.now().isoformat(),
        "test_metrics": met})
    (rdir / "DONE").write_text(dt.datetime.now().isoformat())
    log(f"{key} fold{fold} TEST F1m {met['f1_macro']:.4f} acc {met['accuracy']:.4f} Spoiled rec {met['recall__Spoiled']:.2f} "
        f"MAE {met['torry_mae']:.2f} rho {met['torry_spearman']:.3f} | val {best['f1']:.4f} ep {best['ep']} | "
        f"{(time.perf_counter() - t0) / 60:.1f} min")
    del model, opt, best; torch.cuda.empty_cache()


def main():
    global TAG, LOG
    ap = argparse.ArgumentParser(description=" ".join(__doc__.split(chr(10) * 2)[0].split()))
    ap.add_argument("--models", nargs="+", required=True, choices=["tld", "tld_ord", "reg"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--smoke", action="store_true", help="2 epochs only, outputs under smoke_<TAG>")
    a = ap.parse_args()
    TAG = ("smoke_" if a.smoke else "") + TAG
    LOG = p(f"logs/{TAG}.log"); LOG.parent.mkdir(parents=True, exist_ok=True)
    cfg = load_config(); classes = cfg["data"]["classes"]
    assert classes == ["Very Fresh", "Fresh", "Near Spoiled", "Spoiled"], classes
    folds = pd.read_csv(p("results/splits/folds_k5.csv"))
    data = Data(torch.device("cuda"))
    log(f"=== start {TAG} models={a.models} seeds={a.seeds} folds={a.folds} sigma={SIGMA}")
    for kind in a.models:
        for s in a.seeds:
            for f in a.folds:
                try:
                    train_one(kind, s, f, data, folds, cfg, classes, a.smoke)
                except Exception:
                    log(f"FAILED {kind}_s{s} fold{f}: {traceback.format_exc()}"); torch.cuda.empty_cache()
    log("=== finished")


if __name__ == "__main__":
    main()
