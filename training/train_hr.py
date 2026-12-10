"""HR image expert: plain ResNet-50 at 448 x 448 px, cross-entropy, 5-fold CV x 4 seeds.

ResNet-50 (timm resnet50.tv_in1k, ImageNet-1k weights), classifier replaced by a linear layer 2048 -> 4, all layers
fine-tuned with the cross-entropy loss on the four grades. The only difference from the ResNet-50 baseline
(training/train_r50.py) is the input size (448 instead of 224 px).

Protocol identical to every other network: AdamW lr 1e-4 / wd 0.01, batch 16, cosine T_max 100, max 100 epochs, early
stopping on validation macro-F1 (patience 15), bf16, shared augmentation (common/ffr_augment.py), seeds 42 + s.

Input (environment variable FFR_INPUT):
  sq    cleaned square input, inputs_white448_sq.npz        -> TAG k5_cand_sq   (MAIN INPUT of the paper)
  pad   aspect-preserving padded input, inputs_white448_pad.npz -> TAG k5_cand_pad
  unset earlier SAM-only input, inputs_white448.npz         -> TAG k5_cand
Outputs: results/fold_results/<TAG>/hr_s<seed>/fold<f>/, results/predictions/<TAG>/,
  results/<TAG>/probs/hr_s<seed>_fold<f>.npz (all-image probs, y, tr/va/te), checkpoints/<TAG>/hr_s<seed>/fold<f>_best.pt
(Extracted from the original candidate-screening script phase2/train_cand.py, kind "hr"; the other screened candidates
are not part of this package. The tag name k5_cand is kept so that every downstream script finds the files.)
Usage: FFR_DATASET=<tam_boy|goz|solungac_bg> FFR_INPUT=sq python training/train_hr.py [--seeds 0 1 2 3] [--folds 0 1 2 3 4]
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
from sklearn.metrics import f1_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
from ffr_augment import POLICY, augment  # noqa: E402
from ffr_common import load_config, p, seed_everything, write_json  # noqa: E402
from ffr_metrics import compute_metrics  # noqa: E402

# FFR_INPUT=pad: aspect-preserving white-padded inputs from the full-resolution cleaned images
# (preprocessing/prepare_pad.py); results, checkpoints and logs go under <TAG>_pad
# FFR_INPUT=sq: full-frame squash of the same cleaned images (main input); outputs under <TAG>_sq
PAD = {"pad": "_pad", "sq": "_sq"}.get(os.environ.get("FFR_INPUT", ""), "")
TAG, BACKBONE = "k5_cand" + PAD, "resnet50.tv_in1k"
KINDS = ["hr"]
HR = ("hr",)
# settings block written to metrics.json by the original script (EMA / KD / ASAM values; not used by "hr")
SETTINGS = {"ema_decay": 0.998, "tau": 1.0, "kd_T": 2.0, "kd_w": 0.5, "rho": 0.5, "eta": 0.01}
LOG = None


def log(msg):
    line = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


class Data:
    def __init__(self, dev, hr):
        zw = np.load(p(f"cache/phase2/inputs_regions_white{PAD}.npz")); z0 = np.load(p("cache/phase2/inputs.npz"))
        self.rel = zw["rel_path"].tolist()
        assert z0["rel_path"].tolist() == self.rel
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)  # noqa: E731
        self.X = t(zw["whole224w"]).permute(0, 3, 1, 2).contiguous()
        if hr:
            zh = np.load(p(f"cache/phase2/inputs_white448{PAD}.npz")); assert zh["rel_path"].tolist() == self.rel
            self.X448 = t(zh["whole448w"]).permute(0, 3, 1, 2).contiguous()
        self.y = t(z0["label"]).long()
        self.idx = {r: i for i, r in enumerate(self.rel)}
        self.n = len(self.rel)


class R50(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.f = timm.create_model(BACKBONE, pretrained=True, num_classes=0, global_pool="")
        self.fc = nn.Linear(2048, n)

    def forward(self, x):
        g = self.f(x).float().mean((2, 3))
        return self.fc(g)


@torch.no_grad()
def predict(model, X, idx, norm):
    model.eval(); P = []
    for i in range(0, len(idx), 32):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            P.append(torch.softmax(model(norm(X[idx[i:i + 32]])).float(), 1))
    return torch.cat(P)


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
    X = data.X448 if kind in HR else data.X
    model = R50(n).to(dev)
    pc = model.f.pretrained_cfg
    mean = torch.tensor(pc["mean"], device=dev).view(1, 3, 1, 1); std = torch.tensor(pc["std"], device=dev).view(1, 3, 1, 1)
    norm = lambda x: (x.float() / 255.0 - mean) / std  # noqa: E731
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"], betas=tuple(tcfg["betas"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tcfg["scheduler_t_max"], eta_min=tcfg["scheduler_eta_min"])
    gen = torch.Generator().manual_seed(s); agen = torch.Generator().manual_seed(s + 1000)
    bs, max_ep = tcfg["batch_size"], 2 if smoke else tcfg["max_epochs"]
    patience = tcfg["early_stopping_patience"]
    best, bad, hist, t0 = {"f1": -1, "loss": 1e9, "ep": 0, "state": None}, 0, [], time.perf_counter()

    def loss_of(xb, yb):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = model(norm(xb)).float()
        return F.cross_entropy(lo, yb)

    for ep in range(1, max_ep + 1):
        model.train(); perm = tr[torch.randperm(len(tr), generator=gen).to(dev)]; tl = 0.0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) == 1:
                continue
            xb = augment(X[b], agen); yb = data.y[b]
            opt.zero_grad(set_to_none=True)
            loss = loss_of(xb, yb); loss.backward()
            opt.step(); tl += loss.item() * len(b)
        sched.step()
        pv = predict(model, X, va, norm)
        vf1 = f1_score(data.y[va].cpu().numpy(), pv.argmax(1).cpu().numpy(), average="macro", labels=list(range(n)), zero_division=0)
        vl = F.nll_loss(pv.clamp_min(1e-8).log(), data.y[va]).item()
        hist.append({"epoch": ep, "train_loss": tl / len(tr), "val_loss": vl, "val_macro_f1": vf1})
        if vf1 > best["f1"] + 1e-12 or (abs(vf1 - best["f1"]) <= 1e-12 and vl < best["loss"]):
            best.update(f1=vf1, loss=vl, ep=ep, state={k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}); bad = 0
        else:
            bad += 1
        if bad >= patience:
            break
    model.load_state_dict(best["state"])
    P = predict(model, X, torch.arange(data.n, device=dev), norm)
    probs = P[te].cpu().numpy(); yt = data.y[te].cpu().numpy(); yp = probs.argmax(1)
    met = compute_metrics(yt, yp, probs, classes)
    out = p(f"results/{TAG}/probs"); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{key}_fold{fold}.npz", probs=P.cpu().numpy(), y=data.y[:data.n].cpu().numpy(), tr=tr.cpu().numpy(),
                        va=va.cpu().numpy(), te=te.cpu().numpy())
    rp = [data.rel[i] for i in te.cpu().numpy()]
    pr = pd.DataFrame({"model": key, "fold": fold, "rel_path": rp, "true_label": yt, "pred_label": yp, "correct": yt == yp})
    for i, c in enumerate(classes):
        pr[f"prob_{c}"] = probs[:, i]
    pp = p(f"results/predictions/{TAG}/{key}_fold{fold}.csv"); pp.parent.mkdir(parents=True, exist_ok=True); pr.to_csv(pp, index=False)
    rdir.mkdir(parents=True, exist_ok=True); pd.DataFrame(hist).to_csv(rdir / "history.csv", index=False)
    ck = p(f"checkpoints/{TAG}/{key}/fold{fold}_best.pt"); ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best["state"], "kind": kind, "seed": seed, "fold": fold}, ck)
    write_json(rdir / "metrics.json", {
        "model_key": key, "kind": kind, "seed": s, "fold": fold, "k": TAG, "backbone": BACKBONE,
        "settings": SETTINGS, "input_size": int(X.shape[-1]), "best_epoch": best["ep"], "stopped_epoch": hist[-1]["epoch"],
        "best_val_macro_f1": best["f1"], "n_train": len(tr), "n_train_incl_synthetic": len(tr), "n_val": len(va), "n_test": len(te),
        "train_time_s": time.perf_counter() - t0, "augmentation": POLICY, "finished": dt.datetime.now().isoformat(),
        "test_metrics": met})
    (rdir / "DONE").write_text(dt.datetime.now().isoformat())
    log(f"{key} fold{fold} TEST F1m {met['f1_macro']:.4f} acc {met['accuracy']:.4f} Spoiled rec {met['recall__Spoiled']:.2f} "
        f"| val {best['f1']:.4f} ep {best['ep']} | {(time.perf_counter() - t0) / 60:.1f} min")
    del model, opt, best; torch.cuda.empty_cache()


def main():
    global TAG, LOG
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=["hr"], choices=KINDS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--smoke", action="store_true", help="2 epochs only, outputs under smoke_<TAG>")
    a = ap.parse_args()
    TAG = ("smoke_" if a.smoke else "") + TAG
    LOG = p(f"logs/{TAG}.log"); LOG.parent.mkdir(parents=True, exist_ok=True)
    cfg = load_config(); classes = cfg["data"]["classes"]
    assert classes == ["Very Fresh", "Fresh", "Near Spoiled", "Spoiled"], classes
    folds = pd.read_csv(p("results/splits/folds_k5.csv"))
    data = Data(torch.device("cuda"), bool(set(HR) & set(a.models)))
    log(f"=== start {TAG} models={a.models} seeds={a.seeds} folds={a.folds}")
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
