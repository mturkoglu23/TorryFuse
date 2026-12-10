"""ResNet-50 baseline (224 px, cross-entropy), 5-fold CV x 4 seeds.

Plain ResNet-50 (timm resnet50.tv_in1k, ImageNet-1k weights) with its classifier replaced by a linear layer 2048 -> 4,
trained with the cross-entropy loss on the four grades.

Protocol (shared by every network of the paper): AdamW lr 1e-4 / wd 0.01, batch 16, cosine T_max 100, max 100 epochs,
early stopping on validation macro-F1 (patience 15, ties broken by validation loss), bf16 autocast, shared
augmentation (common/ffr_augment.py), folds from results/splits/folds_k5.csv, seeds 42 + s.

Input (environment variable FFR_INPUT):
  sq    cleaned square input (preprocessing/prepare_pad.py --sq)  -> TAG k5_m5_sq   (MAIN INPUT of the paper)
  pad   aspect-preserving padded input (preprocessing/prepare_pad.py)  -> TAG k5_m5_pad
  unset earlier SAM-only input (preprocessing/prepare_view.py)  -> TAG k5_m5 (Table S1 and the reference row of
        fusion/fusion_struct.py)
Outputs:
  results/fold_results/<TAG>/r50_s<seed>/fold<f>/{metrics.json, history.csv, DONE}
  results/predictions/<TAG>/r50_s<seed>_fold<f>.csv
  results/<TAG>/probs/r50_s<seed>_fold<f>.npz   (all-image probs, y, tr/va/te index arrays)
  checkpoints/<TAG>/r50_s<seed>/fold<f>_best.pt
(The tag name k5_m5 is kept from the original project so that every downstream script finds the files.)
Usage: FFR_DATASET=<tam_boy|goz|solungac_bg> FFR_INPUT=sq python training/train_r50.py [--seeds 0 1 2 3] [--folds 0 1 2 3 4]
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

# FFR_INPUT=sq / pad: cleaned full-resolution inputs (preprocessing/prepare_pad.py); results under <TAG>_sq / <TAG>_pad
PAD = {"pad": "_pad", "sq": "_sq"}.get(os.environ.get("FFR_INPUT", ""), "")
TAG, BACKBONE = "k5_m5" + PAD, "resnet50.tv_in1k"
VARIANTS = ("r50",)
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
        self.dev = dev
        self.y = t(z0["label"]).long()
        self.idx = {r: i for i, r in enumerate(self.rel)}


class R50(nn.Module):
    """ResNet-50 + class head (same module names as the original M5 class with no indicator head)."""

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
            lo = model(norm(X[idx[i:i + 32]]))
        P.append(torch.softmax(lo.float(), 1))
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
    model = R50(n).to(dev)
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
            loss = F.cross_entropy(lo.float(), data.y[b])
            loss.backward(); opt.step(); tl += loss.item() * len(b)
        sched.step()
        pv = predict(model, data.X, va, norm)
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
    P = predict(model, data.X, allidx, norm)
    probs = P[te].cpu().numpy(); yt = data.y[te].cpu().numpy(); yp = probs.argmax(1)
    met = compute_metrics(yt, yp, probs, classes)
    out = p(f"results/{TAG}/probs"); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{key}_fold{fold}.npz", probs=P.cpu().numpy(), y=data.y.cpu().numpy(), tr=tr.cpu().numpy(),
                        va=va.cpu().numpy(), te=te.cpu().numpy())
    tp = [data.rel[i] for i in te.cpu().numpy()]
    pr = pd.DataFrame({"model": key, "fold": fold, "rel_path": tp, "true_label": yt, "pred_label": yp, "correct": yt == yp})
    for i, c in enumerate(classes):
        pr[f"prob_{c}"] = probs[:, i]
    pp = p(f"results/predictions/{TAG}/{key}_fold{fold}.csv"); pp.parent.mkdir(parents=True, exist_ok=True); pr.to_csv(pp, index=False)
    rdir.mkdir(parents=True, exist_ok=True); pd.DataFrame(hist).to_csv(rdir / "history.csv", index=False)
    ck = p(f"checkpoints/{TAG}/{key}/fold{fold}_best.pt"); ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best["state"], "kind": kind, "seed": seed, "fold": fold}, ck)
    write_json(rdir / "metrics.json", {
        "model_key": key, "kind": kind, "indicators": None, "lambda": 0.0, "seed": s, "fold": fold, "k": TAG,
        "backbone": BACKBONE, "n_params": sum(t.numel() for t in model.parameters()),
        "best_epoch": best["ep"], "stopped_epoch": hist[-1]["epoch"], "best_val_macro_f1": best["f1"],
        "n_train": len(tr), "n_val": len(va), "n_test": len(te), "train_time_s": time.perf_counter() - t0,
        "augmentation": POLICY, "finished": dt.datetime.now().isoformat(), "test_metrics": met})
    (rdir / "DONE").write_text(dt.datetime.now().isoformat())
    log(f"{key} fold{fold} TEST F1m {met['f1_macro']:.4f} acc {met['accuracy']:.4f} {classes[-1]} rec "
        f"{met[f'recall__{classes[-1]}']:.2f} | val {best['f1']:.4f} ep {best['ep']} | {(time.perf_counter() - t0) / 60:.1f} min")
    del model, opt, best; torch.cuda.empty_cache()


def main():
    global TAG, LOG
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=["r50"], choices=list(VARIANTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--smoke", action="store_true", help="2 epochs only, outputs under smoke_<TAG>")
    a = ap.parse_args()
    TAG = ("smoke_" if a.smoke else "") + TAG
    LOG = p(f"logs/{TAG}.log"); LOG.parent.mkdir(parents=True, exist_ok=True)
    cfg = load_config(); classes = cfg["data"]["classes"]
    folds = pd.read_csv(p("results/splits/folds_k5.csv"))
    data = Data(torch.device("cuda"))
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
