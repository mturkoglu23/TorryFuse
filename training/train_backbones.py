"""Backbone screening (Section 3.10, Table 10): cross-validated fine-tuning of 23 ImageNet-pre-trained backbones.

Used in the paper only with the earlier SAM-only whole-fish input (--view whole_white = whole224w of
preprocessing/prepare_view.py), the shared augmentation (--aug) and seeds 0 and 1 (--seed 0 / --seed 1).
Protocol (identical for every model):
  * same folds (results/splits/folds_k{K}.csv), validation taken from the training part only,
  * every fold starts again from the original pre-trained weights,
  * pre-computed 224 x 224 input + normalisation with the mean/std of each model's pre-trained weights;
    with --aug the shared augmentation of common/ffr_augment.py is applied to the training images,
  * AdamW (lr 1e-4, wd 0.01), batch 16, CrossEntropyLoss, CosineAnnealingLR (T_max 100),
    max 100 epochs, early stopping on validation macro-F1 (patience 15), bf16 autocast,
  * the checkpoint with the best validation macro-F1 is evaluated ONCE on the test fold.
Note: unlike training/train_r50.py, the data-order and augmentation generators are seeded with seed + fold and
seed + 1000 + fold (as in the original script).

Completed (model, fold) runs are never overwritten: they are skipped unless --force is given,
in which case the previous outputs are moved to results/_archive/<timestamp>/ first.

Usage (as in the paper; outputs under results/predictions/k5_whole_white_aug[_s1]):
  python training/train_backbones.py --k 5 --view whole_white --aug --model-set all            # seed 42
  python training/train_backbones.py --k 5 --view whole_white --aug --model-set all --seed 1   # seed 43
(Extracted from the original project script training/train_cv.py; region / tight-mask views removed.)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # must be set before CUDA initialises
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from ffr_common import (build_model, hardware_info, load_config, load_input_array, model_specs,  # noqa: E402
                        norm_stats, p, read_json, seed_everything, write_json)
from ffr_metrics import compute_metrics  # noqa: E402
from ffr_augment import POLICY, augment  # noqa: E402

LOG = None
VIEWS = {"whole_white": "whole224w"}
VIEW_SRC = {v: "cache/phase2/inputs_regions_white.npz" for v in VIEWS}


def log(msg: str) -> None:
    line = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    if LOG is not None:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def run_paths(split_tag: str, key: str, fold: int) -> dict:
    return {
        "dir": p(f"results/fold_results/{split_tag}/{key}/fold{fold}"),
        "pred": p(f"results/predictions/{split_tag}/{key}_fold{fold}.csv"),
        "ckpt": p(f"checkpoints/{split_tag}/{key}/fold{fold}_best.pt"),
    }


def archive_run(paths: dict, split_tag: str, key: str, fold: int) -> None:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = p(f"results/_archive/{stamp}/{split_tag}/{key}/fold{fold}")
    dst.mkdir(parents=True, exist_ok=True)
    for name in ["dir", "pred", "ckpt"]:
        src = paths[name]
        if src.exists():
            shutil.move(str(src), str(dst / src.name))
    log(f"archived previous outputs of {key} fold {fold} -> {dst}")


@torch.no_grad()
def predict(model, X, idx, mean, std, dev, amp_dtype, bs=64):
    model.eval()
    logits = []
    for i in range(0, len(idx), bs):
        xb = (X[idx[i:i + bs]].float() / 255.0 - mean) / std
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            logits.append(model(xb).float())
    return torch.cat(logits)


def train_one(cfg, spec, fold, split_tag, X, y, folds, paths, hw, classes):
    tcfg = cfg["training"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and tcfg["mixed_precision"] == "bf16") else None
    seed_everything(tcfg["seed"], tcfg["deterministic"])

    d = folds[folds.fold == fold]
    tr = torch.tensor(d.loc[d.role == "train", "img_idx"].values, device=dev)
    va = torch.tensor(d.loc[d.role == "val", "img_idx"].values, device=dev)
    te_df = d[d.role == "test"].reset_index(drop=True)
    te = torch.tensor(te_df["img_idx"].values, device=dev)

    model = build_model(spec, num_classes=len(classes), pretrained=True, img_size=X.shape[-1]).to(dev)
    pcfg = dict(getattr(model, "pretrained_cfg", {}) or {})
    mean_v, std_v = norm_stats(model)
    mean = torch.tensor(mean_v, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(std_v, device=dev).view(1, 3, 1, 1)
    n_params = sum(t.numel() for t in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"],
                            betas=tuple(tcfg["betas"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tcfg["scheduler_t_max"],
                                                       eta_min=tcfg["scheduler_eta_min"])
    crit = nn.CrossEntropyLoss()
    gen = torch.Generator(device="cpu").manual_seed(tcfg["seed"] + fold)
    agen = torch.Generator(device="cpu").manual_seed(tcfg["seed"] + 1000 + fold) if tcfg.get("augment") else None
    bs = tcfg["batch_size"]

    run_cfg = {"model_key": spec["key"], "model_label": spec["label"], "family": spec["family"],
               "timm_name": spec["timm"], "pretrained_cfg": {kk: pcfg.get(kk) for kk in
               ["architecture", "tag", "hf_hub_id", "url", "source", "input_size", "mean", "std",
                "interpolation", "crop_pct", "license", "num_classes", "origin_url", "paper_ids"]},
               "normalisation_mean": mean_v, "normalisation_std": std_v, "n_params": n_params,
               "fold": fold, "k": split_tag, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
               "training": tcfg, "input_size": cfg["data"]["input_size"], "hardware": hw,
               "started": dt.datetime.now().isoformat()}
    write_json(paths["dir"] / "run_config.json", run_cfg)

    history, best = [], {"f1": -1.0, "loss": float("inf"), "epoch": -1, "state": None}
    bad_epochs = 0
    t0 = time.perf_counter()
    for epoch in range(1, tcfg["max_epochs"] + 1):
        te0 = time.perf_counter()
        model.train()
        perm = tr[torch.randperm(len(tr), generator=gen).to(dev)]
        tot_loss, tot_correct, tot_n = 0.0, 0, 0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) == 1 and tcfg.get("drop_last_if_single", True):
                continue
            xb = (((augment(X[b], agen) if agen is not None else X[b]).float()) / 255.0 - mean) / std
            yb = y[b]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(xb)
                loss = crit(out.float(), yb)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(b)
            tot_correct += (out.argmax(1) == yb).sum().item()
            tot_n += len(b)
        lr_now = opt.param_groups[0]["lr"]
        sched.step()

        vlog = predict(model, X, va, mean, std, dev, amp_dtype)
        vy = y[va]
        vloss = crit(vlog, vy).item()
        vpred = vlog.argmax(1)
        vacc = (vpred == vy).float().mean().item()
        vf1 = f1_score(vy.cpu().numpy(), vpred.cpu().numpy(), average="macro",
                       labels=list(range(len(classes))), zero_division=0)
        rec = {"epoch": epoch, "lr": lr_now, "train_loss": tot_loss / tot_n, "train_acc": tot_correct / tot_n,
               "val_loss": vloss, "val_acc": vacc, "val_macro_f1": vf1,
               "epoch_time_s": time.perf_counter() - te0}
        improved = vf1 > best["f1"] + 1e-12 or (abs(vf1 - best["f1"]) <= 1e-12 and vloss < best["loss"])
        if improved:
            best.update(f1=vf1, loss=vloss, epoch=epoch,
                        state={kk: v.detach().to("cpu", copy=True) for kk, v in model.state_dict().items()})
            bad_epochs = 0
        else:
            bad_epochs += 1
        rec["is_best"] = improved
        history.append(rec)
        if epoch == 1 or epoch % 5 == 0 or improved:
            log(f"{spec['key']} f{fold} ep{epoch:3d} trL {rec['train_loss']:.4f} trA {rec['train_acc']:.3f} "
                f"vaL {vloss:.4f} vaA {vacc:.3f} vaF1 {vf1:.4f}{' *' if improved else ''} ({rec['epoch_time_s']:.1f}s)")
        if bad_epochs >= tcfg["early_stopping_patience"]:
            log(f"{spec['key']} f{fold} early stop at epoch {epoch}, best epoch {best['epoch']} (val F1 {best['f1']:.4f})")
            break
    train_time = time.perf_counter() - t0
    stopped_epoch = history[-1]["epoch"]

    # ------------- evaluate best checkpoint on the untouched test fold -------------
    model.load_state_dict(best["state"])
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ti0 = time.perf_counter()
    tlog = predict(model, X, te, mean, std, dev, amp_dtype)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    test_infer_s = time.perf_counter() - ti0
    probs = torch.softmax(tlog, 1).cpu().numpy()
    yt = y[te].cpu().numpy()
    yp = probs.argmax(1)
    metrics = compute_metrics(yt, yp, probs, classes)

    pred = pd.DataFrame({"model": spec["key"], "fold": fold, "rel_path": te_df["rel_path"],
                         "filename": te_df["rel_path"].str.split("/").str[-1],
                         "true_label": yt, "true_class": [classes[i] for i in yt],
                         "pred_label": yp, "pred_class": [classes[i] for i in yp],
                         "correct": yt == yp})
    for i, c in enumerate(classes):
        pred[f"prob_{c}"] = probs[:, i]
    paths["pred"].parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(paths["pred"], index=False)
    pd.DataFrame(history).to_csv(paths["dir"] / "history.csv", index=False)
    paths["ckpt"].parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best["state"], "model_key": spec["key"], "timm_name": spec["timm"],
                "fold": fold, "k": split_tag, "best_epoch": best["epoch"], "classes": classes,
                "mean": mean_v, "std": std_v, "input_size": cfg["data"]["input_size"]}, paths["ckpt"])

    summary = {"model_key": spec["key"], "model_label": spec["label"], "family": spec["family"],
               "timm_name": spec["timm"], "fold": fold, "k": split_tag, "best_epoch": best["epoch"],
               "stopped_epoch": stopped_epoch, "best_val_macro_f1": best["f1"], "best_val_loss": best["loss"],
               "best_val_acc": next(h["val_acc"] for h in history if h["epoch"] == best["epoch"]),
               "train_time_s": train_time, "mean_epoch_time_s": float(np.mean([h["epoch_time_s"] for h in history])),
               "test_inference_total_s": test_infer_s, "test_inference_ms_per_image_bs64": 1000 * test_infer_s / len(te),
               "n_params": n_params, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
               "gpu": hw.get("gpu"), "finished": dt.datetime.now().isoformat(),
               "test_metrics": metrics}
    write_json(paths["dir"] / "metrics.json", summary)
    (paths["dir"] / "DONE").write_text(dt.datetime.now().isoformat())
    log(f"{spec['key']} f{fold} TEST acc {metrics['accuracy']:.4f} bAcc {metrics['balanced_accuracy']:.4f} "
        f"F1m {metrics['f1_macro']:.4f} AUC {metrics['roc_auc_macro_ovr']:.4f} | best ep {best['epoch']} "
        f"| {train_time / 60:.1f} min")
    del model, opt, best
    torch.cuda.empty_cache()
    return summary


def main():
    global LOG
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--split", default=None, help="alternative split name <name> -> results/splits/folds_<name>.csv (default: k<K>)")
    ap.add_argument("--aug", action="store_true", help="train with the shared augmentation policy (ffr_augment.py); outputs under <split>_aug")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--model-set", default="phase1", choices=["phase1", "v2", "all"],
                    help="phase1 = the first ten backbones (config models), v2 = the 13 additional backbones (models_v2), all = 23")
    ap.add_argument("--folds", nargs="*", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="archive and re-run completed runs")
    ap.add_argument("--view", default=None, choices=list(VIEWS),
                    help="SAM background-removed view (cache/phase2/inputs_regions_white.npz)")
    ap.add_argument("--seed", type=int, default=0,
                    help="seed index s: training seed = config seed + s; s > 0 writes outputs under <split>_s<s>")
    args = ap.parse_args()
    cfg = load_config()
    k = args.k or cfg["cv"]["n_splits"]
    folds_tag = args.split or f"k{k}"
    split_tag = folds_tag + (f"_{args.view}" if args.view else "") + ("_aug" if args.aug else "")
    if args.seed:
        cfg["training"]["seed"] = int(cfg["training"]["seed"]) + args.seed
        split_tag += f"_s{args.seed}"
    if args.aug:
        cfg["training"]["augment"] = True
        cfg["training"]["data_augmentation"] = {"module": "ffr_augment.py", **POLICY}
    classes = cfg["data"]["classes"]
    LOG = p(f"logs/train_{split_tag}.log")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    hw = hardware_info()
    write_json(p(f"logs/environment_{split_tag}.json"), hw)
    log(f"=== start split={split_tag} | {json.dumps(hw)}")

    folds = pd.read_csv(p(f"results/splits/folds_{folds_tag}.csv"))
    images = sorted(folds["rel_path"].unique())
    img_idx = {r: i for i, r in enumerate(images)}
    folds["img_idx"] = folds["rel_path"].map(img_idx)
    labels = folds.drop_duplicates("rel_path").set_index("rel_path")["label"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.view:   # same images, same order, from the SAM white-background cache
        zv = np.load(p(VIEW_SRC[args.view])); vi = {r: i for i, r in enumerate(zv["rel_path"].tolist())}
        arr = zv[VIEWS[args.view]][[vi[r] for r in images]]
        cfg["training"]["input_view"] = {"view": args.view, "source": VIEW_SRC[args.view]}
        cfg["data"]["input_size"] = int(arr.shape[1])
    else:
        arr = np.stack([load_input_array(cfg, r) for r in images])
    X = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(dev)
    y = torch.tensor([int(labels[r]) for r in images], device=dev)
    log(f"loaded {len(images)} cached images to {dev} as uint8 {tuple(X.shape)}")

    pool = {"phase1": cfg["models"], "v2": cfg.get("models_v2", []), "all": cfg["models"] + cfg.get("models_v2", [])}[args.model_set]
    specs = [s for s in pool if args.models is None or s["key"] in args.models]
    fold_list = args.folds if args.folds is not None else sorted(folds["fold"].unique().tolist())
    status_path = p(f"logs/status_{split_tag}.json")
    status = read_json(status_path) if status_path.exists() else {}
    for spec in specs:
        for fold in fold_list:
            paths = run_paths(split_tag, spec["key"], fold)
            tag = f"{spec['key']}/fold{fold}"
            if (paths["dir"] / "DONE").exists():
                if not args.force:
                    log(f"skip {tag}: already completed (use --force to archive and re-run)")
                    status[tag] = "completed"
                    continue
                archive_run(paths, split_tag, spec["key"], fold)
            elif paths["dir"].exists() or paths["pred"].exists():
                archive_run(paths, split_tag, spec["key"], fold)  # incomplete previous attempt
            status[tag] = "running"; write_json(status_path, status)
            try:
                train_one(cfg, spec, fold, split_tag, X, y, folds, paths, hw, classes)
                status[tag] = "completed"
            except Exception as e:
                status[tag] = f"failed: {type(e).__name__}: {e}"
                log(f"FAILED {tag}: {traceback.format_exc()}")
                torch.cuda.empty_cache()
            write_json(status_path, status)
    log("=== finished")


if __name__ == "__main__":
    main()
