"""Train Graph WaveNet at one fraction, score it (guide C13).

Usage: python -m scripts.train_gwn --fraction 1.0 --mode smoke
       python -m scripts.train_gwn --fraction 1.0 --mode full
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from tgg.baselines import gwn
from tgg.data import windows
from tgg.gitsha import git_sha
from tgg.eval.harness import score, targets
from tgg.seed import GLOBAL_SEED, seed_everything

SMOKE_T, SMOKE_N = 600, 10


def _forward_fill(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    out = X.copy()
    for n in range(X.shape[1]):
        last = 0.0
        for t in range(X.shape[0]):
            if M[t, n]:
                last = out[t, n]
            else:
                out[t, n] = last
    return out


def _synthetic_data_and_graph() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic speeds, mask, forward-filled speeds, time of day and a random symmetric graph."""
    rng = np.random.default_rng(GLOBAL_SEED)
    steps = np.arange(SMOKE_T)
    raw = 60 + 8 * np.sin(2 * np.pi * steps / 288)[:, None] + rng.normal(0, 2, (SMOKE_T, SMOKE_N))
    M = (rng.random((SMOKE_T, SMOKE_N)) >= 0.05).astype(np.uint8)
    X = (raw * M).astype(np.float32)
    X_filled = _forward_fill(X, M).astype(np.float32)
    tod = ((steps % 288) / 288.0).astype(np.float32)
    upper = np.triu(rng.random((SMOKE_N, SMOKE_N)) < 0.3, 1)
    A = upper.astype(np.float32)
    return X, M, X_filled, tod, A


class WindowIds(Dataset):
    def __init__(self, t: np.ndarray):
        self.t = t

    def __len__(self) -> int:
        return len(self.t)

    def __getitem__(self, i: int):
        return self.t[i]


def _make_collate(X_filled: np.ndarray, tod: np.ndarray, X: np.ndarray, M: np.ndarray, scaler: gwn.Scaler,
                  no_tod: bool = False):
    def collate(batch: list[int]):
        t = np.array(batch, dtype=np.int64)
        x = gwn.make_input(X_filled, tod, t, scaler, no_tod=no_tod)
        y, m = targets(X, M, t)
        return (torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)),
                torch.from_numpy(m), torch.from_numpy(t))
    return collate


def _run_epoch(model, edge_index, edge_weight, loader, scaler, opt=None) -> float:
    """One pass over `loader`. Trains if `opt` is given, else returns the masked validation MAE."""
    device = next(model.parameters()).device
    model.train(opt is not None)
    total_abs, total_n = 0.0, 0
    for x, y, m, _ in loader:
        if not m.any():
            continue
        y, m = y.to(device), m.to(device)
        if opt is not None:
            yhat = gwn.predict(model, edge_index, edge_weight, x, scaler)
            loss = (yhat - y).abs()[m].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_abs += loss.item() * int(m.sum())
        else:
            with torch.no_grad():
                yhat = gwn.predict(model, edge_index, edge_weight, x, scaler)
            total_abs += (yhat - y).abs()[m].sum().item()
        total_n += int(m.sum().item())
    if total_n == 0:
        raise AssertionError("no observed targets in this pass")
    return total_abs / total_n


def _predict_split(model, edge_index, edge_weight, scaler, loader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    t_all, yhat_all = [], []
    with torch.no_grad():
        for x, _, _, t in loader:
            yhat = gwn.predict(model, edge_index, edge_weight, x, scaler)
            t_all.append(t.numpy())
            yhat_all.append(yhat.cpu().numpy())
    return np.concatenate(t_all), np.concatenate(yhat_all)


def run(fraction: float, mode: str, ds: str, data: str, results: str, device: str | None = None,
        seed: int = GLOBAL_SEED, cfg: dict | None = None, max_hours: float | None = None,
        resume: bool = False, no_tod: bool = False) -> dict:
    """max_hours stops training after the epoch that crosses the budget (Kaggle's 12-hour limit, C17) and
    scores the best checkpoint so far; resume continues from <run_dir>/last.pt, written every epoch.
    no_tod=True drops the time-of-day input channel (guide §0.9 P13)."""
    t0 = time.time()
    seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    c = {**gwn.DEFAULTS, **(cfg or {})}
    c["no_tod"] = bool(no_tod or c["no_tod"])
    if mode == "smoke":
        X, M, X_filled, tod, A = _synthetic_data_and_graph()
        w = windows.make(SMOKE_T, L_long=288, H=12)
        data_dir = os.path.join(results, "_smoke_data_gwn")
        os.makedirs(data_dir, exist_ok=True)
        np.savez(os.path.join(data_dir, f"{ds}.npz"), X=X, M=M, X_filled=X_filled, tod=tod,
                 ts=(1_330_000_000 + 300 * np.arange(SMOKE_T)).astype(np.int64))
        np.savez(os.path.join(data_dir, f"{ds}_windows.npz"), **w)
        c.update({"max_epochs": 3, "patience_epochs": 3, "batch_windows": 4})
    else:
        data_dir = data
        d = np.load(os.path.join(data_dir, f"{ds}.npz"))
        w = np.load(os.path.join(data_dir, f"{ds}_windows.npz"))
        g = np.load(os.path.join(data_dir, f"{ds}_graph.npz"))
        X, M, X_filled, tod, A = d["X"], d["M"], d["X_filled"], d["tod"], g["A"]

    N = X.shape[1]
    scaler = gwn.Scaler.fit(X_filled, int(w["train_end"]))
    model, edge_index, edge_weight = gwn.build(N, A, c, device)
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])

    train_ids = windows.fraction_block(w["train_t"], fraction)
    collate = _make_collate(X_filled, tod, X, M, scaler, no_tod=c["no_tod"])
    train_loader = DataLoader(WindowIds(train_ids), batch_size=c["batch_windows"], shuffle=True,
                               collate_fn=collate, drop_last=True)
    val_loader = DataLoader(WindowIds(w["val_t"]), batch_size=c["batch_windows"], shuffle=False,
                             collate_fn=collate)

    tag = "-notod" if c["no_tod"] else ""
    run_id = f"gwn{tag}-L12-f{int(round(fraction * 100))}-s{seed}" + ("" if ds == "metr_la" else "-pems" if ds == "pems_bay" else f"-{ds}")
    run_dir = os.path.join(results, run_id)
    os.makedirs(run_dir, exist_ok=True)

    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_val, best_epoch, since_best, history, start, stopped_by_time = float("inf"), -1, 0, [], 0, False
    last_path = os.path.join(run_dir, "last.pt")
    if resume and os.path.exists(last_path):
        # shortcut: the shuffle RNG is not restored, so a resumed run is not bit-identical to an unbroken one.
        st = torch.load(last_path, map_location=device)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        best_state, best_val, best_epoch = st["best_state"], st["best_val"], st["best_epoch"]
        since_best, history, start = st["since_best"], st["history"], st["epoch"] + 1
        print(f"resumed from epoch {st['epoch']} (best {best_val:.4f} at {best_epoch})", flush=True)
    for epoch in range(start, c["max_epochs"]):
        if since_best >= c["patience_epochs"]:
            break
        epoch_t0 = time.time()
        train_loss = _run_epoch(model, edge_index, edge_weight, train_loader, scaler, opt)
        val_mae = _run_epoch(model, edge_index, edge_weight, val_loader, scaler, None)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_mae": val_mae})
        print(f"epoch {epoch}: train_loss={train_loss:.4f} val_mae={val_mae:.4f} "
              f"best_val={best_val:.4f} since_best={since_best} ({time.time() - epoch_t0:.1f}s)", flush=True)
        if val_mae < best_val:
            best_val, best_epoch, since_best = val_mae, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            since_best += 1
        # Write progress after every epoch, so a cancelled or crashed run still leaves on disk
        # exactly which epoch it reached and its best checkpoint so far (nothing is only written
        # at the very end, which previously lost everything when a job was cancelled mid-run).
        with open(os.path.join(run_dir, "log.jsonl"), "w") as f:
            for row in history:
                f.write(json.dumps(row) + "\n")
        torch.save(best_state, os.path.join(run_dir, "best.pt"))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "best_state": best_state,
                    "best_val": best_val, "best_epoch": best_epoch, "since_best": since_best, "history": history},
                   last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)
        with open(os.path.join(run_dir, "progress.json"), "w") as f:
            json.dump({"epoch": epoch, "best_epoch": best_epoch, "best_val_mae": best_val,
                       "since_best": since_best, "done": False}, f, indent=2)
        if since_best >= c["patience_epochs"]:
            break
        if max_hours is not None and time.time() - t0 > max_hours * 3600:
            stopped_by_time = True
            print(f"time budget of {max_hours} h reached after epoch {epoch}; resume with --resume", flush=True)
            break
    model.load_state_dict(best_state)

    metrics = {}
    for split in ("val", "test"):
        loader = DataLoader(WindowIds(w[f"{split}_t"]), batch_size=c["batch_windows"], shuffle=False,
                             collate_fn=collate)
        t_arr, yhat_arr = _predict_split(model, edge_index, edge_weight, scaler, loader)
        path = os.path.join(run_dir, f"{split}_preds.npz")
        np.savez(path, t=t_arr, yhat=yhat_arr)
        metrics[split] = score(path, ds, split, data_dir)

    with open(os.path.join(run_dir, "progress.json"), "w") as f:
        json.dump({"epoch": history[-1]["epoch"], "best_epoch": best_epoch, "best_val_mae": best_val,
                   "since_best": since_best, "done": not stopped_by_time}, f, indent=2)

    sha = git_sha()
    meta = {"git_sha": sha, "run_id": run_id, "fraction": fraction, "seed": seed, "no_tod": c["no_tod"],
            "best_epoch": best_epoch, "best_val_mae": best_val, "stopped_by_time": stopped_by_time,
            "epochs_run": len(history), "trained_params": sum(p.numel() for p in model.parameters()),
            "frozen_params": 0, "scaler": scaler.state_dict(), "wall_seconds": round(time.time() - t0, 2)}
    with open(os.path.join(run_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return {"run_id": run_id, "meta": meta, "val_metrics": metrics["val"], "test_metrics": metrics["test"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--mode", default="smoke", choices=["smoke", "full"])
    ap.add_argument("--ds", default="metr_la")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=GLOBAL_SEED)
    ap.add_argument("--max-hours", type=float, default=None, dest="max_hours")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-tod", action="store_true", dest="no_tod",
                    help="guide §0.9 P13: drop the time-of-day input channel")
    print(json.dumps(run(**vars(ap.parse_args())), indent=2, default=str))
