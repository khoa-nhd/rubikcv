"""Training loop: AdamW lr 1e-3, cosine schedule, AMP, per-epoch checkpoint and --resume."""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset, WeightedRandomSampler

from .data import SynthDataset, compute_loss
from .export import export_onnx
from .model import PerceptionNet


def train_step(model, opt, batch, scaler=None, amp: bool = False) -> float:
    model.train()
    dev = next(model.parameters()).device
    batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=dev.type, enabled=amp):
        out = model(batch["image"])
    loss, _ = compute_loss(out, batch)
    if scaler is not None and scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    else:
        loss.backward()
        opt.step()
    return float(loss.detach())


@torch.no_grad()
def evaluate(model, loader, dev, amp: bool) -> float:
    model.eval()
    tot, n = 0.0, 0
    for batch in loader:
        batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type=dev.type, enabled=amp):
            out = model(batch["image"])
        loss, _ = compute_loss(out, batch)
        k = batch["image"].shape[0]
        tot += float(loss) * k
        n += k
    return tot / max(n, 1)


def split_indices(items, labels, val_frac: float, limit: int = 0, holdout_tail: int = 500,
                  seed: int = 0) -> tuple[list[int], list[int]]:
    """(train, val) dataset indices. The last `holdout_tail` pose-labelled samples of the last shard
    (exactly what `eval-synth` scores, same order) always go to val; `val_frac` of the remaining
    (optionally first `limit` of a seeded shuffle) is added to val at random."""
    tail: list[int] = []
    if items and holdout_tail > 0:
        last = items[-1][0]
        cand = [i for i, (shard, _) in enumerate(items) if shard == last and "R" in labels[i]]
        tail = cand[-holdout_tail:]
    skip = set(tail)
    perm = torch.randperm(len(items), generator=torch.Generator().manual_seed(seed)).tolist()
    idx = [i for i in perm if i not in skip]
    if limit:
        idx = idx[:limit]
    n_val = max(1, int(len(idx) * val_frac))
    return idx[n_val:], tail + idx[:n_val]


def sample_weights(n_synth: int, real_turn: list[bool], real_share: float, turn_share: float) -> torch.Tensor:
    """Per-row sampling weights, synthetic rows first then real rows; they sum to 1.

    Synthetic rows share `1 - real_share`; of the real share, `turn_share` goes to real turn rows and the
    rest to the other real rows. An empty group hands its share to the other; turn_share 0 is uniform."""
    n_r = len(real_turn)
    n_t = sum(1 for t in real_turn if t)
    n_o = n_r - n_t
    syn = torch.full((n_synth,), (1 - real_share) / n_synth)
    if turn_share <= 0.0 or n_t == 0 or n_o == 0:
        return torch.cat([syn, torch.full((n_r,), real_share / n_r)])
    real = torch.tensor([real_share * turn_share / n_t if t else real_share * (1 - turn_share) / n_o
                         for t in real_turn])
    return torch.cat([syn, real])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("/kaggle/working"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--holdout-tail", type=int, default=500,
                    help="last N samples of the last shard are never trained on (what eval-synth scores)")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N samples (debug)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop each epoch after N steps (smoke runs)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue from OUT/last.pt if present")
    ap.add_argument("--time-budget", type=float, default=0.0,
                    help="hours: start no epoch that would end after this (0 = no limit); export still runs")
    ap.add_argument("--init", type=Path, default=None,
                    help="start from this checkpoint's weights (fine-tuning; optimiser and schedule fresh)")
    ap.add_argument("--real", type=Path, default=None,
                    help="pseudo-labelled real crops (`rubikcv pseudo-label`), mixed into every batch")
    ap.add_argument("--real-share", type=float, default=0.5,
                    help="expected share of real crops per batch when --real is given")
    ap.add_argument("--turn-share", type=float, default=0.0,
                    help="share of the real part of each batch drawn from real turn crops (angle unknown)")
    a = ap.parse_args(argv)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    a.out.mkdir(parents=True, exist_ok=True)
    ds = SynthDataset(a.data, augment=True)
    tr_idx, val_idx = split_indices(ds.items, ds.labels, a.val_frac, a.limit, a.holdout_tail)
    val_ds, train_ds = Subset(ds, val_idx), Subset(ds, tr_idx)
    kw = dict(num_workers=a.workers, pin_memory=amp, persistent_workers=a.workers > 0)
    if a.real is not None:
        real = SynthDataset(a.real, augment=True)
        if len(real) == 0:
            raise ValueError(f"no pseudo-labelled crops under {a.real}")
        if not 0.0 < a.real_share < 1.0:
            raise ValueError("--real-share must be between 0 and 1")
        if not 0.0 <= a.turn_share < 1.0:
            raise ValueError("--turn-share must be in [0, 1)")
        n_s, n_r = len(train_ds), len(real)
        real_turn = [r.get("angle_known", True) is False for r in real.labels]
        w = sample_weights(n_s, real_turn, a.real_share, a.turn_share)
        n = a.max_steps * a.batch if a.max_steps else n_s + n_r
        sampler = WeightedRandomSampler(w.double(), num_samples=n, replacement=True)
        tl = DataLoader(ConcatDataset([train_ds, real]), batch_size=a.batch, sampler=sampler, drop_last=True, **kw)
        print(f"mixing {n_r} real crops (turn rows {sum(real_turn)}) at share {a.real_share:g} with {n_s} synthetic", flush=True)
    else:
        tl = DataLoader(train_ds, batch_size=a.batch, shuffle=True, drop_last=True, **kw)
    if len(tl) == 0:
        raise ValueError(f"train subset has {len(train_ds)} samples, fewer than batch {a.batch}; "
                         "lower --batch or provide more data")
    vl = DataLoader(val_ds, batch_size=a.batch, **kw)

    model = PerceptionNet(pretrained=not a.no_pretrained and a.init is None).to(dev)
    if a.init is not None:
        model.load_state_dict(torch.load(a.init, map_location=dev, weights_only=False)["model"])
        print(f"initialised from {a.init}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    total = max(1, a.epochs * len(tl))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler(enabled=amp)
    epoch0, best = 0, float("inf")
    last = a.out / "last.pt"
    if a.resume and last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        epoch0, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed from epoch {ck['epoch']}", flush=True)

    start, longest = time.time(), 0.0
    for ep in range(epoch0, a.epochs):
        if a.time_budget > 0 and ep > epoch0 and                 time.time() - start + longest > a.time_budget * 3600:
            print(f"time budget {a.time_budget:g} h reached: stopping before epoch {ep}", flush=True)
            break
        t0, run = time.time(), 0.0
        for i, batch in enumerate(tl):
            run += train_step(model, opt, batch, scaler, amp)
            sched.step()
            if (i + 1) % 50 == 0:
                print(f"ep {ep} it {i + 1}/{len(tl)} loss {run / (i + 1):.4f}", flush=True)
            if a.max_steps and i + 1 >= a.max_steps:
                break
        val = evaluate(model, vl, dev, amp)
        print(f"epoch {ep} train {run / max(min(len(tl), a.max_steps or len(tl)), 1):.4f} val {val:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if val < best:
            best = val
            torch.save({"model": model.state_dict()}, a.out / "best.pt")
        tmp = last.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep, "best": best}, tmp)
        tmp.replace(last)
        longest = max(longest, time.time() - t0)
    if (a.out / "best.pt").exists():
        try:
            export_onnx(a.out / "best.pt", a.out / "perception-m1.onnx")
        except Exception as e:      # never lose a finished run to the export; checkpoints stay
            print(f"WARNING: ONNX export failed ({e!r}); export later from best.pt", flush=True)


if __name__ == "__main__":
    main()
