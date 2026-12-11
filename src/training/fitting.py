"""Deterministic settings, epoch orders, and the fitting and forecast exports of the PLACE model."""

import hashlib
import random

import numpy as np
import torch

from blocks.inputs import META
from training.io import save_npz, save_torch



def deterministic(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def stable_seed(*parts):
    # Seed of a random draw, derived from its labels.
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "little")


def rotate_orders(match_id, seed, epochs, count):
    """Training rows of every epoch: count queries per match, with the match and slot order drawn from the seed."""
    tables = []
    for mid in np.unique(match_id):
        rows = np.flatnonzero(match_id == mid)
        n = len(rows)
        if n < count:
            raise ValueError(f"match {mid} has fewer than {count} training queries")
        first_generator = torch.Generator().manual_seed(stable_seed(seed, "train", mid))
        slots = []
        for slot in range(count):
            lo, hi = slot * n // count, (slot + 1) * n // count
            first = lo + int(torch.randint(hi - lo, (1,), generator=first_generator))
            rest = [x for x in range(lo, hi) if x != first]
            order = [first, *np.random.default_rng(stable_seed(seed, mid, slot)).permutation(rest).tolist()]
            slots.append(rows[np.array([order[e % len(order)] for e in range(epochs)])])
        tables.append(np.stack(slots, 1))
    generator = torch.Generator().manual_seed(seed)
    result = []
    for e in range(epochs):
        result.append(np.concatenate([tables[m][e][torch.randperm(count, generator=generator).numpy()]
                                      for m in torch.randperm(len(tables), generator=generator).tolist()]))
    return np.stack(result)


def fit_model(model, train, device, seed, cfg, out):
    """AdamW with a step decay of the learning rate, gradient clipping and the final epoch kept."""
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    order = rotate_orders(train.game, seed, cfg["epochs"], cfg["queries_per_match"])
    for epoch, rows in enumerate(order, 1):
        model.train()
        for group in opt.param_groups:
            group["lr"] = cfg["learning_rate"] * cfg["decay_factor"] ** sum(int(epoch > e) for e in cfg["decay_after"])
        total = 0.0
        for idx in np.array_split(rows, int(np.ceil(len(rows) / cfg["batch"]))):
            opt.zero_grad(set_to_none=True)
            loss = model.loss(train.batch(idx, device))
            if not torch.isfinite(loss):
                raise FloatingPointError((epoch, loss))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"])
            opt.step()
            total += float(loss.detach()) * len(idx)
        if epoch % 10 == 0 or epoch == 1:
            print("epoch", epoch, "loss", total / len(rows), flush=True)
    save_torch(out / "model.pt", model.state_dict())


@torch.no_grad()
def forecast_arrays(model, val, device, batch=128):
    """Per-query forecasts: candidate-action pairs, marginal actions, the probability of the true cell and action,
    the probability of no on-ball record before the half end, and the waiting-time log loss."""
    model.eval()
    pred = {k: [] for k in ("pair", "action_prob", "actor_zone_action_prob", "censor_prob", "clock_nll")}
    for i in range(0, len(val.game), batch):
        d = val.batch(slice(i, i + batch), device)
        full, surv = model.forecast(d)
        rates, accum = model.pieces(d, model.state(d))
        j = torch.arange(len(full), device=device)
        k = torch.bucketize(d["wait"].float(), model.left[1:], right=True)
        clk = accum(d["wait"].float()).sum(1) - d["observed"] * rates[j, k].log()
        values = (full.sum(2), full.sum((1, 2)),
                  full[j, d["slot"].clamp_min(0), d["zone"].clamp_min(0), d["action"].clamp_min(0)], surv, clk)
        for key, value in zip(pred, values):
            pred[key].append(value.cpu().numpy())
    return {k: np.concatenate(v) for k, v in pred.items()}


@torch.no_grad()
def record_losses(model, val, device, batch=128):
    """Per-query negative log-likelihood of the next on-ball record (the training objective)."""
    model.eval()
    return np.concatenate([model.losses(val.batch(slice(i, i + batch), device)).cpu().numpy()
                           for i in range(0, len(val.game), batch)])


@torch.no_grad()
def true_cells(model, val, device, batch=128):
    """Joint probabilities of the action classes in the true cell (actor, zone) of every query with a unique target
    whose actor is a candidate and whose zone is known; NaN for the other queries."""
    model.eval()
    out = []
    for i in range(0, len(val.game), batch):
        d = val.batch(slice(i, i + batch), device)
        full, _ = model.forecast(d)
        j = torch.arange(len(full), device=device)
        cell = full[j, d["slot"].clamp_min(0), d["zone"].clamp_min(0)]
        known = (d["action"] >= 0) & (d["slot"] >= 0) & (d["zone"] >= 0)
        out.append(torch.where(known[:, None], cell, torch.nan).cpu().numpy())
    return np.concatenate(out)


def keys(val):
    return dict(**{k: val.data[k] for k in META}, game=val.game)


def export_forecast(model, val, device, out):
    save_npz(out / "forecast.npz", **forecast_arrays(model, val, device), **keys(val))


def export_full(model, val, device, out):
    save_npz(out / "full.npz", full=record_losses(model, val, device), **keys(val))


def export_cells(model, val, device, out):
    save_npz(out / "cells.npz", cell=true_cells(model, val, device), **keys(val))
