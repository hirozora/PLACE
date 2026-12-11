"""Export a fixed conditional booster on one GPU. Only tree traversal uses nvForest."""
import argparse
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

import cupy as cp
import lightgbm as lgb
import numpy as np
import nvforest

from baselines.actors import FEATURES, Sample, scores, softmax
from eventdata.schema import ACTIONS
from training.blocks import league_part
from training.io import npy_memmap, save_npz, write_json


def export(a):
    cfg = json.loads(a.execution.read_text())
    league = json.loads(a.league.read_text())
    val = Sample([league_part(league, a.blocks, list(range(*league["games"][a.games])), 0)],
                 FEATURES["feature_gbdt_given_action"])
    fit = json.loads((a.run / "fit.json").read_text())
    native = lgb.Booster(model_file=str(a.run / "model.txt"))
    forest = nvforest.load_model(a.run / "model.txt", model_type="lightgbm", device="gpu", precision="double")
    free, total = cp.cuda.runtime.memGetInfo()
    nact, n, nslots = len(ACTIONS), len(val.game), val.valid.shape[1]
    # One exporter owns at most one share of the device budget. No padding rows are predicted.
    # A float64 input row has F+1 features and yields one float64 score.
    per_query = nact * nslots * (val.x.shape[-1] + 2) * 8 + nslots * val.x.shape[-1] * 8
    max_bytes = int((free - total * (1.0 - cfg["card_memory_fraction"])) / cfg["max_workers_per_device"])
    batch = min(n, cfg["max_batch_queries"], int(0.82 * max_bytes) // per_query)
    if batch < 1:
        raise RuntimeError("No room for a query within the GPU memory budget")
    cp.get_default_memory_pool().set_limit(size=max_bytes)
    temperature = fit["temperature"]
    check = np.unique(np.linspace(0, n - 1, min(n, 64), dtype=int))
    reference = np.stack([
        softmax(scores(native, val.x[check], val.valid[check], np.full(len(check), action), fit["trees"],
                       True, 2) / temperature, val.valid[check]).astype("float32")
        for action in range(nact)
    ], axis=1)
    checked, max_ulp, different, peak_used = 0, 0, 0, 0
    traversal_seconds = paced_seconds = 0.
    t0 = time.monotonic()
    with npy_memmap(a.out / "forecast.npy", "float32", (n, nact, nslots)) as out:
        for start in range(0, n, batch):
            sl = slice(start, min(n, start + batch))
            valid = val.valid[sl]
            r, s = np.nonzero(valid)
            base = cp.asarray(val.x[sl][r, s], dtype=cp.float64)
            X = cp.empty((nact, len(r), base.shape[1] + 1), dtype=cp.float64)
            X[:, :, :-1] = base
            X[:, :, -1] = cp.arange(nact)[:, None]
            cp.cuda.get_current_stream().synchronize()
            # Keep real features resident. Short launches share one duty budget even when exports overlap.
            flat = X.reshape(-1, X.shape[-1])
            raw = np.empty(len(flat), dtype=np.float64)
            step = cfg["candidate_rows_per_launch"]
            for p in range(0, len(flat), step):
                piece = slice(p, min(p + step, len(flat)))
                with a.device_lock.open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    tick = time.monotonic()
                    raw[piece] = cp.asnumpy(forest.predict(flat[piece])).reshape(-1)
                    avail, _ = cp.cuda.runtime.memGetInfo()
                    peak_used = max(peak_used, total - avail)
                    if peak_used > total * cfg["card_memory_fraction"]:
                        raise RuntimeError(f"Device memory use exceeded the configured budget: {peak_used}/{total}")
                    dt = time.monotonic() - tick
                    traversal_seconds += dt
                    time.sleep(dt * (1.0 / cfg["kernel_duty_fraction"] - 1.0))
                    paced_seconds += time.monotonic() - tick
            del base, X, flat
            cp.get_default_memory_pool().free_all_blocks()
            raw = raw.reshape(nact, len(r))
            if not np.isfinite(raw).all():
                raise ValueError("Nonfinite forest score")
            ix = np.flatnonzero((check >= start) & (check < sl.stop))
            for action in range(nact):
                z = np.zeros(valid.shape, dtype=np.float64)
                z[r, s] = raw[action]
                prob = softmax(z / temperature, valid).astype("float32")
                recorded = np.flatnonzero(val.action[sl] == action)
                if not np.isfinite(prob).all() or (prob[recorded, val.slot[sl][recorded]] <= 0).any():
                    raise ValueError(f"Invalid stored conditional forecast for action {action}")
                sample, ref = prob[check[ix] - start], reference[ix, action]
                ulp = np.abs(sample.view("int32").astype("int64") - ref.view("int32"))
                if ulp.size:
                    max_ulp = max(max_ulp, int(ulp.max()))
                if max_ulp > 1 or not np.array_equal(sample == 0, ref == 0):
                    raise ValueError(f"GPU and native probabilities disagree at action {action}: {max_ulp} float32 ulps")
                different += int(np.count_nonzero(ulp))
                out[sl, action] = prob
            checked += len(ix)
        if checked != len(check):
            raise ValueError("Incomplete native forecast check")
    save_npz(a.out / "keys.npz", **{k: getattr(val, k) for k in ("game", "target_id", "slot", "action", "zone", "sec", "period")})
    write_json(a.out / "gpu_export.json", dict(queries=n, actions=nact, batch_queries=batch, trees=fit["trees"],
               native_check_queries=checked, differing_check_probabilities=different, max_check_float32_ulps=max_ulp,
               peak_sampled_card_bytes=int(peak_used), total_card_bytes=int(total), seconds=time.monotonic()-t0,
               traversal_seconds=traversal_seconds, paced_seconds=paced_seconds, gpu=os.environ["CUDA_VISIBLE_DEVICES"],
               engine="nvForest", version=nvforest.__version__, precision="double"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("execution", "league", "blocks", "run", "out", "device-lock"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--games", required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "gpu_usage.csv").open("w") as usage:
        sampler = subprocess.Popen(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
                                    "--query-gpu=timestamp,utilization.gpu,memory.used", "--format=csv,noheader,nounits",
                                    "-lms", "250"], stdout=usage)
        try:
            export(a)
        finally:
            sampler.terminate()
            sampler.wait()
