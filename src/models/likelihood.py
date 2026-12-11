"""Likelihood of the next on-ball record: a piecewise-constant hazard over the waiting-time bins, a distribution over
the candidate-zone cells of every bin and an action distribution in every cell."""

import torch
from torch.nn import functional as F

HALF_END = 2700


class MarkedLikelihood:
    """Mixin of a model with state(d), decode(d, state, bin), rate_head, left (bin starts) and span (bin lengths)."""

    def pieces(self, d, state):
        rates = F.softplus(self.rate_head(state[0])) + 1e-6

        def accumulated(t):
            return rates * (t[:, None] - self.left).clamp_min(0).minimum(self.span)

        return rates, accumulated

    def losses(self, d):
        """Negative log-likelihood of every query: waiting-time density (or survival to the half end), plus the
        cell and the action of a unique target in the bin of the observed wait; the zone is summed out when
        unknown."""
        state = self.state(d)
        rates, accum = self.pieces(d, state)
        w = d["wait"].float()
        k = torch.bucketize(w.contiguous(), self.left[1:], right=True)
        rows = torch.arange(len(w), device=w.device)
        clock = accum(w).sum(1) - d["observed"] * rates[rows, k].log()
        cell, lp = self.decode(d, state, k)
        actual = cell[rows, d["slot"].clamp_min(0)] + lp[rows, d["slot"].clamp_min(0), :, d["action"].clamp_min(0)]
        marked = torch.where(d["zone"] >= 0, actual[rows, d["zone"].clamp_min(0)], actual.logsumexp(1))
        return clock - torch.where(d["action"] >= 0, marked, 0.0)

    def loss(self, d):
        return self.losses(d).mean()

    def forecast(self, d):
        """Joint distribution over candidate, zone and action of the next on-ball record before the half end, and
        the probability that none occurs."""
        state = self.state(d)
        rates, accum = self.pieces(d, state)
        integral = accum((HALF_END - d["sec"]).float())
        before = torch.stack([integral[:, :k].sum(1) for k in range(8)], dim=1)
        mass = (-before).exp() * (-torch.expm1(-integral))
        survival = (-integral.sum(1)).exp()
        torch.testing.assert_close(mass.sum(1) + survival, torch.ones_like(survival))
        full = 0.0
        for k in range(8):
            cell, lp = self.decode(d, state, torch.full_like(d["action"], k))
            full = full + mass[:, k, None, None, None] * (cell[..., None] + lp).exp()
        return full / mass.sum(1)[:, None, None, None], survival
