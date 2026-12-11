import numpy as np
import torch

from models.event_heads import EventModel
from models.place import Place
from toy import block
from train_place import audit


def toy_inputs():
    return block()


def test_lem_reads_three_records_and_the_player_head_the_whole_window():
    torch.manual_seed(7)
    model = EventModel("lem", True, 0.25, 3, {}).eval()
    plain = EventModel("lem", False, 1.0, 3, {}).eval()
    n = 2
    d = dict(history=torch.randn(n, 32, 6), state=torch.randn(n, 17), roster=torch.arange(1, 25).repeat(n, 1),
             actor=torch.zeros(n, 32, dtype=torch.long), token=torch.ones(n, 32, dtype=torch.long),
             strict=torch.zeros(n, 32, dtype=torch.long), age=torch.arange(32, 0, -1).expand(n, -1),
             member=torch.zeros(n, 24, dtype=torch.bool), group=torch.zeros(n, 24, dtype=torch.long),
             opponent=(torch.arange(24) >= 12).expand(n, -1), profile=torch.zeros(n, 24, 9, 18),
             valid=torch.ones(n, 24, dtype=torch.bool))
    with torch.no_grad():
        torch.testing.assert_close(model.table(d), plain.table(d), atol=0, rtol=0)
        p, c = model(d)
        assert (model.table(d)[:, 17 + 18:] == -1).all()
        changed = dict(d, history=d["history"].clone())
        changed["history"][:, 3:] += 10
        torch.testing.assert_close(model(changed)[0], p, atol=0, rtol=0)
        changed["actor"] = d["actor"].clone()
        changed["actor"][:, 0] = 1  # oldest window record, outside the three native rows
        assert not torch.equal(c["cell"], model(changed)[1]["cell"])


def test_player_form_loss_mixes_marginal_and_joint_likelihood():
    torch.manual_seed(81)
    d = {k: torch.as_tensor(v[:3]) for k, v in toy_inputs().items()}
    d.update(action=torch.tensor([2, 6, 7]), slot=torch.tensor([0, 12, 11]), zone=torch.tensor([4, -1, 3]),
             history=torch.zeros(3, 32, 6), state=torch.zeros(3, 17), group=torch.zeros(3, 24, dtype=torch.long),
             profile=torch.zeros(3, 24, 9, 18), opponent=(torch.arange(24) >= 12).expand(3, -1))
    model = EventModel("lem", True, 0.25, 3, {}).eval()
    lp, parts = model(d)
    cell, branch = parts["cell"].exp(), parts["branch"].exp()
    true = []
    for i, (s, z, y) in enumerate(zip(d["slot"], d["zone"], d["action"])):
        marks = cell[i, s] * branch[i, s, :, y]
        true.append(marks.sum() if z < 0 else marks[z])
    expected = 0.75 * -lp[torch.arange(3), d["action"]].mean() + 0.25 * -torch.stack(true).log().mean()
    actual = model.loss(d)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert model.plugin.cell.weight.grad.norm().item() > 0 and model.net.output.weight.grad.norm().item() > 0


BOUNDS = [1.1, 1.5, 2.0, 2.4, 3.0, 3.8, 5.6]
PLACE = dict(pairwise=False, encoding="separate", profile=False, history=True, window="full", actor_action_coupling=True,
             time_coupling=True)
SETTINGS = [{}, dict(pairwise=True), dict(encoding="relational"), dict(profile=True), dict(history=False),
            dict(window="anchor"), dict(actor_action_coupling=False), dict(time_coupling=False),
            dict(actor_action_coupling=False, time_coupling=False)]


def place(change, seed=3):
    s = dict(PLACE, **change)
    torch.manual_seed(seed)
    return Place(BOUNDS, 64, 2, 4, s.pop("pairwise"), **s)


class ToyBlock:
    def __init__(self, d):
        self.data = d

    def batch(self, rows, device):
        x = {k: torch.as_tensor(v[rows], device=device) for k, v in self.data.items()}
        x["profile"] = torch.zeros(len(rows), 24, 9, 18, device=device)
        x["group"] = torch.zeros(len(rows), 24, dtype=torch.long, device=device)
        x["opponent"] = (torch.arange(24)[None, :] >= 12) ^ (x["reference"] != x["home"])[:, None]
        return x


def test_place_audit_in_every_setting():
    d = toy_inputs()
    d["zone"][2] = -1
    for change in SETTINGS:
        model = place(change)
        assert audit(model, ToyBlock(d), torch.device("cpu"))["truncated_horizon"]
        batch = ToyBlock(d).batch(np.arange(len(d["sec"])), "cpu")
        torch.testing.assert_close(model.losses(batch).mean(), model.loss(batch), atol=0, rtol=0)


def test_variants_start_from_the_initial_values_of_place():
    reference = place({}).state_dict()
    for change in SETTINGS[2:]:
        state = place(change).state_dict()
        assert state.keys() == reference.keys()
        assert all(torch.equal(state[k], reference[k]) for k in state)


def test_every_setting_switches_off_its_part():
    d = toy_inputs()
    rows = np.arange(len(d["sec"]))
    base = ToyBlock(d).batch(rows, "cpu")
    profile = dict(base, profile=torch.randn_like(base["profile"]))
    records = dict(base, mem_action=torch.zeros_like(base["mem_action"]))
    with torch.no_grad():
        # PLACE reads the candidate's records and not the profile difference; the profile check reads the profile;
        # without the history, the candidate's records do not enter.
        model = place({}).eval()
        torch.testing.assert_close(model.forecast(profile), model.forecast(base), atol=0, rtol=0)
        assert not torch.equal(model.forecast(records)[0], model.forecast(base)[0])
        model = place(dict(profile=True)).eval()
        assert not torch.equal(model.forecast(profile)[0], model.forecast(base)[0])
        model = place(dict(history=False)).eval()
        torch.testing.assert_close(model.forecast(records), model.forecast(base), atol=0, rtol=0)
        # Anchor window: records before the query time do not enter.
        model = place(dict(window="anchor")).eval()
        earlier = base["age"] > 0
        assert earlier.any() and (base["age"] == 0).any()
        changed = dict(base, area=torch.where(earlier, (base["area"] + 1) % 9, base["area"]))
        torch.testing.assert_close(model.forecast(changed), model.forecast(base), atol=0, rtol=0)
        # Separate encoding (PLACE): the candidate outputs do not read the records; relational encoding does.
        changed = dict(base, area=(base["area"] + 1) % 9)
        model = place({}).eval()
        torch.testing.assert_close(model.state(changed)[1], model.state(base)[1], atol=0, rtol=0)
        assert not torch.equal(model.state(changed)[0], model.state(base)[0])
        model = place(dict(encoding="relational")).eval()
        assert not torch.equal(model.state(changed)[1], model.state(base)[1])
        # Couplings: without the time coupling, cells and actions do not depend on the bin; without the actor-action
        # coupling, the actions do not depend on the candidate.
        k0, k5 = (torch.full_like(base["action"], k) for k in (0, 5))
        model = place(dict(time_coupling=False)).eval()
        state = model.state(base)
        for a, b in zip(model.decode(base, state, k0), model.decode(base, state, k5)):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        model = place(dict(actor_action_coupling=False)).eval()
        actions = model.decode(base, model.state(base), k0)[1]
        torch.testing.assert_close(actions, actions[:, :1].expand_as(actions), atol=0, rtol=0)
        assert not torch.equal(*(model.decode(base, model.state(base), k)[1] for k in (k0, k5)))
