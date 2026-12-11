"""Render PLACE's registered ablation modules as a two-column-width vector figure."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


OUT = Path(__file__).resolve().parent
CONFIG = OUT.parents[1] / "configs"
MODEL = json.loads((CONFIG / "place.json").read_text())
TASK = json.loads((CONFIG / "task.json").read_text())
W, H = 1200, 879
WIDTH_INCHES = 7.5
PT = 72 * WIDTH_INCHES / W

INK = "#162F39"
TEXT = "#2B424C"
MUTED = "#4A626B"
RULE = "#BDCDD1"
TEAL = "#06675F"
BLUE = "#285C91"
PURPLE = "#64457C"
OCHRE = "#875515"
PALE_TEAL = "#F1F8F5"
PALE_BLUE = "#F1F6FB"
PALE_NEUTRAL = "#F5F7F7"
PALE_PURPLE = "#F7F5F9"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "svg.fonttype": "none",
        "svg.hashsalt": "place-module-overview",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
)
fig = plt.figure(figsize=(WIDTH_INCHES, WIDTH_INCHES * H / W), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0), aspect="equal")
ax.set_axis_off()


def label(x, y, value, size=18, *, color=TEXT, weight="normal", align="left", mono=False):
    return ax.text(
        x, y, value, fontsize=size * PT, ha=align, va="center", color=color,
        fontweight=weight, fontfamily="DejaVu Sans Mono" if mono else "DejaVu Sans", zorder=5,
    )


def line(x1, y1, x2, y2, *, color=RULE, width=1.3, z=2):
    ax.plot([x1, x2], [y1, y2], color=color, linewidth=width * PT,
            solid_capstyle="round", zorder=z)


def box(x, y, w, h, *, fill="white", edge=RULE, radius=0, width=1.3, z=1):
    kw = dict(facecolor=fill, edgecolor=edge, linewidth=width * PT, zorder=z)
    if radius:
        patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", **kw)
    else:
        patch = Rectangle((x, y), w, h, **kw)
    ax.add_patch(patch)


def arrow(x1, y1, x2, y2, color=MUTED):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12 * PT,
        linewidth=1.9 * PT, edgecolor=color, facecolor=color, shrinkA=0, shrinkB=0, zorder=3,
    ))


GATE_COLOR = {"H": TEAL, "W": BLUE, "A": PURPLE, "T": OCHRE}
GATE_SETTING = {
    ("history", False): "H", ("window", "anchor"): "W",
    ("actor_action_coupling", False): "A", ("time_coupling", False): "T",
}


def gate(x, y, mark):
    box(x, y-10.5, 23, 21, fill=GATE_COLOR[mark], edge="none", radius=3.5, z=4)
    label(x+11.5, y+0.3, mark, 15.3, weight="bold", align="center", color="white")


def key_row(x, y, name):
    settings = json.loads((CONFIG / "ablations" / (name + ".json")).read_text())
    for j, setting in enumerate(settings.items()):
        gate(x + j*27, y, GATE_SETTING[setting])
    label(x+66, y, name, 17, mono=True)


def panel_title(x, y, letter, title, color):
    label(x, y-1, letter, 19, weight="bold", color=color)
    label(x+30, y, title, 25, weight="bold", color=INK)


def record_history(x, y):
    line(x+2, y+16, x+47, y+16, color=TEAL, width=1.5, z=3)
    for dx, dy in [(6,10),(21,19),(40,5)]:
        line(x+dx, y+16, x+dx, y+dy, color=TEAL, width=1.5, z=3)
        ax.add_patch(Circle((x+dx, y+dy), 4.4, facecolor="white",
                            edgecolor=TEAL, linewidth=1.7*PT, zorder=4))


# Inputs at the query time
label(27, 34, "PLACE", 40, weight="bold", color=INK)
line(174, 17, 174, 51, color=RULE, width=2)
label(194, 36, "Forecasting the next on-ball event", 30, color=INK)
line(26, 65, 1174, 65, color=INK, width=1.5)

box(26, 82, 598, 189, fill=PALE_TEAL, edge="#A7C8BF", radius=7)
panel_title(44, 107, "a", "Candidate information", TEAL)
label(606, 108, "24 slots across both teams", 15.6, align="right", color=TEAL)
label(45, 143, "Position group, team and participation at the query time", 18)
line(45, 163, 604, 163, color="#BED6CD")
line(322, 177, 322, 251, color="#BED6CD")
gate(46, 190, "H")
label(78, 190, "In-match history", 19.4, weight="bold")
record_history(47, 215)
label(105, 219, f"Up to {TASK['own_history']} own records", 16.2)
label(105, 242, "Position-group query", 16.2, color=MUTED)
label(342, 190, "Each own record", 19.4, weight="bold")
label(342, 219, "Action, zone and half", 16.2)
label(342, 242, "Log time to the query", 16.2, color=MUTED)

box(644, 82, 530, 189, fill=PALE_BLUE, edge="#B2C8DB", radius=7)
panel_title(662, 107, "b", "Match process", BLUE)
label(1155, 108, f"Window of up to {TASK['window']} records", 15.6, align="right", color=BLUE)
label(664, 143, "Scene: half, clock, same-team run and reference-team flag", 16.4)
line(663, 163, 1154, 163, color="#C3D3E1")
gate(665, 190, "W")
label(696, 190, "Earlier window records", 18.8, weight="bold")
label(963, 190, "Query-time records", 18.4, weight="bold")
line(669, 232, 1151, 232, color=BLUE, width=1.4, z=3)
for pos in [684, 704, 728, 779, 806, 838, 875, 902, 922]:
    box(pos, 221, 9, 19, fill="white", edge=BLUE, radius=1.5, width=1.3, z=4)
for pos in [749, 755, 761]:
    ax.add_patch(Circle((pos,232), 1.45, facecolor=BLUE, edgecolor="none", zorder=4))
box(962, 214, 173, 32, fill="#DDEAF5", edge="none", radius=4, z=2)
for pos in [1015, 1037, 1059]:
    box(pos, 220, 12, 21, fill=BLUE, edge="white", radius=2, width=1, z=4)

# Two attention blocks in a shared parameterization.
for x, color in [(322, TEAL), (907, BLUE)]:
    arrow(x, 273, x, 296, color)
box(26, 298, 1148, 77, fill=PALE_NEUTRAL, edge="#B5C4C8", radius=6)
line(383, 311, 383, 362)
line(785, 311, 785, 362)
label(52, 324, "Candidate self-attention", 20, weight="bold", color=TEAL)
label(52, 350, r"One state $h_i$ per candidate", 17.3)
for row in range(6):
    for col in range(6):
        tone = TEAL if row < 3 and col < 3 else BLUE if row >= 3 and col >= 3 else "#D9E1E2"
        box(408+col*7, 315+row*7, 5.7, 5.7, fill=tone, edge="none", z=3)
label(465, 324, "Shared attention layers", 20, weight="bold", color=INK)
label(465, 350, f"{MODEL['layers']} layers · {MODEL['heads']} heads · width {MODEL['width']}", 17.4)
label(807, 324, "Scene and record self-attention", 19.2, weight="bold", color=BLUE)
label(807, 350, r"Scene $s$ and mean on-ball anchor state $u$", 16.4)

# Heads operate on the two encoded streams. Local input labels specify which state each head reads.
for x, color in [(322, TEAL), (907, BLUE)]:
    arrow(x, 377, x, 399, color)
box(26, 401, 1148, 289, fill="white", edge="#BAACCA", radius=7)
panel_title(44, 428, "c", "Joint decoding", PURPLE)
label(1155, 429, r"$k$  time bin      $i$  candidate      $z$  zone      $a$  action",
      16.5, align="right", color=MUTED)
line(45, 451, 1154, 451, color="#D0C7D7")
line(347, 467, 347, 585, color="#D7CEDD")
line(749, 467, 749, 585, color="#D7CEDD")

label(47, 481, "Waiting time", 22, weight="bold", color=INK)
label(47, 516, r"8 hazard rates from scene $s$", 18)
label(47, 548, r"Bin mass $w_k$ up to half-end", 17.5)
label(47, 574, r"Survival to half-end $S_R$", 17.5)

label(371, 481, "Candidate and zone", 22, weight="bold", color=INK)
label(371, 516, "One softmax over 24 × 9 cells", 18)
label(371, 548, r"Scene $s$, anchor $u$, zone and candidate $h_i$", 16.2)
gate(371, 575, "T")
label(402, 575, r"Time-bin embedding $e_k$", 17.2)

label(771, 481, "Action in each cell", 22, weight="bold", color=INK)
label(771, 516, "18-class softmax for every cell", 18)
label(771, 548, r"Scene $s$, anchor $u$ and zone", 16.5)
gate(771, 575, "T")
label(802, 575, r"Time bin $e_k$", 17.2)
gate(944, 575, "A")
label(976, 575, r"Candidate $h_i$", 17.2)

# Parallel branches enter the same probability calculation.
for x in [189, 547, 960]:
    arrow(x, 589, x, 607, PURPLE)
box(40, 608, 1120, 69, fill=PALE_PURPLE, edge="none", radius=4)
label(54, 627, "Joint forecast given another event before half-end", 16.4, weight="bold", color=PURPLE)
label(54, 655, r"$P(i,z,a\mid T\leq R,x)=\sum_{k=1}^{8}\frac{w_k}{1-S_R}\,P(i,z\mid k,x)\,P(a\mid i,z,k,x)$",
      21, color=INK)
line(850, 619, 850, 666, color="#D0C7D7")
label(871, 627, "Half-end survival", 16.4, weight="bold", color=PURPLE)
label(871, 655, r"$P(T>R\mid x)=S_R$", 20.5, color=INK)

# The key is generated from the five registered configuration files.
line(26, 714, 1174, 714, color=INK, width=1.4)
label(27, 740, "Ablations", 22.5, weight="bold", color=INK)
label(153, 741, "Letters identify the inputs removed in each configuration.", 17, color=MUTED)
label(28, 772, "Candidate information", 17.2, weight="bold", color=TEAL)
label(424, 772, "Match process", 17.2, weight="bold", color=BLUE)
label(793, 772, "Joint decoding", 17.2, weight="bold", color=PURPLE)
key_row(28, 800, "group_only")
label(28, 830, "Keeps the position group, team", 16.5, color=MUTED)
label(28, 852, "and query-time participation.", 16.5, color=MUTED)
key_row(424, 800, "anchor_only")
label(424, 830, "Keeps the scene and all", 16.5, color=MUTED)
label(424, 852, "query-time window records.", 16.5, color=MUTED)
for j, name in enumerate(["no_actor_action_coupling", "no_time_coupling", "uncoupled_decoder"]):
    key_row(793, 800+j*29, name)


if __name__ == "__main__":
    title = "PLACE: forecasting the next on-ball event"
    fig.savefig(OUT / "place_overview.svg", metadata={"Title": title, "Date": None})
    fig.savefig(OUT / "place_overview.pdf", metadata={"Title": title, "CreationDate": None})
    fig.savefig(OUT / "place_overview.png", dpi=300)
