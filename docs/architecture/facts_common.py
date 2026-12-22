"""The facts of one model (facts.json in the folder given on the command line), as short names for the draw scripts."""
import json
import os
import sys

if len(sys.argv) != 2:
    sys.exit("usage: python <draw script> <model folder with facts.json>")
OUT = sys.argv[1]
F = json.load(open(os.path.join(OUT, "facts.json")))
NAME = F["name"]
GD, GH = F["data_grid"]["name"], F["latent_grid"]["name"]                 # e.g. N320, O96
ND, NH = F["data_grid"]["nodes"], F["latent_grid"]["nodes"]
D, T, V = F["latent_dim"], F["input_times"], F["input_variables"]
AD, AH = F["node_attributes"].get("data", "?"), F["node_attributes"].get("hidden", "?")
NCOL = T * V + AD if isinstance(AD, int) else f"{T}×{V} + A"
EH, EDH = F["encoder"]["heads"], F["encoder"]["head_dim"]
DH, DDH = F["decoder"]["heads"], F["decoder"]["head_dim"]
PL, PH, PDH = F["processor"]["layers"], F["processor"]["heads"], F["processor"]["head_dim"]
K = 2 * F["processor"]["window"] + 1 if F["processor"].get("window") else "K"
ENC_E, DEC_E = F["encoder"]["edges"], F["decoder"]["edges"]
ENC_EDGES = f"{ENC_E['min']}-{ENC_E['max']} edges, mean {ENC_E['mean']}"
DEC_EDGES = str(DEC_E["min"]) if DEC_E["min"] == DEC_E["max"] else f"{DEC_E['min']}-{DEC_E['max']}"
SQ = EDH ** 0.5


def n(x):
    return f"{x:,}" if isinstance(x, int) else str(x)


def save(fig, name, dpi=120):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    print(f"-> {path}")
