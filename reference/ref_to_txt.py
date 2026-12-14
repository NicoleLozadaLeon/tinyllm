"""reference.json -> reference.txt, so that the C++ test needs no JSON library.

  python ref_to_txt.py export/trained/reference.json export/trained/reference.txt

Line 1: the 7 numbers of the config. Line 2: the number of entries. Then three lines per entry:
"n id ..." (prompt), "vocab logit ..." (last_logits), "g id ..." (greedy).
"""
import json
import sys

KEYS = ["vocab_size", "d_model", "n_layers", "n_heads", "context", "conv_width", "window"]

ref = json.load(open(sys.argv[1]))
with open(sys.argv[2], "w") as f:
    f.write(" ".join(str(ref["config"][k]) for k in KEYS) + "\n")
    f.write(f"{len(ref['entries'])}\n")
    for e in ref["entries"]:
        for key in ("prompt", "last_logits", "greedy"):
            values = e[key]
            f.write(f"{len(values)} " + " ".join(repr(v) for v in values) + "\n")
print(f"{len(ref['entries'])} entries -> {sys.argv[2]}")
