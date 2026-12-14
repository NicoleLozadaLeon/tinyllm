"""Margin between the two best logits of PyTorch at greedy step k (the near-tie rule of section 5).

  python near_tie.py export/trained/model.pt export/trained/reference.json ENTRY K
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Config, TinyLLM  # noqa: E402

ckpt = torch.load(sys.argv[1], map_location="cpu")
model = TinyLLM(Config(**ckpt["config"]))
model.load_state_dict(ckpt["model"])
model.eval()
entry = json.load(open(sys.argv[2]))["entries"][int(sys.argv[3])]
k = int(sys.argv[4])                         # first greedy position where the tokens differ
sequence = entry["prompt"] + entry["greedy"][:k]
with torch.no_grad():
    logits, _ = model(torch.tensor([sequence]))
top = torch.topk(logits[0, -1], 2)
print("top-2 ids", top.indices.tolist(), "logits", top.values.tolist(),
      "gap", float(top.values[0] - top.values[1]))
