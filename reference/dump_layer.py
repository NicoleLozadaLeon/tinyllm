"""Prints the first values of the activation after each sub-block of the last position, to find the
first operation where an engine diverges from PyTorch.

  python dump_layer.py export/trained/model.pt export/trained/reference.json 2   (entry index)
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
prompt = json.load(open(sys.argv[2]))["entries"][int(sys.argv[3])]["prompt"]
idx = torch.tensor([prompt])
with torch.no_grad():
    x = model.tok_emb(idx) + model.pos_emb(torch.arange(len(prompt)))
    print("embed        ", x[0, -1, :4].tolist())
    for layer, block in enumerate(model.blocks):
        n1 = block.ln1(x)
        print(layer, "ln1        ", n1[0, -1, :4].tolist())
        x = x + block.conv(n1)
        print(layer, "conv + res ", x[0, -1, :4].tolist())
        a, _, _ = block.attn(block.ln2(x))
        x = x + a
        print(layer, "attn + res ", x[0, -1, :4].tolist())
        x = x + block.mlp(block.ln3(x))
        print(layer, "mlp + res  ", x[0, -1, :4].tolist())
    print("logits       ", (model.ln_f(x) @ model.tok_emb.weight.t())[0, -1, :4].tolist())
