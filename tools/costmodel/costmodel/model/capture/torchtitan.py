"""Construct a TorchTitan Llama 3 decoder from local TransformerModelArgs."""
from functools import partial
import json
from types import SimpleNamespace

import torch
from torchtitan.models.llama3.model.model import Transformer, TransformerModelArgs


class Decoder(torch.nn.Module):
    def __init__(self, args, name, version):
        super().__init__()
        self.model_name, self.model_version = name, version
        self.model = Transformer(args)
        intermediate = self.model.layers["0"].feed_forward.w1.out_features
        self.config = SimpleNamespace(**vars(args), intermediate_size=intermediate,
                                      rms_norm_eps=args.norm_eps, hidden_act="silu")

    def configuration(self):
        c = self.config
        params = dict(hidden_size=c.dim, vocab_size=c.vocab_size, layers=c.n_layers, heads=c.n_heads,
                      max_seq_len=self.model.freqs_cis.shape[0])
        if c.n_kv_heads not in (None, c.n_heads):
            params["kv_heads"] = c.n_kv_heads
        return params

    def forward(self, ids):
        return self.model(ids)


def factory(path, name, version):
    config = path / "config.json" if path.is_dir() else path
    args = TransformerModelArgs(**json.loads(config.read_text()))
    return partial(Decoder, args, name, version)
