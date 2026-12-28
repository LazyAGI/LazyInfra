"""Extract a static Model IR from a local Transformers causal LM configuration."""
from functools import partial

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from ...common.contracts import validate


class Decoder(torch.nn.Module):
    def __init__(self, config, name=None, version="v1", *, model=None):
        super().__init__()
        self.model_name = name or type(config).__name__.removesuffix("Config")
        self.model_version = version
        self.model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16) if model is None else model
        self.config = self.model.config
        self.tied = self.model.get_input_embeddings().weight is self.model.get_output_embeddings().weight

    def configuration(self):
        c = self.config
        rotary = getattr(c, "partial_rotary_factor", 1)
        validate(rotary == 1, "missing_semantics", "partial_rotary_factor", rotary, 1)
        params = dict(hidden_size=c.hidden_size, vocab_size=c.vocab_size, layers=c.num_hidden_layers,
                      heads=c.num_attention_heads)
        if getattr(c, "num_key_value_heads", None) not in (None, c.num_attention_heads):
            params["kv_heads"] = c.num_key_value_heads
        if getattr(c, "head_dim", None) and c.head_dim * c.num_attention_heads != c.hidden_size:
            params["head_width"] = c.head_dim
        return params

    def forward(self, ids):
        # Concrete metadata avoids tracing framework mask construction and KV cache management.
        mask = torch.empty((1, 1, self.length, self.length), device="meta", dtype=torch.bfloat16)
        positions = torch.arange(self.length, device="meta")
        return self.model(ids, attention_mask=mask, cache_position=positions, use_cache=False).logits


def factory(path, name, version):
    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                        attn_implementation="eager")
    return partial(Decoder, config, name, version)


if __name__ == "__main__":
    from .__main__ import main
    main("transformers")
