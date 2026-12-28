"""Construct the model selected by the MS-Swift registry without downloading weights."""
import torch
from swift.model import get_model_processor

from .transformers import Decoder


def factory(path, name, version, *, model_type=None):
    folder = path if path.is_dir() else path.parent

    def build():
        model, _ = get_model_processor(str(folder), model_type=model_type, torch_dtype=torch.bfloat16,
                                       attn_impl="eager", return_dummy_model=True, download_model=False,
                                       device_map="meta", use_hf=True)
        return Decoder(model.config, name, version, model=model)

    return build
