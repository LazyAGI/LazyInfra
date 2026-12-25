"""Map image patches to merged feature rows and then to token positions."""
from math import prod

from .residual import add
from .tensor import segment


def merge_patches(builder, features, image):
    """Reduce the original grid into one row per merged image patch."""
    return segment(builder, features, "patch_merge", len(image.merge), prod(image.grid))


def scatter_patches(builder, tokens, features, positions):
    """Sum visual contributions at the selected token positions."""
    count = len(positions)
    scattered = segment(builder, features, "patch_positions", tokens.spec.shape[0], count, count)
    return add(builder, tokens, scattered)
