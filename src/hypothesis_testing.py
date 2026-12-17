import numpy as np


def near_mask(words, targets, r):
    flags = np.fromiter((w in targets for w in words), dtype=int)
    prefix = np.r_[0, flags.cumsum()]
    idx = np.arange(len(flags))
    return (
        prefix[np.minimum(len(words), idx + r + 1)]
        - prefix[np.maximum(0, idx - r)]
        - flags
        > 0
    )
