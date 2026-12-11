"""Conversions of a frozen checkpoint.

INT8 changes how weights are stored. Structured pruning deletes hidden units
and shrinks the matrices. Low-rank factorization replaces one map with two
thinner ones. Recovery is a capped Adam fine-tune of a converted copy. The
baseline checkpoint is not updated by any of these functions.
"""

from nef.convert.int8 import (
    Int8Network,
    dequantize_network,
    forward_int8,
    quantize_network,
    stored_bytes,
)
from nef.convert.low_rank import low_rank
from nef.convert.prune import structured_prune
from nef.convert.recover import RECOVERY_STEPS, recover

__all__ = [
    "Int8Network",
    "RECOVERY_STEPS",
    "dequantize_network",
    "forward_int8",
    "low_rank",
    "quantize_network",
    "recover",
    "stored_bytes",
    "structured_prune",
]
