# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""KACo L1 scoring-input materialization APIs.

Each logical case provides its input types and direct input generator.
The case_generator module selects the implementation from each case metadata.
"""

from . import (
    batched_gemm,
    dense_gemm,
    depthwise_convolution,
    grouped_gemm,
    indexed_dot_product,
    indexed_sum,
    regular_convolution,
)
from .dense_gemm import (
    DenseGemmContractError,
    DenseGemmInstance,
    derive_component_seed,
    materialize_instance,
)

__all__ = [
    "batched_gemm",
    "dense_gemm",
    "indexed_dot_product",
    "indexed_sum",
    "DenseGemmContractError",
    "DenseGemmInstance",
    "derive_component_seed",
    "materialize_instance",
    "depthwise_convolution",
    "grouped_gemm",
    "regular_convolution",
]
