# strided_conv_glu_branch / gated_conv_path

**Level** L2 · **Family** regular_neighborhood_mixing · **Operation** `strided_glu_conv1d`

## Task
Produce a kernel/solution whose output matches the baseline `torch_ref` within the
quality gate, and runs faster than it. The baseline is the vendored reference for
`convolution_reference` (generator `toy_convolution`).

## Operation
One strided convolution produces the value and gate channels together:

    V, G = conv1d(X, W_2C, bias, stride=8, padding=4).chunk(2, dim=1)
    Y = V * sigmoid(G)

## Shapes / parameters
`seq_len=1292`, `batch_size=1`, `channels=1024`, `kernel_size=8`, `stride=8`

- **Reference dtype:** `fp32`
- **Input class:** random — generated deterministically from `seed`.

## Scoring
- **Quality gate (hard):** `output_cosine ≥ 0.95` AND
  `relative_l2 ≤ 0.35`.
- **Score:** uncapped `baseline_latency_ms / candidate_latency_ms`;
  a quality-gate failure stores `speedup_score=0.0` and contributes the baseline fallback
  `1.0` during geometric aggregation.
