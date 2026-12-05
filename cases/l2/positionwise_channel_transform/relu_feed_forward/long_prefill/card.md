# ReLU feed-forward — long causal prefill

One OPT source package contains shallow/middle/deep scoring inputs at layers
0/6/11. Every depth role uses the same first 160-token causal prefix from the
frozen LAMBADA workload and captures the real input to the layer `fc1` module
after OPT's `final_layer_norm`.

The timed computation is the exact biased `Linear -> ReLU -> Linear` branch. LayerNorm,
residual addition, materialized-file loading, and host-to-device transfer are outside the
timed boundary. The separate public proxy exists only for ABI debugging and
self-check.
