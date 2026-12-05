# C1 — Microsoft Graphormer-base / PCQM4Mv2

The pinned Graphormer checkpoint runs in FP32. RDKit/OGB-compatible preprocessing
produces seven graph tensors; the candidate returns one finite prediction per
graph. The trusted evaluator computes mean absolute error (MAE) in eV.
Molecule IDs and HOMO–LUMO references remain outside candidate inputs.

The frozen 4,096-row panel and exact checkpoint must be prepared in the local asset environment. Implementations must support the variable graph sizes admitted by the task. Public material contains no scored molecule identifier or target. Downstream quality is evaluated separately on the frozen panel.

Self-check reports MAE on the first 128 labeled molecules in official PCQM4Mv2
train split order, using the same graph preprocessing and metric as formal quality.
These public molecules are separate from the formal validation panel.
