# ESM-1v member 1 / ProteinGym 12-assay panel

Slot B2 binds the official ESM-1v member-1 checkpoint and a frozen
12-assay ProteinGym panel. From the 40,200 source variants, 64 per assay
(768 total) are reserved for public self-check; the remaining 39,432 are
used for formal grading. The scoring strategy is wild-type marginals. The trusted
evaluator computes Spearman rho within each assay and reports their macro mean,
without shifting or rescaling it. Both self-check and grading apply the quality
limit to `abs(candidate_rho - baseline_rho) / abs(baseline_rho)`.

Each assay uses one wild-type sequence forward pass in FP32. Mutation scores
are the mutant-minus-wild-type log probabilities at the corresponding residue
positions. Candidate inputs contain protein tokens and mutation indices;
experimental DMS scores remain in the trusted evaluator.
