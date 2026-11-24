# Research record

These notes were written as the work happened, not reconstructed afterwards. They
include the dead ends and the mistakes, because several of those changed the result —
the experiment was redesigned twice after measurements showed the original design could
not have answered its own question.

Read in order, they are the full audit trail from "is this question even open?" to a
result replicated across three models.

| # | Note | What it covers |
|---|------|----------------|
| — | [PROPOSAL.md](PROPOSAL.md) | The research proposal: motivation, questions, method, plan |
| 01 | [Literature scan](01-literature-scan.md) | Prior work, dataset access tiers, what was already published |
| 02 | [Novelty verdict](02-novelty-verdict.md) | Is the question open? Includes the 5.9:1 skew found in the prior work's own calibration data |
| 03 | [Feasibility proven](03-feasibility-PROVEN.md) | Quantization verified running on an M4 MacBook Air |
| 04 | [Toolchain verified](04-toolchain-verified.md) | Apple Silicon constraints, measured empirically rather than assumed |
| 05 | [Statistical power problem](05-first-results-POWER-PROBLEM.md) | Canonical LFW yields 5 African and 1 Indian impostor pair — and how the protocol was rebuilt |
| 06 | [Interim null result](06-interim-null-result.md) | A null, and the ablation showing the design could not have detected its own hypothesis |
| 07 | [Activation-quant debugging](07-activation-quant-debugging.md) | Two bugs and one design insight: clipping, not rounding, is the damage mechanism |
| 08 | [**Main result**](08-MAIN-RESULT-h1-falsified.md) | H1 falsified: the damage ordering is fixed by the model, not the calibration set |
| 09 | [Model invariance](09-model-invariance-REPLICATES.md) | Replication across 3 models, 2 training corpora, a 19× parameter range |
| 10 | [RFW access request](10-rfw-access-request.md) | Appendix: how to obtain the gated benchmark this work does *not* rely on |

## The short version

The hypothesis was that the demographic composition of a post-training quantization
calibration set determines which subgroup the compressed model fails on. It does not.

Across 6 calibration conditions × 3 seeds × 3 models, African faces are the worst-served
subgroup in **18 of 18** cells — including when calibrating *exclusively on African
faces*. The disparity ratio is invariant to calibration composition within each model
(sd ≤ 0.007) and varies substantially between models (1.10 to 1.19).

Two mitigations were tested and both failed: rebalancing who is in the calibration set,
and giving each subgroup its own calibration range. The second made the disparity
slightly worse — it redistributes rather than reduces.

The practical implication is that calibration is the wrong lever. Architecture and
training are where the disparity lives.

This also offers a mechanism for an unexplained result in the prior work (Neto et al.,
BIOSIG 2023 Best Paper), which found that synthetic calibration data reduces racial bias
but could only speculate as to why. The evidence here points to range *width* rather
than demographic composition — consistent with the fact that their own synthetic set was
5.9:1 skewed and still helped.

Caveats are stated in note 08 and in [../ETHICS.md](../ETHICS.md). The most important
one: clipping rate is a mechanism-level proxy, and has not yet been corroborated against
end-to-end verification accuracy.
