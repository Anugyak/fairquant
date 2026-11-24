# Ethics and responsible use

This repository studies **demographic bias in face recognition** in order to measure and
reduce it. Face recognition is a technology with a documented record of harm, and work
that touches it carries obligations even when the work is critical of it. This document
states what those obligations are taken to be here.

## Intended use

Measurement and auditing of existing face recognition systems for demographic
disparity, in a non-commercial research context.

## Uses this work does not support

- Deploying, operating, or improving a face recognition system for surveillance,
  policing, border control, or any identification of people without their consent
- Identifying, tracking, or profiling any individual
- Inferring race, ethnicity, or any demographic attribute about a real person as an end
  in itself

The demographic classifier used here exists solely to partition a benchmark into
subgroups so that per-subgroup error rates can be computed. Treating its output as a
fact about any individual is a misuse of it.

## What is and is not distributed

No face images, demographic annotations, or model weights are included in this
repository. Every asset is downloaded by the user from its original source, under that
source's own terms — several of which restrict use to non-commercial research. The
burden of complying with those terms sits with whoever runs the code.

## Limitations that bear on interpretation

**Demographic labels are predicted, not self-reported.** They come from a classifier
trained on FairFace and are reduced to one label per identity by majority vote. They
record what a model infers from a photograph. They are not ground truth about anyone's
identity, and they carry that model's own biases into every downstream number.

**The race taxonomy is imposed, not natural.** The four categories here (Caucasian,
African, Asian, Indian) come from the RFW benchmark and are used so results stay
comparable to prior work. Race is socially constructed, not a property discoverable in
a face. Two FairFace classes — Middle Eastern and Latino_Hispanic — have no clean
counterpart in this taxonomy and are excluded rather than forced into a bucket; that
exclusion is itself a limitation, not a neutral choice.

**The benchmark is skewed.** LFW is predominantly Caucasian. The Indian subgroup has 120
images in total, and every number reported for it is correspondingly fragile. The
verification protocol used here is constructed, not canonical — see the README.

**Clipping rate is a mechanism proxy.** The primary results measure activation clipping,
not end-to-end verification accuracy. The two are related but not interchangeable, and
the distinction is load-bearing for any practical claim.

## On the findings

The central result is **negative**: rebalancing who appears in a quantization calibration
set does not change which subgroup a compressed model damages most. That finding should
not be read as "compression-induced bias is not a problem." It is the opposite — the
disparity is real, reproduces across three models and two training corpora, and proves
*harder* to fix than the obvious intervention suggests. It means the lever is in
architecture and training, not in calibration.

## Reporting

If you find an error in this work, or a use of it that conflicts with the above, please
open an issue.
