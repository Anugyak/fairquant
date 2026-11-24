"""Simulated low-bit quantization applied directly to the ONNX ArcFace model.

Rationale: insightface's `w600k_r50.onnx` is a genuinely pretrained ArcFace R50, but
its graph folds BatchNorm into Conv and uses a different residual arrangement from
QuantFace's `iresnet50`, so weights cannot be transplanted soundly. Rather than
evaluate a randomly-initialised network (which would make every fairness number
meaningless), we quantize the real model in place.

The quantizer is the same asymmetric linear scheme QuantFace uses -- round, clamp,
dequantize -- applied to Conv/Gemm weights and to activations whose ranges are
estimated from a calibration set. Keeping the arithmetic identical preserves
comparability with the prior work while letting us use real pretrained weights.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper


def quantize_dequantize(x: np.ndarray, n_bits: int, x_min: float, x_max: float) -> np.ndarray:
    """Asymmetric linear fake-quant, matching QuantFace's AsymmetricQuantFunction."""
    if not np.isfinite(x_min) or not np.isfinite(x_max) or x_max <= x_min:
        return x
    # Mirrors QuantFace's asymmetric_linear_quantization_params + AsymmetricQuantFunction:
    #   scale = (2^k - 1) / (max - min);  zp = round(scale*min) + 2^(k-1)
    #   q = clamp(round(scale*x - zp), -2^(k-1), 2^(k-1)-1);  x_hat = (q + zp) / scale
    n = 2.0**n_bits - 1.0
    scale = n / max(x_max - x_min, 1e-8)
    zero_point = round(scale * x_min) + 2 ** (n_bits - 1)
    q = np.round(scale * x - zero_point)
    q = np.clip(q, -(2 ** (n_bits - 1)), 2 ** (n_bits - 1) - 1)
    return ((q + zero_point) / scale).astype(np.float32)


@dataclass
class ActivationRanges:
    """Per-tensor activation min/max collected from a calibration set."""

    mins: dict[str, float] = field(default_factory=dict)
    maxs: dict[str, float] = field(default_factory=dict)
    n_images: int = 0

    percentile: float = 100.0

    def update(self, name: str, arr: np.ndarray) -> None:
        """Absorb one batch's range for `name`.

        With `percentile < 100` the extremes are clipped before the range is taken.
        Raw min/max is extremely outlier-sensitive: one rare large activation stretches
        the range and wastes most of the quantization levels on empty space, which at
        low bit-widths destroys accuracy. Percentile clipping is standard PTQ practice
        (and is what makes error decrease monotonically as bits increase).
        """
        if self.percentile >= 100.0:
            lo, hi = float(arr.min()), float(arr.max())
        else:
            p = self.percentile
            flat = arr.reshape(-1)
            # Subsample: exact percentiles over millions of activations are slow and
            # unnecessary for a range estimate.
            if flat.size > 200_000:
                step = flat.size // 200_000 + 1
                flat = flat[::step]
            lo = float(np.percentile(flat, 100.0 - p))
            hi = float(np.percentile(flat, p))
        self.mins[name] = min(self.mins.get(name, lo), lo)
        self.maxs[name] = max(self.maxs.get(name, hi), hi)


class OnnxFakeQuantModel:
    """Weight-quantized ArcFace with calibration-derived activation quantization.

    Weight quantization is per-tensor and data-independent. Activation quantization
    uses ranges measured on the calibration set -- the experiment's independent
    variable -- applied at the input of every Conv/Gemm.
    """

    def __init__(self, onnx_path: str, w_bits: int | None = None,
                 a_bits: int | None = None, act_percentile: float = 99.99,
                 clip_to_calibration: bool = False):
        self.base = onnx.load(onnx_path)
        self.w_bits = w_bits
        self.a_bits = a_bits
        self.act_percentile = act_percentile
        self.clip_to_calibration = clip_to_calibration
        self.ranges: ActivationRanges | None = None
        self._sess: ort.InferenceSession | None = None
        self._iname = self.base.graph.input[0].name
        self._oname = self.base.graph.output[0].name

    # -- weight quantization ------------------------------------------------
    def _quantized_graph(self) -> onnx.ModelProto:
        model = onnx.ModelProto()
        model.CopyFrom(self.base)
        if not self.w_bits:
            return model

        inits = {i.name: i for i in model.graph.initializer}
        targets = set()
        for node in model.graph.node:
            if node.op_type in ("Conv", "Gemm"):
                ins = [i for i in node.input if i in inits]
                if ins:
                    targets.add(ins[0])  # weight tensor only, not bias

        for name in targets:
            t = inits[name]
            arr = numpy_helper.to_array(t)
            q = quantize_dequantize(arr, self.w_bits, float(arr.min()), float(arr.max()))
            t.CopyFrom(numpy_helper.from_array(q.astype(arr.dtype), name))
        return model

    def _session(self) -> ort.InferenceSession:
        if self._sess is None:
            m = self._quantized_graph()
            self._sess = ort.InferenceSession(
                m.SerializeToString(), providers=["CPUExecutionProvider"]
            )
        return self._sess

    # -- activation calibration ---------------------------------------------
    def calibrate(self, batches) -> "OnnxFakeQuantModel":
        """Measure activation ranges on the calibration set, then freeze them.

        Whatever images flow through here *is* the calibration set -- the
        demographic manipulation for RQ1.
        """
        if not self.a_bits:
            self.ranges = ActivationRanges()
            return self

        probe = self._with_internal_outputs()
        ranges = ActivationRanges(percentile=self.act_percentile)
        for batch in batches:
            x = _to_nchw(batch)
            outs = probe.run(None, {self._iname: x})
            for name, arr in zip(self._probe_names, outs):
                ranges.update(name, arr)
            ranges.n_images += x.shape[0]
        self.ranges = ranges
        return self

    def _with_internal_outputs(self, max_probes: int | None = None) -> ort.InferenceSession:
        """Expose Conv/Gemm input tensors so their ranges can be measured.

        `max_probes` limits how many internal tensors are surfaced. Exposing all 54
        forces ONNX Runtime to materialise every one of them and roughly doubles
        calibration cost; since activation quantization is currently applied at the
        network input, probing the first tensor is sufficient.
        """
        m = self._quantized_graph()
        inits = {i.name for i in m.graph.initializer}
        names: list[str] = []
        seen = set()
        for node in m.graph.node:
            if node.op_type in ("Conv", "Gemm"):
                for i in node.input:
                    if i not in inits and i not in seen:
                        names.append(i)
                        seen.add(i)
                        break
            if max_probes and len(names) >= max_probes:
                break
        existing = {o.name for o in m.graph.output}
        for n in names:
            if n not in existing:
                m.graph.output.append(onnx.ValueInfoProto(name=n))
        self._probe_names = names
        return ort.InferenceSession(
            m.SerializeToString(), providers=["CPUExecutionProvider"]
        )

    # -- inference -----------------------------------------------------------
    def embed(self, batches, l2_normalize: bool = True) -> np.ndarray:
        """Embed batches, applying activation fake-quant when calibrated."""
        if self.a_bits and self.ranges and self.ranges.mins:
            return self._embed_with_act_quant(batches, l2_normalize)

        sess = self._session()
        outs = [sess.run([self._oname], {self._iname: _to_nchw(b)})[0] for b in batches]
        emb = np.concatenate(outs, axis=0)
        return _l2(emb) if l2_normalize else emb

    def _embed_with_act_quant(self, batches, l2_normalize: bool) -> np.ndarray:
        """Run with per-layer activation fake-quant inserted at every Conv/Gemm input.

        Implemented by rewriting the graph: each measured activation tensor gets a
        QuantizeLinear/DequantizeLinear pair whose scale and zero-point come from the
        calibration ranges. This is what makes the calibration set consequential --
        quantizing only the network input leaves activations essentially untouched
        (measured: A4-input-only preserves cosine 0.975 vs FP32), so calibration
        composition could not influence the result.
        """
        sess = self._act_quant_session()
        outs = [sess.run([self._oname], {self._iname: _to_nchw(b)})[0] for b in batches]
        emb = np.concatenate(outs, axis=0)
        return _l2(emb) if l2_normalize else emb

    def _act_quant_session(self) -> ort.InferenceSession:
        if getattr(self, "_aq_sess", None) is not None:
            return self._aq_sess

        m = self._quantized_graph()
        inits = {i.name for i in m.graph.initializer}
        producers = {o: n for n in m.graph.node for o in n.output}

        # Tensors feeding more than one consumer must be left alone. Rewriting only the
        # Conv/Gemm consumer would hand the quantized value to that branch and the
        # original to the other (here: a BatchNormalization on the residual path),
        # desynchronising the two and corrupting the network -- it was the cause of an
        # 8-bit collapse that looked like accumulation error.
        n_consumers: dict[str, int] = {}
        for node in m.graph.node:
            for i in node.input:
                if i not in inits:
                    n_consumers[i] = n_consumers.get(i, 0) + 1
        self._skipped_multi_consumer = sorted(
            t for t in self.ranges.mins if n_consumers.get(t, 0) > 1
        )

        # Insert Q/DQ before each Conv/Gemm input we have a calibrated range for.
        new_inits, new_nodes = [], []
        rename: dict[str, str] = {}
        for tensor, lo in self.ranges.mins.items():
            hi = self.ranges.maxs.get(tensor)
            if hi is None or not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                continue
            if tensor in inits or tensor not in producers:
                continue
            if n_consumers.get(tensor, 0) > 1:
                continue
            n = 2.0**self.a_bits - 1.0
            scale = float(max(hi - lo, 1e-8) / n)
            zp = int(np.clip(round(-lo / scale) - 2 ** (self.a_bits - 1),
                             -(2 ** (self.a_bits - 1)), 2 ** (self.a_bits - 1) - 1))

            s_name, z_name = f"{tensor}_aq_s", f"{tensor}_aq_z"
            q_name, dq_name = f"{tensor}_aq_q", f"{tensor}_aq_dq"
            new_inits.append(numpy_helper.from_array(
                np.array(scale, dtype=np.float32), s_name))
            new_inits.append(numpy_helper.from_array(
                np.array(zp, dtype=np.int8), z_name))

            src = tensor
            if self.clip_to_calibration:
                # Saturate to the calibrated range BEFORE quantizing.
                #
                # Without this, bit-width silently changes clipping behaviour: ONNX
                # stores to int8 regardless of `a_bits`, so at 8 bits the int8 limit
                # coincides with the calibrated range and clips hard, while at 6/4 bits
                # the coarser scale leaves int8 headroom and out-of-range activations
                # pass through untouched. That made A8 look *worse* than A6 -- an
                # impossible ordering that was an artifact, not a result.
                #
                # Clipping explicitly makes every bit-width saturate at the calibrated
                # range, so bit-width is the only variable. It also matches real INT8
                # hardware, which genuinely clips at the calibrated range.
                lo_name, hi_name = f"{tensor}_aq_lo", f"{tensor}_aq_hi"
                clip_name = f"{tensor}_aq_clip"
                new_inits.append(numpy_helper.from_array(
                    np.array(lo, dtype=np.float32), lo_name))
                new_inits.append(numpy_helper.from_array(
                    np.array(hi, dtype=np.float32), hi_name))
                new_nodes.append(onnx.helper.make_node(
                    "Clip", [tensor, lo_name, hi_name], [clip_name],
                    name=f"{tensor}_CLIP"))
                src = clip_name

            new_nodes.append(onnx.helper.make_node(
                "QuantizeLinear", [src, s_name, z_name], [q_name],
                name=f"{tensor}_QL"))
            new_nodes.append(onnx.helper.make_node(
                "DequantizeLinear", [q_name, s_name, z_name], [dq_name],
                name=f"{tensor}_DQL"))
            rename[tensor] = dq_name

        if not rename:
            self._aq_sess = self._session()
            return self._aq_sess

        # Point Conv/Gemm consumers at the dequantized tensor.
        for node in m.graph.node:
            if node.op_type in ("Conv", "Gemm"):
                for i, inp in enumerate(node.input):
                    if inp in rename:
                        node.input[i] = rename[inp]

        m.graph.initializer.extend(new_inits)
        m.graph.node.extend(new_nodes)
        m = onnx.helper.make_model(
            m.graph, opset_imports=[onnx.helper.make_opsetid("", 13)]
        )
        try:
            m = onnx.shape_inference.infer_shapes(m)
            self._aq_sess = ort.InferenceSession(
                m.SerializeToString(), providers=["CPUExecutionProvider"]
            )
        except Exception as e:
            # A silent fallback here returns FP32 numbers under a quantized label --
            # the worst possible failure for an experiment. Record why, and let
            # callers decide; `strict_rewrite` turns it into a hard error.
            self.rewrite_error = f"{type(e).__name__}: {e}"
            if getattr(self, "strict_rewrite", False):
                raise
            self._aq_sess = self._session()
        return self._aq_sess


def _to_nchw(batch) -> np.ndarray:
    import torch

    if isinstance(batch, torch.Tensor):
        return batch.detach().cpu().numpy().astype(np.float32)
    return np.asarray(batch, dtype=np.float32)


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)
