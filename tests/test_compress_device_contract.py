"""Device-contract regression for the compress lane (Kaggle v7 fix).

The Kaggle v7 compress run (Qwen2.5-0.5B, T4 CUDA) lost 9/12 methods to
``Expected all tensors to be on the same device``: CPU-created operands
(the HQQ-fallback shrink grids, the TurboQuant rotation matrix and
codebook, the bit-packing scratch) met CUDA weights, and every WSP
program-search trial died on the same boundary, collapsing
``autowsp_wsp_program``/``autowsp_wsp_single`` to a veto with KL=0.000.
The CPU-only smoke cannot see that class of bug, so this file runs the
*real* adapters against a tiny model on torch's ``meta`` device — the
one non-CPU device every build ships — under a TorchFunctionMode that
enforces the accelerator contract: any real-device operand mixing with
a meta operand inside a compute op raises ``DeviceContractError``,
exactly as CUDA did.

Host boundaries mirror real accelerators: ``t.to("cpu")``/``.cpu()``/
``.item()``/``tolist()``/``numpy()`` materialise deterministic host
values (shape-seeded), ``meta.copy_(real)`` passes (copy_ crosses
devices by design), and CPU integer/bool tensors are allowed in
*indexing* ops — PyTorch accepts host indices on every backend. CPU
scalars pass anywhere.

A static lint then keeps the class out for good: no bare
``torch.zeros/ones/empty/full/randn/tensor/arange/linspace/eye/...``
without ``device=`` in compress-path files; intentional host tensors
are explicit ``device="cpu"`` or allowlisted vendored serialisation.
"""

from __future__ import annotations

import ast
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

import autowsp.bench  # noqa: F401  (registers all adapter lanes)
from autowsp.bench.compress import COMPRESS_ADAPTERS
from autowsp.bench import methods as bm
from autowsp.core import quant
from autowsp.core.harness import ModelHarness

from tests.conftest import CharTokenizer
from tests.test_bench_dtypes import ToyBench

REPO = Path(__file__).resolve().parent.parent


class DeviceContractError(AssertionError):
    """A real (non-meta) operand mixed with a meta operand in a compute
    op — the Kaggle T4 'same device' failure, caught on CPU-only CI."""


_INDEX_DTYPES = {
    torch.int64, torch.int32, torch.int16, torch.int8,
    torch.uint8, torch.bool,
}

# ops whose non-meta operand may legitimately be a host index tensor
_INDEX_OPS = {
    "__getitem__", "__setitem__", "index", "index_select", "index_put_",
    "take", "take_along_dim", "gather", "embedding", "masked_select",
    "scatter", "scatter_", "scatter_add", "index_add", "index_add_",
    "index_copy", "index_copy_", "index_fill", "index_fill_", "select",
    "narrow", "nonzero",
}

# ops where real<->meta crossing is the mechanism, not the bug: device
# casts are handled by the materialisation branch before the check;
# copy_ writes across devices by design; the _has_compatible_* /
# shallow-copy plumbing is type interrogation, not compute.
_BOUNDARY = {
    "to", "_to_copy", "cpu", "cuda", "mps", "type_as", "copy_",
    "fill_", "zero_", "normal_", "uniform_", "record_stream",
    "_has_compatible_shallow_copy_type", "has_compatible_shallow_copy_type",
    "_is_same_size", "is_same_size", "get_device", "is_pinned",
    "pin_memory", "untyped_storage", "storage_offset", "data_ptr",
    "stride", "size", "shape", "ndim", "is_contiguous", "contiguous",
    "detach", "clone", "requires_grad_", "view", "reshape", "flatten",
    "permute", "transpose", "unsqueeze", "squeeze", "expand",
    "expand_as", "repeat", "movedim", "swapdims", "as_strided", "alias",
    "unbind", "split", "chunk", "t", "T", "dim", "numel", "nelement",
    "element_size", "is_conj", "conj", "resolve_conj", "resolve_neg",
    "new", "new_empty", "new_zeros", "new_ones", "new_full",
    "new_tensor", "type", "float", "half", "double", "long", "int",
    "short", "byte", "bool", "char", "uint8", "bfloat16",
}

# factories take meta args only as scalar bounds/shape sources — never
# an operand-mixing hazard; meta scalar args are substituted with host
# defaults first (a real kernel would .item() them).
_FACTORIES = {
    "zeros", "ones", "empty", "full", "randn", "rand", "randint",
    "randperm", "tensor", "as_tensor", "arange", "linspace", "logspace",
    "eye", "tril", "triu", "from_numpy", "scalar_tensor",
    "zeros_like", "ones_like", "empty_like", "full_like", "randn_like",
    "new_empty", "new_zeros", "new_ones", "new_full",
}


def _is_meta(t) -> bool:
    return isinstance(t, torch.Tensor) and t.is_meta


def _is_meta_scalar(t) -> bool:
    return _is_meta(t) and t.dim() == 0


def _iter_tensors(x):
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, (list, tuple, set)):
        for v in x:
            yield from _iter_tensors(v)
    elif isinstance(x, dict):
        for v in x.values():
            yield from _iter_tensors(v)


def _target_device(rest, kwargs):
    dev = kwargs.get("device")
    if dev is not None:
        return torch.device(dev)
    for a in rest:
        if isinstance(a, torch.device):
            return a
        if isinstance(a, torch.Tensor):
            return a.device
        if isinstance(a, str):
            try:
                return torch.device(a)
            except Exception:
                pass
    return None


def _target_dtype(rest, kwargs):
    dt = kwargs.get("dtype")
    if isinstance(dt, torch.dtype):
        return dt
    for a in rest:
        if isinstance(a, torch.dtype):
            return a
        if isinstance(a, torch.Tensor):
            return a.dtype
    return None


class DeviceContract(TorchFunctionMode):
    """Accelerator device contract enforced while a model runs on meta.

    Meta kernels check shapes/dtypes but not operand consistency across
    devices, so this mode does it for them. Host reads materialise
    deterministic values seeded by (shape, dtype) — repeated reads of a
    same-shape tensor agree, which keeps ``model_sha256`` and
    ``kl_to_base`` well-defined through the boundary.
    """

    def _real(self, t: torch.Tensor, dtype=None) -> torch.Tensor:
        """Deterministic host stand-in for a meta tensor's content."""
        dt = dtype or t.dtype
        seed = zlib.crc32(f"{tuple(t.shape)}|{t.dtype}".encode())
        g = torch.Generator().manual_seed(seed)
        shape = tuple(t.shape)
        if dt.is_floating_point:
            return torch.randn(shape, generator=g).to(dt)
        if dt == torch.bool:
            return (
                torch.randint(0, 2, shape, generator=g, dtype=torch.int64)
                .to(torch.bool)
            )
        return (
            torch.randint(0, 128, shape, generator=g, dtype=torch.int64)
            .to(dt)
        )

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, "__name__", str(func))
        t0 = args[0] if args else None

        # -- scalar host reads ------------------------------------------------
        if name in ("item", "__float__", "__index__", "__round__",
                    "__format__") and _is_meta(t0):
            if name == "__format__":
                spec = args[1] if len(args) > 1 else ""
                try:
                    return format(0.0, spec)
                except Exception:
                    return "0.0"
            return 0.0
        if name in ("__int__",) and _is_meta(t0):
            return 0
        if name in ("__bool__", "is_nonzero", "__nonzero__") and _is_meta(
                t0):
            return False
        if name == "tolist" and _is_meta(t0):
            return self._real(t0).tolist()
        if name in ("numpy", "__array__") and _is_meta(t0):
            return self._real(t0).numpy()

        # -- host materialisation (the sanctioned boundary) -------------------
        if name == "cpu" and _is_meta(t0):
            return self._real(t0)
        if name in ("to", "_to_copy") and _is_meta(t0):
            dev = _target_device(args[1:], kwargs)
            if dev is not None and dev.type == "cpu":
                return self._real(
                    t0, dtype=_target_dtype(args[1:], kwargs))
            # meta->meta / meta->accelerator falls through to the kernel

        if func is torch.equal:
            a, b = args[0], args[1]
            return bool(a.shape == b.shape and a.dtype == b.dtype)

        # -- factories: substitute meta scalar bounds with host defaults ------
        if name in _FACTORIES:
            args = tuple(
                0.0 if _is_meta_scalar(a) else a for a in args)
            kwargs = {
                k: (0.0 if _is_meta_scalar(v) else v)
                for k, v in kwargs.items()
            }
            return func(*args, **kwargs)

        # -- the contract -----------------------------------------------------
        meta_hit, real_hits = False, []
        for t in _iter_tensors((args, kwargs)):
            if _is_meta(t):
                meta_hit = True
            elif t.dim() > 0:  # host scalars are legal everywhere
                real_hits.append(t)
        if meta_hit and real_hits:
            if name in _BOUNDARY:
                bad = []
            elif name in _INDEX_OPS:
                bad = [t for t in real_hits
                       if t.dtype not in _INDEX_DTYPES]
            else:
                bad = real_hits
            if bad:
                devs = sorted({str(t.device) for t in bad})
                raise DeviceContractError(
                    f"{name}: meta operand mixed with {devs} operand(s) "
                    f"— the Kaggle 'Expected all tensors to be on the "
                    f"same device' bug; operands must live on the "
                    f"weight's device or cross an explicit boundary")
        return func(*args, **kwargs)


# --- a minimal model with the harness's expected surface, on meta ------------


class _Attn(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q_proj = torch.nn.Linear(d, d, bias=False)
        self.k_proj = torch.nn.Linear(d, d, bias=False)
        self.v_proj = torch.nn.Linear(d, d, bias=False)
        self.o_proj = torch.nn.Linear(d, d, bias=False)

    def forward(self, x):
        return self.o_proj(
            F.silu(self.q_proj(x) * self.k_proj(x)) + self.v_proj(x))


class _Mlp(torch.nn.Module):
    def __init__(self, d, inter):
        super().__init__()
        self.gate_proj = torch.nn.Linear(d, inter, bias=False)
        self.up_proj = torch.nn.Linear(d, inter, bias=False)
        self.down_proj = torch.nn.Linear(inter, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Block(torch.nn.Module):
    def __init__(self, d, inter):
        super().__init__()
        self.self_attn = _Attn(d)
        self.mlp = _Mlp(d, inter)

    def forward(self, x):
        x = x + self.self_attn(x)
        return x + self.mlp(x)


class _MiniLM(torch.nn.Module):
    """Tiny causal-LM surface: model.layers, config.hidden_size,
    embed_tokens, lm_head — enough for every compress hook path."""

    def __init__(self, vocab=256, d=64, inter=128, n_layers=3):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d)
        inner = torch.nn.Module()
        inner.embed_tokens = torch.nn.Embedding(vocab, d)
        inner.layers = torch.nn.ModuleList(
            [_Block(d, inter) for _ in range(n_layers)])
        self.model = inner
        self.lm_head = torch.nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids):
        h = self.model.embed_tokens(input_ids)
        for blk in self.model.layers:
            h = blk(h)
        return SimpleNamespace(logits=self.lm_head(h))

    def get_output_embeddings(self):
        return self.lm_head


def _meta_harness():
    torch.manual_seed(0)
    h = ModelHarness(
        model=_MiniLM(), tokenizer=CharTokenizer(),
        device="meta", dtype=torch.float32,
    )
    ids = torch.tensor(list(range(20, 60)) + [ord("x"), 0])

    def fake(prompt, max_new_tokens=64, **_kw):
        return ids[: max_new_tokens + 1]

    h.generate = fake
    h.generate_batch = lambda prompts, max_new_tokens=64, **kw: [
        fake(p) for p in prompts
    ]
    return h


def _ctx(h, tmp_path, trials=4):
    ctx = bm.MethodContext(
        harness=h, model_id="mini/meta", benchmark="toy",
        train=[{"prompt": f"p{i}", "answer": "x"} for i in range(8)],
        val=[{"prompt": f"v{i}", "answer": "x"} for i in range(4)],
        seed=0, trials=trials, storage_dir=str(tmp_path),
        max_new_tokens=16, rollout_tokens=8, ngram=8,
        ppl_texts=["some neutral text", "more of it"],
        neutral_texts=["some neutral text", "more of it"],
        synthetic=True, steer_tokens=0,
        directions=None, sequences=[],
    )
    # repair solves run on the accelerator side on Kaggle (solve_device
    # = cuda) — mirror that by placing the shared solve on meta here.
    ctx._fp_state_cache = {
        "precomp": {}, "solve_device": torch.device("meta")}
    return ctx


@pytest.fixture(autouse=True)
def toy_benchmark():
    from autowsp.benchmarks import BENCHMARKS

    BENCHMARKS["toy"] = ToyBench
    yield
    BENCHMARKS.pop("toy")


# --- quantizer units on meta -------------------------------------------------


@pytest.mark.parametrize("scheme", ["affine", "hqq", "turboquant"])
@pytest.mark.parametrize("bits", [2, 4])
def test_quantize_tensor_meta_operands(scheme, bits):
    """Every scheme's packed dict and dequantized weight follow the
    weight's device — the TurboQuant rotation/codebook and the HQQ
    internals that produced 'mat2 is on cpu' on the T4 run."""
    with DeviceContract():
        W = torch.empty(64, 128, device="meta")
        q, dq = quant.quantize_tensor(
            W, bits, scheme=scheme, group_size=64)
        assert dq.is_meta and q["codes"].is_meta
        assert quant.dequantize_packed(q, torch.float32).is_meta


def test_hqq_fallback_meta_operands(monkeypatch):
    """The clean-room HQQ path — the one that silently ran on Kaggle
    because third_party/ never installed — must follow the device too."""
    monkeypatch.setattr(quant, "_hqq_vendor_quantize",
                        lambda *a, **k: None)
    with DeviceContract():
        W = torch.empty(64, 128, device="meta")
        q, dq = quant.quantize_tensor(W, 4, scheme="hqq", group_size=64)
        assert q["scheme"] == "hqq" and dq.is_meta
        assert not q.get("hqq_grid")


def test_rotation_matrix_cache_device():
    """The shared rotation cache keeps the canonical CPU matrix; device
    copies are made per request so a cached R can't leak CPU into an
    accelerator matmul (the turboquant T4 crash)."""
    R = quant.rotation_matrix(16, seed=0)
    assert R.device.type == "cpu"
    with DeviceContract():
        Rm = quant.rotation_matrix(16, seed=0, device="meta")
        assert Rm.is_meta and Rm is not R
        W = torch.empty(8, 16, device="meta")
        assert (W @ Rm).is_meta


def test_pack_unpack_codes_meta():
    with DeviceContract():
        codes = torch.empty(13, 37, dtype=torch.uint8, device="meta")
        packed = quant.pack_codes(codes, 4)
        assert packed.is_meta
        out = quant.unpack_codes(packed, 4, codes.numel())
        assert out.is_meta and out.shape[0] == codes.numel()


def test_pack_unpack_codes_dense_odd_bit_widths():
    torch.manual_seed(0)
    for bits in (1, 2, 3, 4, 5, 8):
        codes = torch.randint(
            0, 1 << bits, (7, 41), dtype=torch.uint8, device="cpu")
        packed = quant.pack_codes(codes, bits)
        assert packed.numel() == (codes.numel() * bits + 7) // 8
        out = quant.unpack_codes(packed, bits, codes.numel())
        assert torch.equal(out.reshape(codes.shape), codes)
        q = {"codes": codes, "bits": bits,
             "scales": torch.ones(7, 6, dtype=torch.float16, device="cpu"),
             "zeros": torch.zeros(7, 6, dtype=torch.float16, device="cpu")}
        assert quant.quantized_dict_bytes(q) == packed.numel() + 7 * 6 * 4


def test_save_qpack_meta(tmp_path):
    """Packed artifacts serialise through the host boundary."""
    with DeviceContract():
        packed = {
            "0.mlp.down_proj": {
                "codes": torch.empty(64, 128, dtype=torch.uint8,
                                     device="meta"),
                "scales": torch.empty(64, 2, device="meta"),
                "zeros": torch.empty(64, 2, device="meta"),
                "bits": 4, "group_size": 64, "d_in": 128,
                "scheme": "affine",
            },
            "_accounting": {},
        }
        path = quant.save_qpack(packed, str(tmp_path / "m.qpack"))
    from safetensors import safe_open

    with safe_open(path, framework="pt") as f:
        assert any(k.endswith(".codes") for k in f.keys())


# --- the full adapter lifecycle on meta --------------------------------------


@pytest.mark.parametrize("name", sorted(COMPRESS_ADAPTERS))
def test_compress_adapter_meta_device(name, tmp_path):
    """prepare -> apply -> revert for every compress method under the
    contract — the exact lifecycle that produced 9 device errors and
    2 device-induced vetoes on the Kaggle T4 run."""
    with DeviceContract():
        h = _meta_harness()
        ctx = _ctx(h, tmp_path)
        handle = COMPRESS_ADAPTERS[name]().prepare(ctx)
        err = (handle.meta or {}).get("error")
        assert handle.kind != "error", f"{name}: {err}"
        if handle.kind == "weights":
            applied = handle.apply()
            assert applied, f"{name} applied nothing"
            handle.revert(applied)
        else:
            # a veto must carry its reason and, for program search, the
            # trial failures that produced it
            assert (handle.meta or {}).get("veto"), (
                f"{name}: non-weights handle without veto: "
                f"{handle.meta}")
            assert isinstance(handle.meta["veto"], str)


# --- static device-contract lint ---------------------------------------------

_COMPRESS_PATH_FILES = (
    "autowsp/core/quant.py",
    "autowsp/core/gptq.py",
    "autowsp/core/bitalloc.py",
    "autowsp/core/scale_tune.py",
    "autowsp/core/quant_repair.py",
    "autowsp/core/wsp_program.py",
    "autowsp/core/dsl.py",
    "autowsp/core/search.py",
    "autowsp/core/surgery.py",
    "autowsp/core/diagnostics.py",
    "autowsp/core/patchfile.py",
    "autowsp/bench/compress.py",
    "autowsp/bench/methods.py",
    "autowsp/third_party/hqq/quantize.py",
    "autowsp/third_party/hqq/optimize.py",
    "autowsp/third_party/hqq/bitpack.py",
    "autowsp/third_party/hqq/utils.py",
)

_LINT_FACTORIES = frozenset({
    "zeros", "ones", "empty", "full", "randn", "rand", "randint",
    "randperm", "tensor", "as_tensor", "arange", "linspace", "logspace",
    "eye", "tril", "triu", "from_numpy", "scalar_tensor",
})

#: Intentional host tensors: vendored safetensors metadata (CPU by
#: format contract) and the host-side scale sweep that is moved to the
#: weight's device in the same expression.
_LINT_ALLOW = {
    "autowsp/third_party/hqq/utils.py": ("torch.tensor(",),
    "autowsp/third_party/hqq/optimize.py": ("torch.linspace(",),
}


def test_no_bare_host_factories_in_compress_path():
    """AST lint: every torch.<factory>(...) in compress-path files must
    name ``device=`` — a bare call defaults to CPU and is exactly the
    bug class that erased the Kaggle rows."""
    bad = []
    for rel in _COMPRESS_PATH_FILES:
        path = REPO / rel
        src = path.read_text()
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            if not (
                isinstance(f, ast.Attribute)
                and isinstance(f.value, ast.Name)
                and f.value.id == "torch"
                and f.attr in _LINT_FACTORIES
            ):
                continue
            if any(k.arg == "device" for k in node.keywords):
                continue
            seg = (ast.get_source_segment(src, node) or "").strip()
            if any(seg.startswith(p) for p in _LINT_ALLOW.get(rel, ())):
                continue
            bad.append(f"{rel}:{node.lineno}: {seg.splitlines()[0]}")
    assert not bad, (
        "bare host-side tensor factory in a compress path "
        "(Kaggle 'same device' class):\n" + "\n".join(bad))
