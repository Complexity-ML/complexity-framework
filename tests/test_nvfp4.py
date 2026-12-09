"""CPU contract/gradient tests plus a real CUDA NVFP4 training smoke test."""

import copy
import os
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from complexity.config import ModelConfig
from complexity.models import ComplexityModel
from complexity.training import TrainingConfig, nvfp4


class InstrumentedLinear(torch.nn.Linear):
    """Ordinary float math for testing wiring only, never NVFP4 numerics."""

    calls = []

    def __init__(self, in_features, out_features, *, bias, device, params_dtype, init_method):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=params_dtype)

    def forward(self, inputs, is_first_microbatch=None):
        self.calls.append((inputs.shape, self.weight.shape))
        return F.linear(inputs, self.weight, self.bias)


def native_model():
    return ComplexityModel(
        ModelConfig(
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=1,
            intermediate_size=64,
            vocab_size=128,
            num_experts=4,
            max_position_embeddings=64,
        )
    )


@pytest.fixture
def instrumented_backend(monkeypatch):
    InstrumentedLinear.calls = []
    recipe = object()
    te = SimpleNamespace(Linear=InstrumentedLinear)
    monkeypatch.setattr(nvfp4, "_nvidia_backend", lambda device: (te, recipe, (12, 0), True))
    monkeypatch.setattr(nvfp4.NVFP4Runtime, "autocast", lambda runtime: nullcontext())
    monkeypatch.setattr(nvfp4, "_probe_backend", lambda *args: None)
    return te


def test_nvfp4_is_new_training_default():
    from complexity.api.trainer import TrainerConfig

    assert TrainingConfig().precision == "nvfp4"
    assert TrainerConfig().to_training_config().precision == "nvfp4"
    assert not TrainingConfig().use_fsdp
    with pytest.raises(ValueError):
        TrainingConfig(precision="int4")
    assert TrainingConfig.from_dict(TrainingConfig().to_dict()).precision == "nvfp4"


def test_cpu_never_silently_emulates_nvfp4():
    model = torch.nn.Sequential(torch.nn.Linear(3, 5))
    before = model[0]
    with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
        nvfp4.prepare_nvfp4(model, "cpu")
    assert model[0] is before


def test_unsupported_cuda_fails_clearly(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
        nvfp4.prepare_nvfp4(torch.nn.Sequential(torch.nn.Linear(3, 5)), "cuda:0")


@pytest.mark.parametrize(
    ("rht_env", "sr_env", "expected"),
    [
        (None, None, {"disable_rht": False, "disable_stochastic_rounding": False}),
        ("0", None, {"disable_rht": True, "disable_stochastic_rounding": False}),
        (None, "0", {"disable_rht": False, "disable_stochastic_rounding": True}),
    ],
)
def test_rtx_recipe_uses_full_nvfp4_recipe_with_unfused_rht(
    monkeypatch, rht_env, sr_env, expected
):
    import sys

    monkeypatch.delenv("NVTE_NVFP4_DISABLE_RHT_CAST_FUSION", raising=False)
    for name, value in (("COMPLEXITY_NVFP4_RHT", rht_env), ("COMPLEXITY_NVFP4_SR", sr_env)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    monkeypatch.setattr(torch.version, "hip", None)
    captured = {}

    def recipe(**kwargs):
        captured.update(kwargs)
        return kwargs

    parent = ModuleType("transformer_engine")
    parent.pytorch = ModuleType("transformer_engine.pytorch")
    parent.common = ModuleType("transformer_engine.common")
    monkeypatch.setitem(sys.modules, "transformer_engine", parent)
    monkeypatch.setitem(sys.modules, "transformer_engine.common", parent.common)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch", parent.pytorch)
    monkeypatch.setitem(
        sys.modules, "transformer_engine.common.recipe", SimpleNamespace(NVFP4BlockScaling=recipe)
    )
    monkeypatch.setitem(
        sys.modules,
        "transformer_engine.pytorch.quantization",
        SimpleNamespace(is_nvfp4_available=lambda **kwargs: (True, "")),
    )
    nvfp4._nvidia_backend(torch.device("cuda:0"))
    assert captured == expected
    # SM12.x has no fused RHT+cast kernel: RHT must take TE's unfused path.
    fused_off = os.environ.get("NVTE_NVFP4_DISABLE_RHT_CAST_FUSION")
    assert fused_off == (None if expected["disable_rht"] else "1")


def test_padding_preserves_dense_values_gradients_and_master_parameters(instrumented_backend):
    original = torch.nn.Sequential(torch.nn.Linear(7, 11))
    reference = copy.deepcopy(original)
    parameter_ids = [id(p) for p in original.parameters()]
    coverage = nvfp4.prepare_nvfp4(original, "cpu")
    assert coverage.linear_modules == 1
    assert parameter_ids == [id(p) for p in original.parameters()]
    x = torch.randn(2, 5, 7, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    actual = original(x)
    expected = reference(y)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, y.grad)
    for p, q in zip(original.parameters(), reference.parameters()):
        torch.testing.assert_close(p.grad, q.grad)
    assert InstrumentedLinear.calls[-1] == (torch.Size([128, 128]), torch.Size([128, 128]))
    runtime = original._nvfp4_runtime
    assert all(kernel.weight is None for kernel in runtime._kernels.values())


@pytest.mark.parametrize("checkpointing", [False, True])
def test_native_attention_and_all_expert_banks_receive_gradients(instrumented_backend, checkpointing):
    torch.manual_seed(12)
    model = native_model().eval()
    reference = copy.deepcopy(model)
    if checkpointing:
        model.train()
        reference.train()
        model.gradient_checkpointing_enable()
        reference.gradient_checkpointing_enable()
    original_ids = [id(p) for p in model.parameters()]
    state_keys = set(model.state_dict())
    coverage = nvfp4.prepare_nvfp4(model, "cpu")
    assert coverage.routed_expert_projections == 12
    assert original_ids == [id(p) for p in model.parameters()]
    tokens = torch.arange(16).reshape(2, 8)
    expected = F.cross_entropy(reference(tokens)["logits"].reshape(-1, 128), tokens.reshape(-1))
    actual = F.cross_entropy(model(tokens)["logits"].reshape(-1, 128), tokens.reshape(-1))
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    expected.backward()
    actual.backward()
    ref_params = dict(reference.named_parameters())
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, ref_params[name].grad, rtol=1e-3, atol=1e-5)
    assert set(model.state_dict()) == state_keys
    reference.load_state_dict(model.state_dict(), strict=True)
    assert all(isinstance(value, torch.Tensor) for value in model.state_dict().values())
    assert InstrumentedLinear.calls
    engine = next(m for m in model.modules() if type(m).__name__ == "TRHashEngine")
    assert engine.last_backend.quantized
    assert "NVFP4" in engine.last_backend.reasons[0]


def test_prepare_is_idempotent_and_empty_model_is_rejected(instrumented_backend):
    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    coverage = nvfp4.prepare_nvfp4(model, "cpu")
    assert nvfp4.prepare_nvfp4(model, "cpu") is coverage
    with pytest.raises(ValueError, match="no supported"):
        nvfp4.prepare_nvfp4(torch.nn.Sequential(torch.nn.ReLU()), "cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a real NVIDIA Blackwell GPU")
def test_real_nvfp4_native_model_updates_all_weights_and_exports(tmp_path):
    if torch.version.hip or torch.cuda.get_device_capability() < (10, 0):
        pytest.skip("NVFP4 requires NVIDIA Blackwell")
    pytest.importorskip("transformer_engine.pytorch")
    from complexity.training import Trainer

    model = native_model().cuda()
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    ids = torch.arange(32, device="cuda").reshape(2, 16)
    config = TrainingConfig(
        max_steps=2,
        warmup_steps=0,
        batch_size=2,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        log_dir=str(tmp_path / "logs"),
        save_steps=100,
        skip_param_update_check=True,
    )
    trainer = Trainer(model, config, [{"input_ids": ids, "labels": ids}], device="cuda")
    trainer.train()
    for name, p in trainer.model.named_parameters():
        assert torch.isfinite(p).all(), name
        assert not torch.equal(before[name], p), name
    trainer.model.save_pretrained(tmp_path / "export")
    restored = ComplexityModel.from_pretrained(tmp_path / "export", device="cpu")
    assert torch.isfinite(restored(ids.cpu())["logits"]).all()


def test_failed_gpu_probe_does_not_replace_model_modules(instrumented_backend, monkeypatch):
    model = torch.nn.Sequential(torch.nn.Linear(3, 5))
    original = model[0]

    def fail(*args):
        raise RuntimeError("NVFP4 probe failed")

    monkeypatch.setattr(nvfp4, "_probe_backend", fail)
    with pytest.raises(RuntimeError, match="probe failed"):
        nvfp4.prepare_nvfp4(model, "cpu")
    assert model[0] is original


def test_detector_tower_routes_attention_and_mlp_through_nvfp4(instrumented_backend):
    from complexity.vision.detection.model import TRHashObjectDetector
    from complexity.vision.detection.presets import coco_v8_nano_config

    torch.manual_seed(0)
    model = TRHashObjectDetector(
        coco_v8_nano_config(image_size=64, num_classes=3, vision_precision="fp32")
    )
    reference = copy.deepcopy(model)
    pixels = torch.randn(2, 3, 64, 64)

    coverage = nvfp4.prepare_nvfp4(model.tower, "cpu")

    assert coverage.linear_modules > 0
    assert all(
        type(module) is not torch.nn.Linear for module in model.tower.modules()
    ), "every tower projection must be prepared"
    assert type(model.head) is type(reference.head)  # neck and heads stay floating
    assert model.state_dict().keys() == reference.state_dict().keys()

    expected = reference.tower(pixels)
    InstrumentedLinear.calls = []
    actual = model.tower(pixels)
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    # Q/K and V of every spatial attention block go through the NVFP4 runtime.
    kernel_names = {key[0] for key in model.tower._nvfp4_runtime._kernels}
    blocks = len(model.tower.blocks)
    assert sum(name.endswith("attention.qkv.qk") for name in kernel_names) == blocks
    assert sum(name.endswith("attention.qkv.v") for name in kernel_names) == blocks
    hidden = model.config.vision_hidden_size
    head_dim = hidden // 4

    sum(level.float().square().mean() for level in actual).backward()
    block = model.tower.blocks[0]
    assert block.attention.qkv.weight.grad is not None
    assert block.attention.qkv.weight.grad[hidden + head_dim :].abs().sum() > 0
    assert block.attention.out.weight.grad is not None


def test_detector_training_cli_exposes_nvfp4(monkeypatch):
    from complexity.vision.detection import training

    base = ["train", "--output", "out", "--optimizer", "musgd"]
    monkeypatch.setattr("sys.argv", [*base, "--nvfp4"])
    assert training.parse_args().nvfp4
    monkeypatch.setattr("sys.argv", base)
    assert not training.parse_args().nvfp4
