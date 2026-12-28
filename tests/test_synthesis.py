import sys
from types import ModuleType, SimpleNamespace

import pytest

from md_to_audiobook.synthesis import MODEL_NAME, Synthesizer, load_xtts


@pytest.fixture
def fake_modules(monkeypatch):
    torch = ModuleType("torch")
    torch.load = object()
    torch.cuda = SimpleNamespace(is_available=lambda: False)
    tts_package = ModuleType("TTS")
    api = ModuleType("TTS.api")
    models = []

    class FakeTTS:
        def __init__(self, model_name):
            self.model_name = model_name
            self.device = None
            models.append(self)

        def to(self, device):
            self.device = device
            return self

    api.TTS = FakeTTS
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "TTS", tts_package)
    monkeypatch.setitem(sys.modules, "TTS.api", api)
    return torch, models


@pytest.mark.parametrize(
    ("device", "cuda_available", "expected"),
    [
        ("auto", False, "cpu"),
        ("auto", True, "cuda"),
        ("cpu", False, "cpu"),
        ("cpu", True, "cpu"),
        ("cuda", True, "cuda"),
    ],
)
def test_xtts_device_selection_does_not_patch_torch_load(
    fake_modules, device, cuda_available, expected
):
    torch, models = fake_modules
    original_load = torch.load
    torch.cuda.is_available = lambda: cuda_available
    model = load_xtts(device)
    assert models == [model]
    assert model.model_name == MODEL_NAME
    assert model.device == expected
    assert torch.load is original_load


def test_requested_cuda_unavailable_does_not_load_model(fake_modules):
    torch, models = fake_modules
    original_load = torch.load
    with pytest.raises(RuntimeError, match="CUDA"):
        load_xtts("cuda")
    assert models == []
    assert torch.load is original_load


def test_empty_text_does_not_load_model(fake_modules):
    _, models = fake_modules
    synthesizer = Synthesizer()
    assert len(synthesizer.synthesize("  \n")) == 0
    assert models == []


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"device": "invalid"}, "Gerät"),
        ({"max_chars": 0}, "max_chars"),
    ],
)
def test_invalid_synthesis_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Synthesizer(**kwargs)


def test_xtts_preflight_checks_cuda_without_loading_model(fake_modules, monkeypatch):
    from md_to_audiobook import synthesis

    _, models = fake_modules
    monkeypatch.setattr(synthesis, "validate_speaker", lambda _: None)
    with pytest.raises(RuntimeError, match="CUDA"):
        Synthesizer(device="cuda").preflight()
    assert not models
    Synthesizer(device="cpu").preflight()
    assert not models
