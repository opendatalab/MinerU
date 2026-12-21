import pickle

from mineru.model._internal.pytorchocr.base_ocr_v20 import BaseOCRV20


def test_load_weight_file_falls_back_for_legacy_pickle_checkpoint(monkeypatch, tmp_path):
    calls = []

    def fake_load(path, **kwargs):
        calls.append(kwargs)
        if kwargs.get("weights_only"):
            raise pickle.UnpicklingError(
                "Cannot use weights_only=True with a checkpoint that is not in the zipfile format"
            )
        return {"weight": 1}

    monkeypatch.setattr("mineru.model._internal.pytorchocr.base_ocr_v20.torch.load", fake_load)

    assert BaseOCRV20._load_weight_file(tmp_path / "legacy.pth") == {"weight": 1}
    assert calls == [
        {"map_location": "cpu", "weights_only": True},
        {"map_location": "cpu", "weights_only": False},
    ]


def test_load_weight_file_keeps_weights_only_when_supported(monkeypatch, tmp_path):
    calls = []

    def fake_load(path, **kwargs):
        calls.append(kwargs)
        return {"weight": 2}

    monkeypatch.setattr("mineru.model._internal.pytorchocr.base_ocr_v20.torch.load", fake_load)

    assert BaseOCRV20._load_weight_file(tmp_path / "modern.pth") == {"weight": 2}
    assert calls == [{"map_location": "cpu", "weights_only": True}]
