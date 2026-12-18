"""验证矫正基准中断、恢复、重试和仅评测时的计时覆盖。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from mineru import parser
from tools import benchmark_page_rectification as bench


def test_interrupted_timing_resume_and_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """旧计时先失效，中断保留已完成页，只有 Markdown 的页不参与均值推算。"""
    images = [tmp_path / f"{i}.jpg" for i in range(3)]
    args = SimpleNamespace(images={"demo": images}, output_dir=tmp_path, resume=False, allow_llm_aided=False)
    timing = tmp_path / "timing/advanced__on.json"
    timing.parent.mkdir()
    bench._write_json(timing, {"demo": {"seconds_by_image": {p.name: 999 for p in images}}})
    factory = MagicMock()
    infer = factory.return_value.__enter__.return_value.parse
    result = MagicMock()
    result.markdown.return_value = "ok"
    infer.side_effect = [result, KeyboardInterrupt()]
    monkeypatch.setattr(parser, "MinerUParser", factory)
    for key in (
        "MINERU_MODEL_PAGE_RECTIFICATION",
        "MINERU_LLM_AIDED_FEATURES_TITLE_LEVELING",
        "MINERU_LLM_AIDED_FEATURES_CROSS_PAGE_TABLE_CELL_MERGE",
    ):
        monkeypatch.setenv(key, "false")
    with pytest.raises(KeyboardInterrupt):
        bench._infer(args, "advanced", "on")
    record = bench._timing(timing)["demo"]
    assert list(record["seconds_by_image"]) == ["0.jpg"]
    assert record["timed_pages"] == 1 and record["avg_sec_per_page"] is None
    md = tmp_path / "preds/demo__advanced__on/1.md"
    md.write_text("existing")
    args.resume = True
    infer.side_effect = [RuntimeError("failed")]
    bench._infer(args, "advanced", "on")
    record = bench._timing(timing)["demo"]
    assert record["skipped_resume"] == 2 and record["errors"][0]["image"] == "2.jpg"
    assert record["avg_sec_per_page"] is None
    infer.side_effect = [result]
    bench._infer(args, "advanced", "on")
    record = bench._timing(timing)["demo"]
    assert not record["errors"] and record["timed_pages"] == 2 and record["avg_sec_per_page"] is None
    assert md.read_text() == "existing"
    md.unlink()
    infer.side_effect = [result]
    bench._infer(args, "advanced", "on")
    record = bench._timing(timing)["demo"]
    assert record["timed_pages"] == 3 and record["avg_sec_per_page"] is not None


@pytest.mark.parametrize("limit,coverage,average", [(1, 1, 2.0), (2, 1, None), (0, 2, None)])
def test_eval_only_selected_timing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: int, coverage: int, average: float | None
) -> None:
    """通过真实 CLI 选页和汇总，防止仅评测误用旧均值或未选中的计时。"""
    images = tmp_path / "demo"
    pred = tmp_path / "preds/demo__advanced__on"
    timing = tmp_path / "timing/advanced__on.json"
    for folder in (images, pred, timing.parent):
        folder.mkdir(parents=True)
    for i in range(3):
        (images / f"{i}.jpg").touch()
        (pred / f"{i}.md").write_text("ok")
    bench._write_json(timing, {"demo": {"seconds_by_image": {"0.jpg": 2, "2.jpg": 8}, "avg_sec_per_page": 5}})
    (tmp_path / "pdf_validation.py").touch()
    gt = tmp_path / "gt.json"
    gt.touch()
    monkeypatch.setattr(bench, "_subset_gt", lambda *args: gt)
    monkeypatch.setattr(bench, "_evaluate", lambda *args: {})
    monkeypatch.setattr(
        bench.sys,
        "argv",
        [
            "benchmark",
            "--images-dir",
            str(images),
            "--max-pages",
            str(limit),
            "--output-dir",
            str(tmp_path),
            "--omnidocbench-dir",
            str(tmp_path),
            "--gt-json",
            str(gt),
            "--eval-only",
            "--tiers",
            "advanced",
            "--modes",
            "on",
        ],
    )
    bench.main()
    (row,) = json.loads((tmp_path / "summary.json").read_text())
    assert row["pages"] == (limit or 3)
    assert row["timed_pages"] == coverage and row["avg_sec_per_page"] == average
