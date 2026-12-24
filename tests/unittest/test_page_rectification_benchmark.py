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
    args = SimpleNamespace(
        images={"demo": images}, output_dir=tmp_path, resume=False, allow_llm_aided=False, compare_image_analysis=False
    )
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


def test_paired_views_use_one_parse_and_keep_original(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """只移除附加解读，保留图像引用、图题、无图内容、真表和原文内的折叠标记。"""
    from mineru.types import MiddleJson

    blocks = [
        {
            "index": 0,
            "type": "image",
            "content": [
                {"type": "image_body", "index": 0, "content": "附加图解", "image_path": "images/photo.png"},
                {"type": "image_caption", "index": 1, "content": [{"type": "text", "content": "原图题"}]},
            ],
        },
        {
            "index": 2,
            "type": "chart",
            "content": [{"type": "chart_body", "index": 2, "content": "参数表", "image_path": "images/chart.png"}],
        },
        {"index": 3, "type": "chart", "content": [{"type": "chart_body", "index": 3, "content": "无图内容"}]},
        {
            "index": 4,
            "type": "table",
            "content": [{"type": "table_body", "index": 4, "content": "<table><tr><td>真表</td></tr></table>"}],
        },
        {
            "index": 5,
            "type": "code",
            "sub_type": "code",
            "guess_lang": "html",
            "content": [{"type": "code_body", "index": 5, "content": "<details>原文</details>"}],
        },
    ]
    middle = MiddleJson.model_validate_json(
        json.dumps(
            {
                "schema": "docvortex.middle",
                "schema_version": "2.0",
                "metadata": {"file_suffix": "docx", "producer": {"name": "mineru", "version": "4.4.6"}},
                "is_full_document": True,
                "pages": [{"page_idx": 0, "blocks": blocks}],
            }
        )
    )
    result = parser.ParseResult(middle)
    original = result.markdown()
    factory = MagicMock()
    infer = factory.return_value.__enter__.return_value.parse
    infer.return_value = result
    monkeypatch.setattr(parser, "MinerUParser", factory)
    monkeypatch.setenv("MINERU_MODEL_PAGE_RECTIFICATION", "false")
    args = SimpleNamespace(
        images={"demo": [tmp_path / "a.jpg"]},
        output_dir=tmp_path,
        resume=True,
        allow_llm_aided=True,
        compare_image_analysis=True,
    )
    bench._infer(args, "advanced", "on")
    factory.assert_called_once_with(tier="advanced", parse_mode="ocr", image_analysis=True)
    timing, views = bench._run_paths(args, "advanced", "on", "demo")
    assert bench._timing(timing)["demo"]["timed_pages"] == 1
    product = views["product"] / "a.md"
    source = views["source"] / "a.md"
    assert product.read_text() == original == result.markdown()
    assert "附加图解" in original and "参数表" in original
    text = source.read_text()
    assert "附加图解" not in text and "参数表" not in text
    assert all(
        s in text for s in ("images/photo.png", "images/chart.png", "原图题", "无图内容", "真表", "<details>原文</details>")
    )
    bench._infer(args, "advanced", "on")
    assert infer.call_count == 1
    source.unlink()
    bench._infer(args, "advanced", "on")
    assert infer.call_count == 2 and source.read_text() == text

    # 覆盖中断时两份文件都可能非空，但这次推理尚未记为完成。
    bench._write_json(timing, {"demo": {"seconds_by_image": {}}})
    source.write_text("上次推理的原文版")
    args.tiers, args.modes = ["advanced"], ["on"]
    args.worker, args.eval_only, args.infer_only = None, True, False
    args.gt = {"demo": tmp_path / "gt.json"}
    monkeypatch.setattr(bench, "_parse_args", lambda: args)
    monkeypatch.setattr(bench, "_subset_gt", lambda *args: args[0])
    evaluate = MagicMock(return_value={})
    monkeypatch.setattr(bench, "_evaluate", evaluate)
    with pytest.raises(ValueError, match="a.jpg"):
        bench.main()
    evaluate.assert_not_called()
    bench._infer(args, "advanced", "on")
    assert infer.call_count == 3 and source.read_text() == text
    bench.main()
    assert evaluate.call_count == 2
