"""验证表内图片与公式在跨格、旋转和导出过程中完整且唯一归属。"""

from __future__ import annotations

import base64
import html
import io
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from bs4 import BeautifulSoup
from docvortex.assets import parse_image_data_uri_strict
from PIL import Image

from mineru.backend.analysis.pdf import tables
from mineru.model.table import selection
from mineru.model.table.rec.cell_ocr import side_image
from mineru.model.table.rec.lynxtsr.main import LynxTSR
from mineru.model.table.rec.unet_table import main as unet
from mineru.model.table.rec.unet_table.utils_table_recover import match_ocr_cell
from mineru.parser.base import ParseResult
from mineru.parser.task_outputs import build_task_output
from mineru.parser.writer import FileBasedDataWriter
from mineru.types import BlockType, MiddleJson

Rect = tuple[float, float, float, float]
TWO_CELLS = [(0, 0, 100, 50), (100, 0, 200, 50)]
FOUR_CELLS = [*TWO_CELLS, (0, 50, 100, 100), (100, 50, 200, 100)]
LATEX = r"\frac{1}{2} \times 36 = 18"


def _quad(rect: Rect) -> list[list[float]]:
    """把测试矩形转换为现有匹配器使用的顺时针四点框。"""
    x0, y0, x1, y1 = rect
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


@pytest.fixture(params=["image", "formula"])
def atomic_content(request: pytest.FixtureRequest) -> str:
    """提供真实 JPEG token 与包含反斜杠命令的公式 token。"""
    if request.param == "formula":
        return f"<eq>{LATEX}</eq>"
    buffer = io.BytesIO()
    with Image.new("RGB", (64, 64), (200, 30, 30)) as image:
        image.save(buffer, "JPEG")
    return '<img src="data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode() + '"/>'


@pytest.mark.parametrize(
    ("bbox", "cells", "expected"),
    [
        pytest.param((20, 10, 40, 30), TWO_CELLS, 0, id="inside"),
        pytest.param((95, 20, 105, 30), TWO_CELLS, 1, id="shared-column-edge"),
        pytest.param((95, 45, 105, 55), FOUR_CELLS, 3, id="four-cell-corner"),
        pytest.param((10, 10, 290, 30), [*TWO_CELLS, (200, 0, 300, 50)], 1, id="three-columns"),
        pytest.param((95, 20, 105, 30), [(0, 0, 100, 50), (100, 0, 300, 50)], 1, id="unequal-cells"),
        pytest.param((0, 0, 100, 20), [(0, 0, 45, 20), (48, 0, 52, 20)], 1, id="center-before-coverage"),
        pytest.param((0, 0, 100, 10), [(0, 0, 100, 1000), (40, 0, 60, 10)], 0, id="coverage-before-distance"),
        pytest.param((60, 10, 120, 30), [(0, 0, 100, 50), (80, 0, 200, 50)], 0, id="overlap-center-tie"),
        pytest.param((95, 20, 105, 30), [(0, 0, 200, 50), (50, 0, 150, 50)], 0, id="geometry-tie"),
        pytest.param((95, 20, 105, 30), [(0, 0, 200, 50)] * 2, 0, id="identical-cells"),
        pytest.param((60, 10, 150, 30), [(0, 0, 80, 50), (120, 0, 200, 50)], 1, id="gap-most-overlap"),
        pytest.param((95, 20, 105, 30), [(0, 0, 90, 50), (110, 0, 200, 50)], 0, id="gap-no-overlap-tie"),
        pytest.param((-30, 90, -10, 110), [(0, 0, 200, 200), (5, 90, 15, 110)], 0, id="nearest-rectangle"),
        pytest.param((-30, 90, -10, 110), [(0, 0, 200, 200), (0, 90, 10, 110)], 1, id="nearest-center-tie"),
        pytest.param(
            (95, 20, 105, 30),
            [(100, 0, 100, 50), (0, 0, float("inf"), 50), (float("nan"), 0, 200, 50), (0, 0, 200, 50)],
            3,
            id="ignore-invalid-cells",
        ),
    ],
)
def test_atomic_token_has_one_complete_owner(atomic_content: str, bbox: Rect, cells: list[Rect], expected: int) -> None:
    """所有几何分支只接收原始 token 一次，且预测框排列不影响非重复格的归属。"""
    token = [_quad(bbox), atomic_content, 0.83]
    for order in [list(range(len(cells))), list(reversed(range(len(cells))))]:
        polygons = np.asarray([_quad(cells[index]) for index in order], dtype=float)
        matched, unmatched = match_ocr_cell([token], polygons, atomic_token_indices=frozenset({0}))
        assert unmatched == []
        assert len(matched) == 1
        cell_idx, values = next(iter(matched.items()))
        assert cells[order[cell_idx]] == cells[expected]
        if len(set(cells)) == 1:
            assert cell_idx == 0
        assert len(values) == 1 and values[0] is token
        assert token[0] == _quad(bbox) and token[1:] == [atomic_content, 0.83]


def test_atomic_token_without_valid_cells_stays_unmatched(atomic_content: str) -> None:
    """无有效结构时不向退化格分配对象，并保留空结构的原有返回语义。"""
    token = [_quad((95, 20, 105, 30)), atomic_content, 1.0]
    invalid = np.asarray([_quad((100, 0, 100, 50)), _quad((200, 0, 100, 50))], dtype=float)
    matched, unmatched = match_ocr_cell([token], invalid, atomic_token_indices=frozenset({0}))
    assert matched == {} and len(unmatched) == 1 and unmatched[0] is token
    assert match_ocr_cell([token], np.empty((0, 4, 2)), atomic_token_indices=frozenset({0})) == ({}, [])


def test_identical_object_payloads_are_not_deduplicated(atomic_content: str) -> None:
    """内容相同的两个对象仍分别保留，不能用文本或对象集合去重。"""
    tokens = [[_quad((95, y, 105, y + 10)), atomic_content, 1.0] for y in (10, 30)]
    matched, unmatched = match_ocr_cell(
        tokens, np.asarray([_quad(cell) for cell in TWO_CELLS]), atomic_token_indices=frozenset({0, 1})
    )
    assert unmatched == [] and len(matched[1]) == 2
    assert all(actual is expected for actual, expected in zip(matched[1], tokens, strict=True))


@pytest.mark.parametrize(
    ("case", "attempts", "recovered"),
    [
        ("separate", 2, True),
        ("edge-overlap", 2, True),
        ("actual-colspan", 1, False),
        ("image-covers-line", 1, False),
        ("empty-retry", 2, False),
        ("wrong-split", 2, False),
        ("extra-blank", 2, False),
    ],
)
def test_image_cell_recovery(case: str, attempts: int, recovered: bool) -> None:
    """用真实表线和图片、公式归属验证遮图重试，保留合法合并和未改善的原结构。"""
    page = np.full((100, 200, 3), 255, np.uint8)
    page[[0, 50, 99]] = 0
    page[:, [0, 199]] = 0
    page[: 50 if case == "actual-colspan" else 100, 100] = 0
    page[15:30, 20:40] = [150, 30, 60]
    page[60:90, 10:90] = 40
    page[60:90, 110:190] = 70
    table = {"type": BlockType.TABLE, "bbox": [0, 0, 200, 100]}
    images = [(10, 60, 90, 90), (110, 60, 190, 90)]
    if case == "edge-overlap":
        images = [(10, 55, 101, 95), (99, 55, 190, 95)]
    if case in {"actual-colspan", "image-covers-line"}:
        images = [(10, 55, 190, 95)]
    blocks = [[table, *({"type": BlockType.IMAGE, "bbox": box} for box in images)]]
    formulas = [[{"bbox": (20, 15, 40, 30), "latex": LATEX}]]
    original = np.asarray([_quad(r) for r in [*TWO_CELLS, (0, 50, 200, 100)]])
    split = 140 if case == "wrong-split" else 100
    candidate = np.asarray([_quad(r) for r in [*TWO_CELLS, (0, 50, split, 100), (split, 50, 200, 100)]])
    if case == "extra-blank":
        blocks[0].pop()
    wired = Mock()
    wired.detect.side_effect = [(original, original), None if case == "empty-retry" else (candidate, candidate)]
    wired.render.return_value = "<table></table>"
    ocr = Mock()
    ocr.ocr.return_value = [[[_quad((130, 15, 160, 30)), ("header", 0.99)]]]
    ctx = SimpleNamespace(table_ocr_model=ocr, wired_table_model=wired, lynx_table_model=Mock())
    tables._apply_medium_table_recognition(ctx, blocks, formulas, [page])

    ocr.ocr.assert_called_once()
    assert wired.detect.call_count == attempts
    ctx.lynx_table_model.detect.assert_not_called()
    wired.render.assert_called_once()
    rgb, geometry, tokens, atomic = wired.render.call_args.args
    assert rgb is wired.detect.call_args_list[0].args[0]
    assert np.array_equal(rgb, page)
    assert geometry[0] is (candidate if recovered else original)
    assert any(tokens[i][1].startswith("<eq>") for i in atomic)
    if attempts == 2:
        masked = wired.detect.call_args_list[1].args[0]
        assert np.all(masked[60:90, 10:90] == 255)
        assert np.array_equal(masked[:50], page[:50])
        assert np.all(masked[:, 100] == 0)


def test_image_mask_preserves_grid_without_extending_lines() -> None:
    """图框压住表头横线和相邻竖线时保留原像素，真实跨列处的断线不能被接上。"""
    rgb = np.full((1200, 700, 3), 255, np.uint8)
    rgb[80:82] = 0
    rgb[:900, 100:102] = 0
    rgb[120:160, 140:180] = 30
    original = rgb.copy()
    lines = selection.LineMap.prepare(rgb, np.empty((0, 4, 2)))
    masked = rgb.copy()
    masked[75:1100, 96:450] = 255
    lines.restore_lines(rgb, masked)
    assert np.array_equal(rgb, original)
    assert np.array_equal(masked[:, 100:102], original[:, 100:102])
    assert np.array_equal(masked[80:82], original[80:82])
    assert np.all(masked[120:160, 140:180] == 255)


@pytest.mark.parametrize("case", ["split", "touch", "unrelated-empty", "lost-content", "true-border"])
def test_image_split_review(case: str) -> None:
    """185 行图纸内多切空列才复核，压线、无关空格和丢失文字归属均不能触发改选。"""
    rgb = np.full((160, 300, 3), 255, np.uint8)
    rgb[[0, 80, 159]] = 0
    rgb[:, [0, 80, 220, 299]] = 0
    rgb[90:150, 95:210] = 80
    if case == "true-border":
        rgb[80:, 170] = 0
    image = (95, 90, 210, 150) if case != "touch" else (95, 90, 172, 150)
    centers = [(40, 40), (150, 40), (260, 40), (40, 120), (150, 120), (260, 120)]
    # 编号和说明包含多行，避免触发面向单行空格的双模型复核。
    centers.extend([(40, 140), (260, 100), (260, 140)])
    if case == "unrelated-empty":
        centers[0] = (190, 120)
    tokens = [[_quad((x - 5, y - 5, x + 5, y + 5)), str(i), 1.0] for i, (x, y) in enumerate(centers)]
    header = [(0, 0, 80, 80), (80, 0, 220, 80), (220, 0, 300, 80)]
    before = [*header, (0, 80, 80, 160), (80, 80, 170, 160), (170, 80, 220, 160), (220, 80, 300, 160)]
    after = [*header, (0, 80, 80, 160), (80, 80, 220, 160), (220, 80, 300, 160)]
    if case == "lost-content":
        after[-2:] = [(80, 80, 300, 160)]
    old, new = (np.asarray([_quad(r) for r in cells]) for cells in (before, after))
    model = Mock()
    model.detect.side_effect = [(old, old), (new, new)]
    model.render.return_value = "<table></table>"
    ctx = SimpleNamespace(wired_table_model=model, lynx_table_model=Mock())
    selection.recognize_table(ctx, rgb, tokens, frozenset({4}), image_boxes={4: image})
    assert model.detect.call_count == (1 if case in {"touch", "unrelated-empty"} else 2)
    assert model.render.call_args.args[1][0] is (new if case == "split" else old)
    ctx.lynx_table_model.detect.assert_not_called()


@pytest.mark.parametrize("backend", ["UNet", "LynxTSR"])
def test_image_beside_multiline_text(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """左右两格使用相同图片且输入逆序，真实框决定段落前后，不能把图片插在“稳定性”中间。"""
    page = np.full((160, 400, 3), 255, np.uint8)
    page[10:150, 5:55] = page[10:150, 345:395] = 55
    table = {"type": BlockType.TABLE, "bbox": [0, 0, 400, 160]}
    pictures = [{"type": BlockType.IMAGE, "bbox": [x, 10, x + 50, 150]} for x in (345, 5)]
    words = [
        [_quad((x, y, x + 110, y + 20)), (text, 0.95)]
        for x in (220, 70)
        for y, text in [(120, "定性。"), (70, "提高稳"), (20, "说明")]
    ]
    ocr = Mock()
    ocr.ocr.return_value = [words]
    quads = np.asarray([_quad((x, 0, x + 200, 160)) for x in (0, 200)])[:, [0, 3, 2, 1]]
    monkeypatch.setattr(unet, "TSRUnet", Mock(return_value=Mock(return_value=(quads, quads.copy()))))
    monkeypatch.setattr(selection, "first_choice", Mock(return_value=(backend, 0.0)))
    lynx = object.__new__(LynxTSR)
    lynx.ocr_engine = ocr
    monkeypatch.setattr(lynx, "detect_grid", Mock(return_value=(np.zeros((1, 2), np.int64), [0, 160], [0, 200, 400])))
    ctx = SimpleNamespace(
        table_ocr_model=ocr, wired_table_model=unet.UnetTableModel(ocr, model_path="unused"), lynx_table_model=lynx
    )
    tables._apply_medium_table_recognition(ctx, [[table, *pictures]], [[]], [page])
    left, right = BeautifulSoup(table["content"], "html.parser").find_all("td")
    assert left.contents[0] is left.img and right.contents[-1] is right.img
    assert left.img["src"] == right.img["src"]
    assert left.get_text() == right.get_text() == "说明提高稳定性。"
    ocr.ocr.assert_called_once()


def test_ambiguous_inline_objects_keep_reading_order() -> None:
    """行内图、图文交叠、公式和多个原子对象保留普通行排序。"""
    boxes = [(10, 30, 20, 40), (40, 10, 130, 30), (40, 45, 130, 65)]
    assert side_image(boxes, {0: (5, 25, 25, 45)}) is None
    assert side_image(boxes, {0: (5, 0, 75, 70)}) is None
    assert side_image(boxes, {0: None}) is None
    assert side_image(boxes, {0: (5, 0, 25, 70), 1: None}) is None


@pytest.mark.parametrize("text", ["123 456", "1,234.56 7,890.12", "2026-01-01 2026-02-02"])
def test_plain_text_keeps_cross_cell_splitting(text: str) -> None:
    """未标记文字继续按普通规则拆分，标记行为由索引而非 HTML 内容决定。"""
    token = [_quad((60, 15, 140, 35)), text, 1.0]
    polygons = np.asarray([_quad(cell) for cell in TWO_CELLS])
    matched, unmatched = match_ocr_cell([token], polygons)
    assert unmatched == []
    assert [matched[index][0][1] for index in (0, 1)] == text.split()
    atomic_matched, _ = match_ocr_cell([token], polygons, atomic_token_indices=frozenset({0}))
    assert list(atomic_matched) == [1] and atomic_matched[1][0] is token


def test_unet_render_preserves_precomputed_structure(monkeypatch: pytest.MonkeyPatch) -> None:
    """重复渲染同一份预计算结构，原始框与旋转框的顺序都不能变化。"""
    monkeypatch.setattr(unet, "TSRUnet", Mock())
    model = unet.UnetTableModel(None, model_path="unused")
    original = np.asarray([_quad(rect) for rect in FOUR_CELLS], dtype=float)[:, [0, 3, 2, 1]]
    structure = original.copy(), original.copy()
    image = np.full((100, 200, 3), 255, np.uint8)
    tokens = [[_quad(rect), str(i), 1.0] for i, rect in enumerate(FOUR_CELLS)]
    for _ in range(2):
        assert "<td>0</td>" in model.render(image, structure, tokens, frozenset())
        for polygons in structure:
            np.testing.assert_array_equal(polygons, original)


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        ("$x$", "x"),
        ("$ x<y $", "x<y"),
        ("$19.99 and $29.99", "$19.99 and $29.99"),
        ("$$x$$", "$$x$$"),
        ("$x$ and $y$", "$x$ and $y$"),
        (r"$x+\$5$", r"$x+\$5$"),
        ("$x", "$x"),
    ],
)
def test_table_only_unwraps_one_inline_formula(latex: str, expected: str) -> None:
    """表格只剥离纯单个公式的外层美元符，价格、混排和歧义输入保持原样。"""
    blocks = [[{"type": BlockType.TABLE, "bbox": [0, 0, 1, 1]}]]
    formulas = [[{"bbox": [0.2, 0.2, 0.5, 0.5], "latex": latex}]]
    task = tables._collect_medium_table_tasks(blocks, formulas, [np.zeros((100, 200, 3), np.uint8)])[0]
    token = task["inline_objects"][0]["content"]
    assert token == f"<eq>{html.escape(expected)}</eq>"
    if latex == "$x$":
        result = _result_for_table(f"<table><tr><td>{token}</td></tr></table>")
        assert "| $x$ |" in result.markdown()


def _result_for_table(markup: str) -> ParseResult:
    """构造包含正常页和实际表格 HTML 的两页结果，贯通完整文件导出。"""
    pages = []
    for index, content in enumerate(["<table><tr><td>normal page</td></tr></table>", markup]):
        pages.append(
            {
                "page_idx": index,
                "blocks": [
                    {
                        "type": "table",
                        "index": 0,
                        "bbox": [0.0, 0.0, 1.0, 1.0],
                        "content": [{"type": "table_body", "index": 0, "bbox": [0.0, 0.0, 1.0, 1.0], "content": content}],
                    }
                ],
            }
        )
    return ParseResult(
        MiddleJson.from_dict(
            {
                "schema": "docvortex.middle",
                "schema_version": "2.0",
                "is_full_document": True,
                "metadata": {"file_suffix": "pdf", "producer": {"name": "mineru", "version": "test"}},
                "extensions": {"mineru": {"tier": "basic", "parse_mode": "ocr"}},
                "pages": pages,
            }
        )
    )


@pytest.mark.parametrize(("angle", "image_cell", "formula_cell"), [(0, 1, 3), (90, 2, 3), (180, 3, 1), (270, 3, 2)])
@pytest.mark.parametrize("backend", ["UNet", "LynxTSR"])
def test_atomic_objects_survive_table_pipeline_and_exports(
    backend: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, angle: int, image_cell: int, formula_cell: int
) -> None:
    """只替换模型预测，真实执行对象构建、旋转、有线匹配、HTML 拼接及两种导出。"""
    page = np.full((100, 200, 3), 255, dtype=np.uint8)
    page[10:40, 80:120] = [200, 30, 30]
    table = {"type": BlockType.TABLE, "bbox": [0.0, 0.0, 1.0, 1.0], "angle": angle}
    blocks = [[table, {"type": BlockType.IMAGE, "bbox": [0.4, 0.1, 0.6, 0.4]}]]
    formulas = [[{"bbox": [0.3, 0.6, 0.7, 0.8], "latex": f"${LATEX}$" if angle == 0 else LATEX, "score": 0.93}]]
    height, width = (200, 100) if angle in (90, 270) else (100, 200)
    polygons = np.asarray(
        [
            _quad((column * width / 2, row * height / 2, (column + 1) * width / 2, (row + 1) * height / 2))
            for row in range(2)
            for column in range(2)
        ]
    )
    # 有线结构模型返回逆时针框；真实 TableRecover 和后续方向转换继续执行。
    structure = Mock(return_value=(polygons[:, [0, 3, 2, 1]].copy(), polygons[:, [0, 3, 2, 1]].copy()))
    monkeypatch.setattr(unet, "TSRUnet", Mock(return_value=structure))

    def recognize(image: np.ndarray | list[np.ndarray], *, det: bool = True, tqdm_enable: bool = False) -> list[Any]:
        """构造故意乱序的普通 OCR 结果，空格补识别返回空文本。"""
        if not det:
            return [[("", 0.0) for _ in image]]
        return [
            [
                [_quad((5, height - 10, 20, height - 5)), ("tail", 0.9)],
                [_quad((5, 2, 20, 8)), ("<eq>literal</eq>", 0.9)],
            ]
        ]

    ocr = SimpleNamespace(ocr=Mock(side_effect=recognize))
    captured: list[dict[str, Any]] = []

    prepare = tables._prepare_medium_table_ocr_results

    def capture(context: Any, tasks: list[dict[str, Any]]) -> None:
        """记录真实共享输入，确认两路模型只收到一个未遮罩的 RGB 裁图。"""
        prepare(context, tasks)
        for task in tasks:
            assert np.any(task["table_img"] != 255)
            assert len(task["ocr_result"]) == 4
            assert all(len(token) == 3 for token in task["ocr_result"])
        captured.extend(tasks)

    monkeypatch.setattr(tables, "_prepare_medium_table_ocr_results", capture)
    monkeypatch.setattr(selection, "first_choice", Mock(return_value=(backend, 0.0)))
    monkeypatch.setattr(selection, "unet_quality", Mock(return_value=(1.0, 0.0)))
    monkeypatch.setattr(selection, "should_compare", Mock(return_value=False))
    lynx = object.__new__(LynxTSR)
    lynx.ocr_engine = ocr
    monkeypatch.setattr(
        lynx, "detect_grid", Mock(return_value=(np.zeros((2, 2), np.int64), [0, height / 2, height], [0, width / 2, width]))
    )
    context = SimpleNamespace(
        table_ocr_model=ocr,
        lynx_table_model=lynx,
        wired_table_model=unet.UnetTableModel(ocr, model_path="unused"),
    )
    tables._apply_medium_table_recognition(context, blocks, formulas, [page])
    task = captured[0]
    tokens = task["ocr_result"]
    atomic_tokens = [tokens[index] for index in sorted(task["atomic_token_indices"])]
    assert len(atomic_tokens) == 2
    assert {token[1] for token in atomic_tokens} == {item["content"] for item in task["inline_objects"]}
    assert tokens[0][1] == html.escape("<eq>literal</eq>") and 0 not in task["atomic_token_indices"]
    coordinates = [(min(point[1] for point in token[0]), min(point[0] for point in token[0])) for token in tokens]
    assert coordinates == sorted(coordinates)
    for inline_object in task["inline_objects"]:
        x0, y0, x1, y1 = map(int, inline_object["mask_bbox"])
        assert np.all(ocr.ocr.call_args_list[0].args[0][y0:y1, x0:x1] == 255)
    assert structure.call_count == int(backend == "UNet")
    assert lynx.detect_grid.call_count == int(backend == "LynxTSR")

    markup = table["content"]
    soup = BeautifulSoup(markup, "html.parser")
    cells = soup.find_all("td")
    assert len(cells) == 4 and len(soup.find_all("img")) == len(soup.find_all("eq")) == 1
    assert cells[image_cell].find("img") is not None
    assert cells[formula_cell].find("eq").get_text() == LATEX
    original_src = BeautifulSoup(
        next(item["content"] for item in task["inline_objects"] if item["kind"] == "image"), "html.parser"
    ).img["src"]
    expected_bytes, _ = parse_image_data_uri_strict(original_src)
    assert soup.img["src"] == original_src
    assert all(markup.count(token[1]) == 1 for token in atomic_tokens)

    result = _result_for_table(markup)
    before = result.middle_json.to_json()
    directory = tmp_path / "sdk"
    result.save(FileBasedDataWriter(str(directory)))
    archive_path = build_task_output(result, ["default"], tmp_path / "task")
    with zipfile.ZipFile(archive_path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}
    assert entries == {str(path.relative_to(directory)): path.read_bytes() for path in directory.rglob("*") if path.is_file()}
    image_entries = [value for name, value in entries.items() if name.startswith("images/")]
    assert image_entries == [expected_bytes]
    saved = ParseResult.from_json(entries["middle_json.json"].decode())
    saved_soup = BeautifulSoup(saved.pages[1].blocks[0].content[0].content, "html.parser")
    assert len(saved.pages) == 2 and saved_soup.eq.get_text() == LATEX
    assert len(saved_soup.find_all("img")) == 1 and entries[saved_soup.img["src"]] == expected_bytes
    assert result.middle_json.to_json() == before
