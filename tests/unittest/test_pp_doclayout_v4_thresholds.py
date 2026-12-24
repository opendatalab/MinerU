"""验证两种推理后端按相同输出门槛独立筛选标签，并保留模型排序。"""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from mineru.model.layout.pp_doclayout_v4_base import DEFAULT_CLASS_THRESHOLDS, PP_DOCLAYOUT_V4_LABELS


def _torch_predictions(
    probabilities: np.ndarray,
    *,
    class_thresholds: Sequence[float] = DEFAULT_CLASS_THRESHOLDS,
) -> list[dict[str, Any]]:
    """以受控检测分数和排序张量调用真实 Torch 后处理，不加载模型权重。"""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers", minversion="5.25.1")
    from mineru.model.layout.pp_doclayout_v4 import PPDocLayoutV4LayoutModel

    model = object.__new__(PPDocLayoutV4LayoutModel)
    model.config = SimpleNamespace(class_thresholds=list(class_thresholds))
    batch_size, query_count, _ = probabilities.shape
    outputs = SimpleNamespace(
        logits=torch.logit(torch.as_tensor(probabilities, dtype=torch.float32)),
        pred_boxes=torch.full((batch_size, query_count, 10), 0.5),
        relative_order_logits=torch.zeros((batch_size, query_count, query_count)),
        successor_order_logits=torch.zeros((batch_size, query_count, query_count)),
    )
    return model._post_process_object_detection(outputs, [(200, 100)] * batch_size)


def _onnx_predictions(rows: np.ndarray, counts: Sequence[int]) -> list[dict[str, np.ndarray]]:
    """通过模拟 ORT 输出验证逐页拆分、分类筛选和阅读顺序的完整路径。"""
    pytest.importorskip("onnxruntime")
    from mineru.model.layout.pp_doclayout_v4_onnx import PPDocLayoutV4LayoutModelONNX

    model = object.__new__(PPDocLayoutV4LayoutModelONNX)
    model.imgsz = (800, 800)
    model._input_names = ["image", "im_shape", "scale_factor"]
    # 紧凑夹具给出矩形及阅读排名。展开成官方 V4 的四角点和逐页查询编号。
    points = rows[:, [0, 1, 2, 3, 4, 3, 4, 5, 2, 5]]
    n = max(counts)
    queries = np.zeros((len(counts), n), np.int64)
    offset = 0
    for i, count in enumerate(counts):
        queries[i, :count] = np.unique(rows[offset : offset + count, 6], return_inverse=True)[1]
        offset += count
    order = np.zeros((len(counts), n, n), np.float32)
    outputs = [points, np.asarray(counts, dtype=np.int32), queries, order, order, np.zeros((len(counts), 5))]
    model.session = SimpleNamespace(run=Mock(return_value=outputs))
    return model._run_session(np.zeros((len(counts), 3, 4, 4), dtype=np.float32), [(200, 100)] * len(counts))


def _predict(backend: str, probabilities: np.ndarray) -> dict[str, Any]:
    """将同一组多标签候选输入两种后端，反转 ONNX 行序以排除顺序依赖。"""
    if backend == "torch":
        return _torch_predictions(probabilities[None])[0]
    rows = np.asarray(
        [
            [cls_id, score, query * 10, 2, query * 10 + 4, 8, query, query]
            for query, scores in enumerate(probabilities)
            for cls_id, score in enumerate(scores)
        ],
        dtype=np.float32,
    ).reshape(-1, 8)
    return _onnx_predictions(rows[::-1], [len(rows)])[0]


@pytest.mark.parametrize("backend", [pytest.param("torch", marks=pytest.mark.torch), "onnx"])
@pytest.mark.parametrize("cls_id", range(len(PP_DOCLAYOUT_V4_LABELS)), ids=PP_DOCLAYOUT_V4_LABELS)
def test_class_threshold_boundaries(backend: str, cls_id: int) -> None:
    """逐类验证输出门槛，摘要和行内公式均使用 0.5。"""
    label = PP_DOCLAYOUT_V4_LABELS[cls_id]
    if label in {"abstract", "inline_formula"}:
        threshold = 0.5
    elif label in {"text", "vertical_text", "doc_title", "paragraph_title", "display_formula"}:
        threshold = 0.4
    else:
        threshold = 0.45
    probabilities = np.full((3, len(PP_DOCLAYOUT_V4_LABELS)), 0.001, dtype=np.float32)
    probabilities[:, cls_id] = [threshold - 0.001, threshold, threshold + 0.001]

    result = _predict(backend, probabilities)

    assert result["labels"].tolist() == [cls_id, cls_id]
    np.testing.assert_allclose(result["scores"], [threshold, threshold + 0.001], rtol=0, atol=1e-7)


@pytest.mark.parametrize("backend", [pytest.param("torch", marks=pytest.mark.torch), "onnx"])
def test_inline_formula_uses_050_without_changing_other_class_thresholds(backend: str) -> None:
    """行内公式从 0.5 开始保留，行间公式和正文仍使用 0.4。"""
    probabilities = np.full((7, len(PP_DOCLAYOUT_V4_LABELS)), 0.001, dtype=np.float32)
    for query, (cls_id, score) in enumerate(
        [(15, 0.45), (15, 0.499), (15, 0.5), (15, 0.501), (5, 0.425), (22, 0.425), (0, 0.475)]
    ):
        probabilities[query, cls_id] = score

    result = _predict(backend, probabilities)

    assert result["labels"].tolist() == [15, 15, 5, 22]
    np.testing.assert_allclose(result["scores"], [0.5, 0.501, 0.425, 0.425], rtol=0, atol=1e-7)


@pytest.mark.parametrize("backend", [pytest.param("torch", marks=pytest.mark.torch), "onnx"])
def test_secondary_label_is_kept_when_primary_class_is_below_its_threshold(backend: str) -> None:
    """摘要主类别未达标不再否决候选，达到正文门槛的次高标签仍可输出。"""
    probabilities = np.full((4, len(PP_DOCLAYOUT_V4_LABELS)), 0.001, dtype=np.float32)
    probabilities[0, 17] = 0.9
    probabilities[1, 0] = 0.49
    probabilities[1, 22] = 0.44

    result = _predict(backend, probabilities)

    assert result["labels"].tolist() == [17, 22]


@pytest.mark.parametrize("backend", [pytest.param("torch", marks=pytest.mark.torch), "onnx"])
def test_summary_page_scores_restore_title_and_four_paragraphs(backend: str) -> None:
    """用第八页实测分数复现大摘要框抢序和低分第二段丢失，验证分类筛选修复。"""
    probabilities = np.full((10, len(PP_DOCLAYOUT_V4_LABELS)), 0.001, dtype=np.float32)
    for query, (cls_id, score) in enumerate(
        [(0, 0.4740), (17, 0.8968), (22, 0.4426), (22, 0.5669), (22, 0.6167), (22, 0.5063), (8, 0.6086), (8, 0.5270)]
    ):
        probabilities[query, cls_id] = score
    probabilities[6, 9] = 0.4692

    result = _predict(backend, probabilities)

    assert result["labels"][:5].tolist() == [17, 22, 22, 22, 22]
    # 页脚图片现在达到 0.45 输出门槛，后续几何去重仍会保留更高分的页脚文本。
    assert sorted(result["labels"][5:].tolist()) == [8, 8, 9]
    np.testing.assert_allclose(result["scores"][1], 0.4426, rtol=0, atol=1e-7)


@pytest.mark.parametrize("backend", [pytest.param("torch", marks=pytest.mark.torch), "onnx"])
def test_secondary_labels_use_their_own_output_thresholds(backend: str) -> None:
    """各标签分别筛选，保留达到 0.4 的正文并拒绝低于 0.45 的页眉。"""
    probabilities = np.full((4, len(PP_DOCLAYOUT_V4_LABELS)), 0.001, dtype=np.float32)
    probabilities[0, 0] = 0.6
    probabilities[0, 22] = 0.44
    probabilities[0, 12] = 0.449

    result = _predict(backend, probabilities)

    assert set(result["labels"].tolist()) == {0, 22}


@pytest.mark.parametrize("backend", [pytest.param("torch", marks=pytest.mark.torch), "onnx"])
@pytest.mark.parametrize(("first_cls", "second_cls", "expected"), [(0, 22, [22]), (6, 8, [6, 8]), (0, 12, [12])])
def test_tied_labels_are_filtered_independently(backend: str, first_cls: int, second_cls: int, expected: list[int]) -> None:
    """同分标签分别按自身门槛准入，不再由较小类别编号决定整个候选的有效性。"""
    probabilities = np.full((4, len(PP_DOCLAYOUT_V4_LABELS)), 0.001, dtype=np.float32)
    probabilities[0, first_cls] = probabilities[0, second_cls] = 0.45

    result = _predict(backend, probabilities)

    assert sorted(result["labels"].tolist()) == expected


@pytest.mark.torch
def test_torch_output_thresholds_are_independent_of_loaded_model_configuration() -> None:
    """模型内部门槛不覆盖输出策略，正文仍按 0.4、图片仍按 0.45 筛选。"""
    probabilities = np.full((1, 2, len(PP_DOCLAYOUT_V4_LABELS)), 0.001, dtype=np.float32)
    probabilities[0, 0, 22] = 0.6
    probabilities[0, 1, 14] = 0.449
    thresholds = list(DEFAULT_CLASS_THRESHOLDS)
    thresholds[22] = 0.7
    thresholds[14] = 0.1

    result = _torch_predictions(probabilities, class_thresholds=thresholds)[0]

    assert result["labels"].tolist() == [22]


@pytest.mark.torch
@pytest.mark.parametrize("query_count", [0, 2])
def test_torch_empty_and_all_rejected_candidates(query_count: int) -> None:
    """无候选和全部未达标的批次均保留逐页空结果与框数组形状。"""
    probabilities = np.full((2, query_count, len(PP_DOCLAYOUT_V4_LABELS)), 0.001, dtype=np.float32)

    results = _torch_predictions(probabilities)

    assert len(results) == 2
    assert all(result["labels"].size == 0 and result["boxes"].shape == (0, 4) for result in results)


def test_onnx_filters_labels_independently_of_shared_coordinates_and_order_keys() -> None:
    """坐标及排序键相同也逐行筛选，不再因同组摘要未达标而删除正文标签。"""
    rows = np.asarray(
        [
            [0, 0.49, 1, 2, 3, 4, 0, 0],
            [22, 0.44, 1, 2, 3, 4, 0, 0],
            [22, 0.44, 1, 2, 3, 4, 0, 1],
            [22, 0.44, 10, 2, 30, 4, 0, 0],
        ],
        dtype=np.float32,
    )

    result = _onnx_predictions(rows, [4])[0]

    assert result["labels"].tolist() == [22, 22, 22]
    np.testing.assert_array_equal(result["boxes"], [[1, 2, 3, 4], [1, 2, 3, 4], [10, 2, 30, 4]])


def test_onnx_threshold_filtering_is_isolated_by_page() -> None:
    """逐页独立筛选标签，同时保留零框页和全部候选未达标的页面。"""
    rows = np.asarray(
        [
            [0, 0.49, 1, 2, 3, 4, 0, 0],
            [22, 0.44, 1, 2, 3, 4, 0, 0],
            [22, 0.44, 1, 2, 3, 4, 0, 0],
            [0, 0.49, 1, 2, 3, 4, 0, 0],
        ],
        dtype=np.float32,
    )

    results = _onnx_predictions(rows, [2, 0, 1, 1])

    assert [result["labels"].tolist() for result in results] == [[22], [], [22], []]
    assert all(results[index]["boxes"].shape == (0, 4) for index in [1, 3])


def test_onnx_retains_model_reading_order_after_threshold_filtering() -> None:
    """筛选后沿用模型的查询顺序，不按置信度或类别重新排列被保留的框。"""
    rows = np.asarray(
        [
            [14, 0.47, 10, 0, 20, 10, 9, 0],
            [22, 0.44, 20, 0, 30, 10, 3, 0],
            [0, 0.49, 30, 0, 40, 10, 2, 0],
            [21, 0.45, 40, 0, 50, 10, 7, 0],
        ],
        dtype=np.float32,
    )

    result = _onnx_predictions(rows, [4])[0]

    assert result["labels"].tolist() == [22, 21, 14]
    np.testing.assert_array_equal(result["boxes"][:, 0], [20, 40, 10])


@pytest.mark.parametrize("backend", [pytest.param("torch", marks=pytest.mark.torch), "onnx"])
def test_layout_constructor_rejects_removed_uniform_conf(backend: str) -> None:
    """包装类明确移除统一 conf 参数，禁止调用方再次覆盖分类阈值。"""
    if backend == "torch":
        pytest.importorskip("torch")
        pytest.importorskip("transformers", minversion="5.25.1")
        from mineru.model.layout.pp_doclayout_v4 import PPDocLayoutV4LayoutModel as model_type
    else:
        pytest.importorskip("onnxruntime")
        from mineru.model.layout.pp_doclayout_v4_onnx import PPDocLayoutV4LayoutModelONNX as model_type

    with pytest.raises(TypeError, match="conf"):
        model_type("unused-checkpoint", conf=0.45)


def test_embedded_diagrams_need_independent_siblings() -> None:
    """0747 第二问已有三幅视图，补回漏掉的第一幅，不能把相邻的圈号②也补成图片。"""
    rows = np.array(
        [
            [22, 0.82, 126, 757, 632, 894, 0],
            [14, 0.40, 436, 744, 469, 802, 1],
            [14, 0.21, 471, 754, 497, 797, 2],
            [14, 0.52, 130, 806, 187, 862, 3],
            [14, 0.59, 340, 806, 399, 862, 4],
            [14, 0.46, 550, 808, 591, 862, 5],
        ],
        dtype=np.float32,
    )
    for source in (rows, rows[::-1]):
        result = _onnx_predictions(source, [len(rows)])[0]
        assert result["labels"].tolist() == [22, 14, 14, 14, 14]
        assert result["boxes"][:, 0].tolist() == [126, 436, 130, 340, 550]
    # 一个可靠小图，或同一个小图的两次检测，都不足以改变普通图片阈值。
    single = rows[:4]
    duplicate = np.vstack([single, [14, 0.51, 132, 807, 186, 863, 4]])
    for source in (single, duplicate):
        assert min(_onnx_predictions(source, [len(source)])[0]["scores"]) >= 0.45


def test_embedded_diagram_does_not_replace_formula_or_cross_text_boundary() -> None:
    """0864 的俯视图分数较低，若同处已有公式，或候选在题干之外，仍不补图。"""
    rows = np.array(
        [
            [22, 0.97, 342, 1298, 1653, 1539, 0],
            [14, 0.22, 729, 1351, 861, 1416, 1],
            [14, 0.81, 1042, 1299, 1152, 1462, 2],
            [14, 0.77, 1345, 1299, 1417, 1459, 3],
            [14, 0.39, 729, 1530, 861, 1595, 4],
        ],
        dtype=np.float32,
    )
    assert _onnx_predictions(rows, [5])[0]["labels"].tolist() == [22, 14, 14, 14]
    with_formula = np.vstack([rows, [15, 0.60, 730, 1355, 855, 1416, 1]])
    assert _onnx_predictions(with_formula, [6])[0]["labels"].tolist() == [22, 15, 14, 14]


def test_wide_formula_recovers_from_image_query_without_changing_order() -> None:
    """复放 0595 的横长公式、图片和正文同查询，保留公式原分数和相邻查询顺序。"""
    rows = np.array(
        [
            [14, 0.5643, 644, 2062, 1161, 2155, 1],
            [22, 0.5185, 644, 2062, 1161, 2155, 1],
            [5, 0.2127, 644, 2062, 1161, 2155, 1],
            [22, 0.85, 100, 2000, 500, 2050, 0],
            [14, 0.75, 100, 2200, 900, 2300, 2],
        ],
        dtype=np.float32,
    )
    for ordered in (rows, rows[::-1]):
        result = _onnx_predictions(ordered, [len(ordered)])[0]
        assert result["labels"].tolist() == [22, 5, 14]
        assert result["order_seq"].tolist() == [0, 1, 2]
        np.testing.assert_allclose(result["scores"], [0.85, 0.2127, 0.75])
        assert result["boxes"][1].tolist() == [644, 2062, 1161, 2155]


@pytest.mark.parametrize(
    "image,formula,width,query,expected",
    [
        (0.60, 0.20, 400, 0, [5]),
        (0.60, 0.199, 400, 0, [14]),
        (0.60, 0.30, 399, 0, [14]),
        (0.70, 0.30, 500, 0, [14]),
        (0.60, 0.30, 500, 1, [14]),
        (0.44, 0.30, 500, 0, []),
        (0.781, 0.589, 525, 0, [14, 5]),
        (0.471, 0.491, 120, 0, [14, 5]),
    ],
)
def test_formula_image_competition_limits(image: float, formula: float, width: int, query: int, expected: list[int]) -> None:
    """保护不同查询、强图片、窄框和普通阈值，覆盖 0073 交换图与 1475 选项框。"""
    rows = np.array([[14, image, 0, 0, width, 100, 0], [5, formula, 0, 0, width, 100, query]], dtype=np.float32)
    assert _onnx_predictions(rows, [2])[0]["labels"].tolist() == expected


@pytest.mark.parametrize("other,score", [(21, 0.55), (15, 0.50), (22, 0.70)])
def test_formula_recovery_preserves_other_confident_labels(other: int, score: float) -> None:
    """表格、行内公式或强正文同样通过筛选时不强制改为行间公式。"""
    rows = np.array(
        [[label, value, 0, 0, 500, 100, 0] for label, value in [(14, 0.55), (5, 0.35), (other, score)]],
        dtype=np.float32,
    )
    assert _onnx_predictions(rows, [3])[0]["labels"].tolist() == [14, other]


@pytest.mark.parametrize("backend", ["torch", "onnx"])
def test_rectification_reselects_same_query_formula(backend: str) -> None:
    """真实解码两种后端的同查询候选，直角投影后才能判定长公式。"""
    from mineru.backend.analysis.pdf.rectify import project_raw_layout_prediction

    if backend == "onnx":
        rows = np.array([[14, 0.6, 0, 0, 100, 500, 0], [5, 0.25, 0, 0, 100, 500, 0]], dtype=np.float32)
        prediction = _onnx_predictions(rows, [2])[0]
    else:
        torch = pytest.importorskip("torch")
        pytest.importorskip("transformers", minversion="5.25.1")
        from mineru.model.layout.pp_doclayout_v4 import PPDocLayoutV4LayoutModel

        probabilities = torch.zeros((1, 2, 25))
        probabilities[0, 0, 14], probabilities[0, 0, 5] = 0.6, 0.25
        outputs = SimpleNamespace(
            logits=torch.logit(probabilities),
            pred_boxes=torch.tensor([0.5, 0.5, 0, 0, 1, 0, 1, 1, 0, 1]).repeat(1, 2, 1),
            relative_order_logits=torch.zeros(1, 2, 2),
            successor_order_logits=torch.zeros(1, 2, 2),
            warp_params=torch.tensor([[90, 1, 0, 0, 0]]),
        )
        prediction = PPDocLayoutV4LayoutModel._post_process_object_detection(outputs, [(500, 100)])[0]
    assert prediction["labels"].tolist() == [14]
    projected = project_raw_layout_prediction(prediction, np.array([[0, -1, 500], [1, 0, 0], [0, 0, 1]]))
    assert projected["labels"].tolist() == [5]
    assert projected["scores"].tolist() == pytest.approx([0.25])
    assert projected["boxes"].tolist() == [[0, 0, 500, 100]]
    assert prediction["quads"].shape == (1, 4, 2)


def test_projected_embedded_diagram_uses_corrected_overlap() -> None:
    """原图相交的倾斜子图在剪切矫正后分开，此时才应恢复第三幅弱图。"""
    from mineru.backend.analysis.pdf.rectify import project_raw_layout_prediction
    from mineru.model.layout.reading_order import decode_layout

    corners = np.array([[[0, 0], [40, 0], [40, 20], [0, 20]]] * 4)
    corners[1:] = np.array([[0, 0], [8, 0], [8, 8], [0, 8]]) + np.array([[[2, 5]], [[13, 5]], [[24, 5]]])
    corners[:, :, 0] += corners[:, :, 1]
    order = np.zeros((4, 4))
    raw = decode_layout(
        np.array([22, 14, 14, 14]),
        np.array([0.9, 0.8, 0.75, 0.22]),
        corners,
        np.arange(4),
        order,
        order,
        DEFAULT_CLASS_THRESHOLDS,
        retain_candidates=True,
    )
    assert raw["labels"].tolist() == [22, 14, 14]
    fixed = project_raw_layout_prediction(raw, np.array([[1, -1, 0], [0, 1, 0], [0, 0, 1]]))
    assert fixed["labels"].tolist() == [22, 14, 14, 14]
    assert fixed["order_seq"].tolist() == [0, 1, 2, 3]
