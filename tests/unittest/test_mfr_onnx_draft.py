"""覆盖 ONNX 草稿图内逐行提交与 GPU 主机提交的边界。"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

from mineru.model.runtime.onnx import create_ort_session
from scripts.export_plus_m_lite import _guard_spacing
from tools.mfr_onnx_draft.build_cpu import commit
from tools.mfr_onnx_draft.gpu_decoder import commit as gpu_commit
from tools.mfr_onnx_draft.graph import Ops


def _run(
    history: np.ndarray, cursors: list[int], main: np.ndarray, proposals: np.ndarray, start: int = 0, iteration: int = 1
) -> list[np.ndarray]:
    """用真实 ORT 运行提交子图，不依赖外部模型或 GPU。"""
    k = proposals.shape[1]
    cursor = np.asarray(cursors, dtype=np.int64)[:, None]
    inputs = {
        "history": history,
        "cursor": cursor,
        "proposals": proposals,
        "lite_argmax": main,
        "iteration": np.array(iteration, np.int64),
        "active": np.ones(len(main), bool),
        "current_token": np.take_along_axis(history, cursor, axis=1),
    }
    graph = h.make_graph(
        [],
        "commit",
        [h.make_tensor_value_info(key, T.BOOL if v.dtype == bool else T.INT64, v.shape) for key, v in inputs.items()],
        [
            h.make_tensor_value_info(name, t, shape)
            for name, t, shape in [
                ("next_history", T.INT64, [None, None]),
                ("next_cursor", T.INT64, [None, 1]),
                ("next_active", T.BOOL, [None]),
                ("continue", T.BOOL, []),
            ]
        ],
        [nh.from_array(np.array(v, np.int64), key) for key, v in [("eos", 2), ("pad", 1), ("axes_one", [1])]],
    )
    guard = None
    if start:
        original = h.make_graph([h.make_node("Where", ["active", "predicted", "pad"], ["next_ids"])], "source", [], [])
        _guard_spacing(original, np.tile(np.array([[7, 8], [8, 7]], np.int64), (1, 128)))
        guard = next(n for n in original.node if n.op_type == "If")
    o = Ops(graph, "unit")
    pos = o("Add", "cursor", o.const(np.arange(k + 1, dtype=np.int64)))
    commit(o, pos, k, start, guard)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    return create_ort_session(model.SerializeToString(), intra_op_num_threads=1).run(None, inputs)


@pytest.mark.parametrize("k", [2, 4])
def test_accept_only_matching_prefix(k: int) -> None:
    """分别验证首次拒绝、部分命中、EOS 命中、全部命中，以及下一轮候选的来源。"""
    main = np.tile(np.arange(7, 8 + k, dtype=np.int64), (4, 1))
    main[2, 1] = 2
    draft = main[:, :k].copy()
    draft[0, 0] = 19
    draft[1, 1] = 19
    history = np.array([[0, 9]] * 4, np.int64)
    out, pos, active, more = _run(history, [1] * 4, main, draft)
    assert pos[:, 0].tolist() == [2, 3, 3, k + 2]
    assert active.tolist() == [True, True, False, True] and more
    assert out[0, 2:].tolist() == [7] + [1] * k
    assert out[1, 2:4].tolist() == [7, 8]
    assert out[2, 2:4].tolist() == [7, 2]
    assert out[3, 2:].tolist() == main[3].tolist()
    ids = np.ones_like(out)
    ids[:, :2] = history
    cursor = np.ones(4, np.int32)
    live = np.ones(4, bool)
    inputs = np.column_stack((history[:, 1], draft))
    next_draft = np.arange(4 * (k + 1) * k).reshape(4, k + 1, k)
    gpu_commit(ids, cursor, live, inputs, main, next_draft, None)
    np.testing.assert_array_equal(ids, out)
    np.testing.assert_array_equal(live, active)
    np.testing.assert_array_equal(cursor, pos[:, 0])
    np.testing.assert_array_equal(inputs[live, 1:], next_draft[[0, 1, 3], [0, 1, k]])


@pytest.mark.parametrize("k", [2, 4])
def test_spacing_midpoint_in_block(k: int) -> None:
    """第 768 步位于块尾。窗口应包含本轮新词，另一行中断重复后可正常继续。"""
    cur = 768 - k - 1
    history = np.zeros((3, cur + 1), np.int64)
    pattern = np.resize([7, 8], 256)
    history[:, 513:] = pattern[: cur - 512]
    history[1, 731] = 39
    main = np.tile(pattern[-k - 1 :], (3, 1)).astype(np.int64)
    out, pos, active, more = _run(history, [cur, cur, cur - 7], main, main[:, :k], 512)
    assert out[0, 768] == 2 and out[1, 768] == 8
    assert pos[:, 0].tolist() == [768, 768, 761]
    assert active.tolist() == [False, True, True] and more


def test_first_step_segment_and_limit() -> None:
    """首轮只取一个词，先到达段末的行等待其他行，最后一段强制 EOS。"""
    main = np.array([[7, 8, 9], [7, 8, 9]], np.int64)
    draft = main[:, :2]
    _, pos, _, _ = _run(np.zeros((2, 1), np.int64), [0, 0], main, draft, iteration=0)
    assert pos[:, 0].tolist() == [1, 1]
    out, pos, active, more = _run(np.zeros((2, 513), np.int64), [512, 509], main, draft)
    assert pos[:, 0].tolist() == [512, 512] and active.all() and not more
    assert out[:, 512].tolist() == [0, 9]
    out, pos, active, more = _run(np.zeros((2, 2560), np.int64), [2559, 2557], main, draft, 2048)
    assert pos[:, 0].tolist() == [2560, 2560] and not active.any() and not more
    assert out[:, 2560].tolist() == [2, 2]


def test_synchronized_gpu_stops_at_first_rejection() -> None:
    """共享位置的两行按最短确认长度推进，不受已完成行的拒绝影响。"""
    ids = np.ones((3, 8), dtype=np.int64)
    ids[:, 0] = 0
    inputs = np.array([[9, 7, 8], [9, 7, 88], [2, 1, 1]], np.int64)
    ids[:, 1] = inputs[:, 0]
    active = np.array([True, True, False])
    cursor = np.ones(3, np.int32)
    main = np.array([[7, 8, 9], [7, 12, 15], [8, 3, 7]], np.int64)
    proposed = np.arange(18).reshape(3, 3, 2)
    gpu_commit(ids, cursor, active, inputs, main, proposed, None, synchronized=True)
    assert cursor.tolist() == [3, 3, 1]
    assert ids[:, 3].tolist() == [8, 12, 1]
    np.testing.assert_array_equal(inputs[:2, 1:], proposed[:2, 1])


@pytest.mark.parametrize("pos", [511, 766, 2559])
def test_gpu_stops_inside_block(pos: int) -> None:
    """块内遇到 512 周期、768 纯间距或 2560 强制结束时，后续草稿均不得写入。"""
    ids = np.ones((1, 2561), dtype=np.int64)
    ids[0, : pos + 1] = np.resize([8, 7], pos + 1)
    ids[0, 0] = 0
    main = np.resize([7, 8] if pos % 2 == 0 else [8, 7], (1, 5)).astype(np.int64)
    inputs = np.column_stack((ids[:, pos], main[:, :4]))
    active = np.ones(1, bool)
    cursor = np.array([pos], np.int32)
    spacing = np.tile([[7, 8], [8, 7]], (1, 128))
    gpu_commit(ids, cursor, active, inputs, main, np.zeros((1, 5, 4), np.int32), spacing)
    end = {511: 512, 766: 768, 2559: 2560}[pos]
    assert not active.any() and cursor[0] == end
    assert ids[0, end] == 2 and np.all(ids[0, end + 1 :] == 1)
