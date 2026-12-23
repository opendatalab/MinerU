"""校验 CPU 和 GPU 共用的草稿提交和长序列停止条件。"""

import numpy as np
import pytest

from mineru.model.mfr.onnx_draft import commit_block


def _commit(
    ids: np.ndarray,
    cursor: np.ndarray,
    active: np.ndarray,
    inputs: np.ndarray,
    main: np.ndarray,
    proposals: np.ndarray,
    spacing: np.ndarray | None,
    *,
    synchronized: bool = False,
) -> None:
    """按运行时的输入切片写回每一行的已验证前缀和后续猜测。"""
    commit_block(
        ids,
        np.arange(len(ids)),
        cursor,
        active,
        inputs[:, :1],
        inputs[:, 1:],
        main,
        proposals,
        spacing,
        synchronized=synchronized,
    )


@pytest.mark.parametrize("k", [2, 4])
def test_accept_only_matching_prefix(k: int) -> None:
    """分别验证首次拒绝、部分命中、EOS 命中、全部命中，以及下一轮候选的来源。"""
    main = np.tile(np.arange(7, 8 + k, dtype=np.int64), (4, 1))
    main[2, 1] = 2
    draft = main[:, :k].copy()
    draft[0, 0] = 19
    draft[1, 1] = 19
    history = np.array([[0, 9]] * 4, np.int64)
    ids = np.ones((4, k + 3), dtype=np.int64)
    ids[:, :2] = history
    cursor = np.ones(4, np.int32)
    live = np.ones(4, bool)
    inputs = np.column_stack((history[:, 1], draft))
    next_draft = np.arange(4 * (k + 1) * k).reshape(4, k + 1, k)
    _commit(ids, cursor, live, inputs, main, next_draft, None)
    assert cursor.tolist() == [2, 3, 3, k + 2]
    assert live.tolist() == [True, True, False, True]
    assert ids[0, 2:].tolist() == [7] + [1] * k
    assert ids[1, 2:4].tolist() == [7, 8]
    assert ids[2, 2:4].tolist() == [7, 2]
    assert ids[3, 2:].tolist() == main[3].tolist()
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
    ids = np.ones((3, 769), dtype=np.int64)
    ids[:, : cur + 1] = history
    cursor = np.array([cur, cur, cur - 7], np.int32)
    active = np.ones(3, bool)
    inputs = np.column_stack((history[:, -1], main[:, :k]))
    _commit(ids, cursor, active, inputs, main, np.zeros((3, k), np.int64), np.stack([pattern, pattern[::-1]]))
    assert ids[0, 768] == 2 and ids[1, 768] == 8
    assert cursor.tolist() == [768, 768, 761]
    assert active.tolist() == [False, True, True]


def test_first_step_and_limit() -> None:
    """首轮只取一个词，最后一个位置强制 EOS。"""
    main = np.array([[7, 8, 9]] * 3, np.int64)
    ids = np.ones((3, 2561), dtype=np.int64)
    cursor = np.array([0, 2559, 2557], dtype=np.int32)
    active = np.ones(3, bool)
    inputs = np.column_stack((ids[:, 0], main[:, :2]))
    _commit(ids, cursor, active, inputs, main, np.zeros((3, 2), np.int64), None)
    assert cursor.tolist() == [1, 2560, 2560] and active.tolist() == [True, False, False]
    assert ids[:, 2560].tolist() == [1, 2, 2]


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
    _commit(ids, cursor, active, inputs, main, proposed, None, synchronized=True)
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
    _commit(ids, cursor, active, inputs, main, np.zeros((1, 5, 4), np.int32), spacing)
    end = {511: 512, 766: 768, 2559: 2560}[pos]
    assert not active.any() and cursor[0] == end
    assert ids[0, end] == 2 and np.all(ids[0, end + 1 :] == 1)


@pytest.mark.parametrize(("period", "prefix", "end"), [(88, 256, 768), (155, 148, 768), (155, 149, 1024)])
def test_long_cycle_stops_inside_verified_block(period: int, prefix: int, end: int) -> None:
    """复读行在满足条件的检查点停止，块内后续草稿不写入，仍有新内容的另一行正常继续。"""
    ids = np.ones((2, end + 5), np.int64)
    ids[:, 0] = 0
    ids[:, 1 : prefix + 1] = np.arange(prefix) + 300
    cycle = np.arange(end + 3 - prefix) % period + 50
    ids[:, prefix + 1 : end - 1] = cycle[:-5]
    ids[1, end - 28] = 700
    main = np.tile(cycle[-5:], (2, 1))
    inputs = np.column_stack((ids[:, end - 2], main[:, :4]))
    cursor = np.full(2, end - 2, np.int32)
    active = np.ones(2, bool)
    _commit(ids, cursor, active, inputs, main, np.zeros((2, 4), np.int64), None)
    assert cursor.tolist() == [end, end + 3]
    assert active.tolist() == [False, True]
    assert ids[0, end:].tolist() == [2, 1, 1, 1, 1]
    assert ids[1, end - 1 : end + 4].tolist() == main[1].tolist()
