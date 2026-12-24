"""Intel DirectML 首次校准的超时、缓存归属和独占备份。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import psutil
import pytest

from mineru.model.runtime import windows_dml_cache as cache
from mineru.model.runtime import windows_dml_calibration as dml


@pytest.fixture
def candidate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> cache.ShaderCache:
    """只对临时目录内的占位文件进行操作，不触及开发机驱动目录。"""
    monkeypatch.setattr(cache, "_folder", lambda: tmp_path)
    monkeypatch.setattr(cache, "_MIN_BYTES", 8)
    path = tmp_path / ("a" * 64)
    path.write_bytes(b"INSCtest")
    result = cache._identify(path, path.stat())
    assert result is not None
    return result


@pytest.mark.parametrize("case", ["valid", "small", "multiple", "unrelated", "name", "short_read", "backup", "link"])
def test_cache_attribution(candidate: cache.ShaderCache, case: str) -> None:
    """只认进程实际打开的唯一驱动文件，过滤可疑名称、占用证据不足和已备份的缓存。"""
    path = candidate.path
    if case == "backup":
        candidate.backup.write_bytes(b"keep")
    if case == "small":
        path.write_bytes(b"INSC")
    if case == "link":
        path.with_name("link").hardlink_to(path)
    if case == "name":
        path = path.rename(path.with_name("not-a-key"))
    opened = [path] if case != "unrelated" else []
    if case == "multiple":
        opened.append(path.with_name("b" * 64))
    worker = Mock()
    worker.open_files.return_value = [SimpleNamespace(path=str(p)) for p in opened]
    worker.io_counters.return_value = SimpleNamespace(read_bytes=107 if case == "short_read" else 108)
    assert cache.loaded_cache(worker, 100) == (candidate if case == "valid" else None)


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 exclusive handle")
@pytest.mark.parametrize("case", ["valid", "replaced", "changed", "occupied", "existing", "signature"])
def test_exclusive_backup(candidate: cache.ShaderCache, case: str) -> None:
    """验证真实 Win32 改名、冲突和文件身份复核，同路径替换时即使大小和时间一致也不能移动。"""
    path = candidate.path
    if case == "valid":
        cache.backup_cache(candidate)
        assert not path.exists() and candidate.backup.read_bytes() == b"INSCtest"
        return
    if case == "replaced":
        path.rename(path.with_name("original"))
        path.write_bytes(b"INSCnew!")
        os.utime(path, ns=(candidate.modified_ns, candidate.modified_ns))
    if case == "changed":
        path.write_bytes(b"INSCchanged")
    if case == "signature":
        path.write_bytes(b"INVALID!")
        os.utime(path, ns=(candidate.modified_ns, candidate.modified_ns))
    if case == "existing":
        candidate.backup.write_bytes(b"keep")
    before = path.read_bytes()
    if case == "occupied":
        with path.open("rb"), pytest.raises(OSError):
            cache.backup_cache(candidate)
    else:
        with pytest.raises(OSError):
            cache.backup_cache(candidate)
    assert path.read_bytes() == before
    if case == "existing":
        assert candidate.backup.read_bytes() == b"keep"
    else:
        assert not candidate.backup.exists()


@pytest.mark.parametrize("blocked", [False, True])
def test_retry_shares_deadline(monkeypatch: pytest.MonkeyPatch, candidate: cache.ShaderCache, blocked: bool) -> None:
    """停掉慢工作进程后，即使备份遇到占用，也只能在原预算内按常规顺序重试一次。"""
    request = {"gpu_first": False}
    success = subprocess.CompletedProcess([], 0, "{}", "")
    attempt = Mock(side_effect=[(subprocess.CompletedProcess([], 15), candidate), (success, None)])
    move = Mock(side_effect=PermissionError("busy") if blocked else None)
    monkeypatch.setattr(dml, "_attempt", attempt)
    monkeypatch.setattr(dml, "backup_cache", move)
    monkeypatch.setattr(dml, "time", SimpleNamespace(monotonic=Mock(side_effect=[12, 15])))
    assert dml.run_intel_calibration([], request, {}, 15) is success
    move.assert_called_once_with(candidate)
    assert [c.args[1:] for c in attempt.call_args_list] == [
        ({"gpu_first": True, "monitor_dml": True}, {}, 27, True),
        ({"gpu_first": False}, {}, 27, False),
    ]


def test_expired_budget_leaves_cache_alone(monkeypatch: pytest.MonkeyPatch, candidate: cache.ShaderCache) -> None:
    """已进入退出预留期时，既不动缓存也不再拉起进程。"""
    attempt = Mock(return_value=(subprocess.CompletedProcess([], 15), candidate))
    move = Mock()
    monkeypatch.setattr(dml, "time", SimpleNamespace(monotonic=Mock(side_effect=[0, 14.6])))
    monkeypatch.setattr(dml, "_attempt", attempt)
    monkeypatch.setattr(dml, "backup_cache", move)
    with pytest.raises(subprocess.TimeoutExpired):
        dml.run_intel_calibration([], {}, {}, 15)
    attempt.assert_called_once()
    move.assert_not_called()


@pytest.mark.parametrize("mode", ["fast", "slow", "unavailable", "timeout"])
def test_worker_lifecycle(monkeypatch: pytest.MonkeyPatch, candidate: cache.ShaderCache, mode: str) -> None:
    """以真实子进程发起阶段通知。启动与推理延迟不能误触发，真正超时必须收回解释器。"""
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", getattr(subprocess, "CREATE_NO_WINDOW", 0), raising=False)
    monkeypatch.setattr(dml, "_INIT_SECONDS", 0.1)
    inspect = Mock(return_value=candidate if mode == "slow" else None)
    if mode == "unavailable":
        inspect.side_effect = psutil.AccessDenied()
    move = Mock()
    monkeypatch.setattr(dml, "loaded_cache", inspect)
    monkeypatch.setattr(dml, "backup_cache", move)
    code = """
import json, os, sys, time
req = json.load(sys.stdin)
print("worker log", file=sys.stderr)
if req.get("monitor_dml"):
    time.sleep(.2)
    print("MINERU_DML_START", os.getpid(), 1234, file=sys.stderr, flush=True)
    time.sleep({"fast":0, "slow":30, "unavailable":.4, "timeout":30}[sys.argv[1]])
    print("MINERU_DML_END", file=sys.stderr, flush=True)
    time.sleep(.2)
print(json.dumps(req))
"""
    command = [sys.executable, "-B", "-c", code, mode]
    if mode == "timeout":
        with pytest.raises(subprocess.TimeoutExpired):
            dml.run_intel_calibration(command, {}, os.environ.copy(), 3)
    else:
        result = dml.run_intel_calibration(command, {}, os.environ.copy(), 8)
        assert result.returncode == 0 and "worker log" in result.stderr
        assert json.loads(result.stdout).get("monitor_dml") == (None if mode == "slow" else True)
    if mode == "fast":
        inspect.assert_not_called()
    else:
        inspect.assert_called_once()
        worker, baseline = inspect.call_args.args
        assert baseline == 1234 and not worker.is_running()
    assert move.call_count == int(mode == "slow")
