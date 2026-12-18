# Copyright (c) Opendatalab. All rights reserved.
"""只为 Intel DirectML 自动校准识别和备份当前解释器实际加载的异常缓存。"""

from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
import os
from pathlib import Path
import stat
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import psutil

_MIN_BYTES = 100 * 1024**2


@dataclass(frozen=True)
class ShaderCache:
    """绑定校准进程实际持有的文件及观察时的身份，防止退出后路径被替换。"""

    path: Path
    volume: int
    inode: int
    size: int
    modified_ns: int

    @property
    def backup(self) -> Path:
        """每个驱动缓存键最多留一份备份，已有备份时跳过。"""
        return self.path.with_suffix(".mineru.bak")


def _folder() -> Path:
    """仅识别当前用户的本地 Intel 缓存目录，不跟随目录联接或符号链接。"""
    folder = Path.home() / "AppData/LocalLow/Intel/ShaderCache"
    if folder.resolve(strict=True) != folder:
        raise OSError("Redirected Intel shader cache")
    return folder


def _identify(path: Path, info: os.stat_result) -> ShaderCache | None:
    """排除小文件、重解析点、多硬链接以及缺少文件 ID 的对象。"""
    if (
        not stat.S_ISREG(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        or info.st_nlink != 1
        or not info.st_ino
        or info.st_size < _MIN_BYTES
    ):
        return None
    return ShaderCache(path, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def loaded_cache(worker: psutil.Process, initial_read: int) -> ShaderCache | None:
    """只接受这个校准进程唯一打开且读取量吻合的驱动文件，不按目录里文件大小猜测归属。"""
    folder = _folder()
    files = [Path(f.path) for f in worker.open_files() if Path(f.path).parent == folder]
    if len(files) != 1:
        return None
    path = files[0]
    if len(path.name) != 64 or any(ch not in "0123456789abcdef" for ch in path.name):
        return None
    cache = _identify(path, path.lstat())
    if cache is None or cache.backup.exists() or worker.io_counters().read_bytes - initial_read < cache.size:
        return None
    return cache


def backup_cache(cache: ShaderCache) -> None:
    """在同一个独占句柄上复核驱动文件并原子改名，不覆盖目标，不删除其他程序的缓存。"""
    import msvcrt
    from ctypes import wintypes as W

    if cache.path.parent != _folder() or _identify(cache.path, cache.path.lstat()) != cache:
        raise OSError("Intel shader cache changed")
    target = str(cache.backup)
    name_bytes = target.encode("utf-16-le")

    class RenameInfo(C.Structure):
        """对应 Windows FILE_RENAME_INFO，默认不允许替换已有备份。"""

        _fields_ = [
            ("replace", W.DWORD),
            ("root", W.HANDLE),
            ("length", W.DWORD),
            ("name", C.c_wchar * (len(name_bytes) // 2 + 1)),
        ]

    kernel = C.WinDLL("kernel32", use_last_error=True)
    open_file = kernel.CreateFileW
    open_file.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD, W.LPVOID, W.DWORD, W.DWORD, W.HANDLE]
    open_file.restype = W.HANDLE
    rename = kernel.SetFileInformationByHandle
    rename.argtypes = [W.HANDLE, C.c_int, W.LPVOID, W.DWORD]
    rename.restype = W.BOOL
    # GENERIC_READ | DELETE，禁止共享，OPEN_EXISTING，FILE_FLAG_OPEN_REPARSE_POINT。
    handle = open_file(str(cache.path), 0x80010000, 0, None, 3, 0x00200000, None)
    if handle == W.HANDLE(-1).value:
        raise C.WinError(C.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        kernel.CloseHandle(W.HANDLE(handle))
        raise
    with os.fdopen(fd, "rb") as stream:
        if _identify(cache.path, os.fstat(fd)) != cache or stream.read(4) != b"INSC":
            raise OSError("Intel shader cache identity or signature changed")
        info = RenameInfo(length=len(name_bytes), name=target)
        if not rename(handle, 3, C.byref(info), C.sizeof(info)):  # FileRenameInfo
            raise C.WinError(C.get_last_error())
