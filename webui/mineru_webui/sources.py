"""上传级输入准备及文件租期，供同一上传的多次解析复用。"""

from __future__ import annotations

import asyncio
import shutil
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from docvortex.schema import DocumentProperties

from mineru.filetypes import IMAGE_EXTENSIONS, PDF_EXTENSIONS
from mineru.integrations.docvortex import read_source_properties
from mineru.parser.pagination import prepare_image_for_mineru, prepare_pdf_for_mineru
from mineru.utils.atomic_file import atomic_output_path

from .conversion import await_task_completion, run_sync_output
from .quicklook_preview import build_quicklook_preview, use_quicklook_preview

if TYPE_CHECKING:
    from .document_io import GradioDocumentIO


@dataclass(frozen=True)
class PreparedSource:
    """只保存不可变路径和原始身份，允许宿主通过 CPU sidecar 序列化传递。"""

    source_id: str
    root: Path
    original_path: Path
    source_path: Path
    parse_path: Path
    preview_pdf_path: Path | None
    file_suffix: str
    output_page_count: int | None = None

    def read_pdf_properties(self) -> DocumentProperties:
        """从租期内的上传原件读取属性，保留派生 PDF 重写前的标题、作者和页数。"""
        return read_source_properties(self.source_path.read_bytes(), "pdf")

    def as_state(self) -> dict[str, str]:
        """转成纯字符串记录，不传递 PDFium 句柄或文件内容。"""
        return {key: str(value) if value is not None else "" for key, value in asdict(self).items()}

    @classmethod
    def from_state(cls, value: dict[str, Any], *, source_root: Path) -> PreparedSource:
        """限定准备目录身份及其所有派生文件，原始上传路径只作为身份使用。"""
        source_id = value["source_id"]
        if not isinstance(source_id, str) or uuid.UUID(source_id).hex != source_id:
            raise ValueError("Invalid prepared source identity")
        root = Path(value["root"]).resolve()
        if root != source_root.resolve() / source_id:
            raise ValueError("Prepared source escapes source root")
        paths = {key: Path(value[key]).resolve() for key in ("source_path", "parse_path")}
        preview = Path(value["preview_pdf_path"]).resolve() if value["preview_pdf_path"] else None
        for path in (*paths.values(), *([preview] if preview else [])):
            if not path.is_relative_to(root):
                raise ValueError("Prepared file escapes source directory")
        count = value.get("output_page_count")
        if count is None or count == "":
            count = None
        else:
            if isinstance(count, str) and count.isascii() and count.isdecimal():
                count = int(count)
            if type(count) is not int or count < 1:
                raise ValueError("Invalid prepared source page count")
        return cls(
            source_id,
            root,
            Path(value["original_path"]),
            **paths,
            preview_pdf_path=preview,
            file_suffix=value["file_suffix"],
            output_page_count=count,
        )


def prepare_source(path: Path, *, source_id: str, output_root: Path) -> PreparedSource:
    """保存稳定输入；图片仅在此转换一次，预览和解析共用同一 PDF 字节。"""
    if uuid.UUID(source_id).hex != source_id:
        raise ValueError("Invalid prepared source identity")
    path = path.resolve()
    root = output_root.resolve() / "gradio" / "sources" / source_id
    root.mkdir(parents=True, exist_ok=False)
    try:
        source = root / path.name
        shutil.copyfile(path, source)
        suffix = path.suffix.lower().lstrip(".")
        preview = None
        output_page_count = None
        parse_path = source
        if use_quicklook_preview(suffix):
            # 快速查看的 PDF 随上传租期回收，转换始终读取原始 iWork 文件。
            preview = build_quicklook_preview(source)
        elif suffix in IMAGE_EXTENSIONS or suffix in PDF_EXTENSIONS:
            if suffix in IMAGE_EXTENSIONS:
                prepared = prepare_image_for_mineru(source.read_bytes())
                preview = root / f"{path.stem}.pdf"
            else:
                prepared = prepare_pdf_for_mineru(source.read_bytes())
                preview = root / f"{path.stem}.paginated.pdf" if prepared.paginated else source
            parse_path = preview
            output_page_count = prepared.output_page_count if prepared.output_page_count > 0 else None
            if preview != source:
                with atomic_output_path(preview) as temporary:
                    temporary.write_bytes(prepared.pdf_bytes)
            if prepared.paginated and prepared.plan_json is not None:
                with atomic_output_path(root / f"{path.stem}.pagination.json") as temporary:
                    temporary.write_text(prepared.plan_json, encoding="utf-8")
        return PreparedSource(source_id, root, path, source, parse_path, preview, suffix, output_page_count)
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise


@dataclass
class _SourceLease:
    """准备任务和解析共享租期，失效后只清理无成功结果引用的文件。"""

    original_path: Path
    task: asyncio.Task[PreparedSource]
    users: int = 0
    retained: bool = False
    retired: bool = False


class SessionSources:
    """按应用、会话和选择身份隔离准备任务，合并同一输入的并发准备。"""

    def __init__(self, document_io: GradioDocumentIO, output_root: Path) -> None:
        """只初始化注册表，实际文件操作均在显式准备和释放时执行。"""
        self.document_io = document_io
        self.output_root = output_root
        self.current: dict[str, tuple[str, _SourceLease]] = {}
        self.revisions: dict[str, int] = {}
        self.cleanups: dict[asyncio.Task[None], str] = {}

    async def prepare(self, session: str, path: Path, source_id: str, revision: int) -> PreparedSource:
        """接收单调选择修订号，拒绝晚到准备请求并复用本轮已创建的任务。"""
        path = path.resolve()
        previous = self.current.get(session)
        if previous and previous[0] == source_id:
            if previous[1].original_path != path:
                raise ValueError("Source identity does not match uploaded file")
            return await asyncio.shield(previous[1].task)
        if revision <= self.revisions.get(session, 0):
            raise ValueError("Source preparation has expired")
        self.revisions[session] = revision
        if previous:
            previous[1].retired = True
        task = asyncio.create_task(
            run_sync_output(self.document_io.prepare_source, path, source_id=source_id, output_root=self.output_root)
        )
        lease = _SourceLease(path, task)
        self.current[session] = (source_id, lease)
        try:
            source = await asyncio.shield(task)
            if lease.retired:
                raise ValueError("Source preparation has expired")
            return source
        finally:
            if previous:
                self._schedule_cleanup(session, previous[1])
            await self._cleanup(lease)

    def _schedule_cleanup(self, session: str, lease: _SourceLease) -> None:
        """按会话登记后台回收，不阻塞新文件就绪，关闭时仍可等待自身任务。"""
        task = asyncio.create_task(self._cleanup(lease))
        self.cleanups[task] = session
        task.add_done_callback(self.cleanups.pop)

    async def acquire(self, session: str, path: Path, *, source_id: str = "") -> tuple[PreparedSource, _SourceLease]:
        """浏览器使用预检记录；公开 API 在转换前走同一准备流程。"""
        current = self.current.get(session)
        if source_id and (not current or current[0] != source_id or current[1].original_path != path.resolve()):
            raise ValueError("Source preparation has expired")
        # API 不携带浏览器选择身份，故障恢复后须重建任务；待完成的任务仍由并发请求共享。
        if not source_id and current:
            task = current[1].task
            if task.done() and (task.cancelled() or task.exception() is not None):
                current = None
        if not current or current[1].original_path != path.resolve():
            await self.prepare(session, path, uuid.uuid4().hex, self.revisions.get(session, 0) + 1)
        lease = self.current[session][1]
        lease.users += 1
        try:
            prepared = await asyncio.shield(lease.task)
            if lease.retired:
                raise ValueError("Source preparation has expired")
            return prepared, lease
        except BaseException:
            await self.release(lease)
            raise

    async def release(self, lease: _SourceLease, *, retain: bool = False) -> None:
        """成功结果保留其文件引用；最后一个使用者退出后才清理过期输入。"""
        lease.retained |= retain
        lease.users -= 1
        await self._cleanup(lease)

    async def retire(self, session: str, *, revision: int | None = None) -> None:
        """选择变更只失效并后台回收，关闭会话时等待自身旧任务安全退出。"""
        if revision is None:
            self.revisions.pop(session, None)
        else:
            if revision <= self.revisions.get(session, 0):
                return
            self.revisions[session] = revision
        previous = self.current.pop(session, None)
        if previous:
            previous[1].retired = True
            self._schedule_cleanup(session, previous[1])
        if revision is None:
            for task, owner in tuple(self.cleanups.items()):
                if owner == session:
                    await await_task_completion(task)

    async def _cleanup(self, lease: _SourceLease) -> None:
        """等待同步准备真正结束后回收未引用目录，失败任务已自行清理。"""
        if not lease.retired or lease.retained or lease.users:
            return
        try:
            source = await await_task_completion(lease.task)
        except (Exception, asyncio.CancelledError):
            return
        if not lease.users and not lease.retained:
            await asyncio.to_thread(shutil.rmtree, source.root, True)


__all__ = ["PreparedSource", "SessionSources", "prepare_source"]
