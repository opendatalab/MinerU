# Python SDK

| 使用场景 | Python 入口 | 所需服务 |
| --- | --- | --- |
| 在本地转换文档 | `parse()` 或 `parse_async()` | 无 |
| 处理多个文件时复用本地解析器 | `MinerUParser` | 无 |
| 连接自部署的 V1 API | `MinerUApiParser` | V1 API 服务 |
| 缓存结果、跨文档搜索和按页阅读 | [`DoclibClient`](#doclib) | 本地文档库 |

## 本地 Python SDK

`mineru.parser` 提供无状态的 `parse`、`parse_async`、`MinerUParser` 和统一的 `ParseResult`，不会建立文档库。PDF 页范围默认全部，`page_range="1-3"` 使用从 1 开始的页码。

```python
from pathlib import Path

from mineru import ParseResult, parse

if __name__ == "__main__":
    result = parse("document.pdf", tier="flash", ocr_mode="txt", page_range="1-3")
    Path("document.md").write_text(result.markdown(), encoding="utf-8")
    Path("document.json").write_text(result.to_json(), encoding="utf-8")
    restored = ParseResult.from_json(result.to_json())
    assert restored.to_dict() == result.to_dict()
```

用 `result.middle_json.extensions.get("source_file_suffix")` 读取原始文件后缀，值为小写且不含点。
例如 `photo.JPEG` 返回 `jpeg`，`metadata.file_suffix` 则是解析时使用的 `pdf`。
无后缀文件和旧结果可能没有这个字段。仅用于展示时，可回退到 `result.middle_json.metadata.file_suffix`。

同一个入口也能直接解析 WPS Office、Apple iWork 和 LaTeX 文件。WPS 文件按内容识别为对应的 Office 格式，两个 LaTeX 后缀都对应 `tex`。Word 批注和 Keynote 演讲者备注使用 `page_footnote`。详见[支持的输入格式](tiers.md#supported-formats)。

```python
from mineru.parser import parse

for path in (
    "report.wps", "budget.et", "slides.dps",
    "report.pages", "budget.numbers", "slides.key", "paper.tex",
):
    result = parse(path, tier="flash")
    print(result.middle_json.metadata.file_suffix, result.markdown())
```

原生文档调用 `parse("report.docx", tier="flash")`；不传 PDF 专用页范围。PDF/图片的高质量解析可使用 `tier="standard"` 或 `tier="advanced"`，需要准备对应运行环境和模型。

异步入口接受同样的解析选项：

```python
import asyncio
from mineru.parser import parse_async

result = asyncio.run(parse_async("report.docx", tier="flash"))
print(result.markdown())
```

在已有事件循环中直接 `await parse_async(...)`。异步接口不保证所有引擎采用相同的执行机制。

完整参数、默认值和 `MinerUParser` 实例用法见[本地 SDK 参数参考](../../next/sdk/parser.md)。

## 连接自部署 V1 API

先在服务环境启动：

```bash
mineru-kit api-server --host 127.0.0.1 --port 8000 --tier standard
```

Python 客户端负责能力发现、文件提交、任务轮询和结果下载：

```python
from mineru.parser import MinerUApiParser

parser = MinerUApiParser(
    api_url="http://127.0.0.1:8000",
    tier="standard",
    include_images=True,
)
result = parser.parse("document.pdf", page_range="1-3")
print(result.markdown())
```

`api_url` 是 `/v1` 之前的服务根地址。API Key 从配置或环境读取时，使用 `MINERU_API_KEY`；不要把密钥写入源码。连接其他机器意味着文件可能上传到该服务。WebUI 可连接同一地址：

```bash
mineru-kit webui --api-url http://127.0.0.1:8000
```

### 批量处理与实例复用

批量处理时复用同一个 `MinerUApiParser` 实例，不要每个文件新建一个；每次调用各自开合 HTTP 会话，无需显式释放资源。HTTP 层以任务状态和逐文件 `error` 表达失败；Python SDK 会将 `failed`/`canceled` 终态（以及网络/HTTP 错误）转换为异常，因此批处理应逐文件捕获、记录汇总，并按明确的策略退出：

```python
import sys
from pathlib import Path
from mineru.parser import MinerUApiParser

pdfs = sorted(Path("./documents").glob("*.pdf"))
if not pdfs:
    sys.exit("./documents 下没有输入文件")

output_dir = Path("out")
output_dir.mkdir(parents=True, exist_ok=True)

parser = MinerUApiParser(api_url="http://127.0.0.1:8000", tier="standard", include_images=True)
failures: list[tuple[str, str]] = []
for pdf in pdfs:
    try:
        result = parser.parse(str(pdf))
        (output_dir / f"{pdf.stem}.md").write_text(result.markdown(), encoding="utf-8")
    except Exception as exc:  # 终态任务失败与传输错误都会抛出异常
        failures.append((pdf.name, str(exc)))
        print(f"failed: {pdf.name}: {exc}")

if failures:
    sys.exit(f"{len(failures)}/{len(pdfs)} 个文件失败")
```

关注吞吐时检查服务日志和 `GET /v1/usage`。档位选择见[档位与运行环境](tiers.md)，底层请求周期见 [V1 HTTP API 完整示例](http_api.md)。

## 使用本地文档库 {#doclib}

先启动文档库，查看本地解析服务支持的档位。

```bash
mineru server start
mineru server status --json
```

运行示例前，请确认 `parse_server.local.supported_tiers` 中包含 `standard`。如果本地解析服务尚未启用，可运行 `mineru config set parse_server.local.mode managed`，由 MinerU 托管本地解析服务，默认使用标准档。启动后再次检查服务状态。

下面的示例只请求第 1 页，再从缓存中读取该页。为兼容旧版客户端，示例使用绝对路径。省略 `page_range` 时，Doclib 默认请求 PDF 的前 10 页，独立调用 `parse()` 则默认解析整份 PDF。

```python
import time
from pathlib import Path

from mineru import DoclibClient
from mineru.doclib import ParseRequest

client = DoclibClient()
try:
    request = ParseRequest(path=str(Path("document.pdf").absolute()), tier="standard", page_range="1")
    submit = client.ensure_parse(request)
    for parse_id in submit.wait_parse_ids:
        task = client.get_parse(parse_id)
        while task.status in ("pending", "parsing"):
            time.sleep(1)
            task = client.get_parse(parse_id)
        if task.status != "done":
            raise RuntimeError(f"Parse {parse_id} ended as {task.status}: {task.error_code} {task.error_msg}")

    page = client.read_content(f"doc:{submit.short_id}/tier:{submit.tier}/page:1")
    print(page.content)
finally:
    client.close()
```

`ensure_parse()` 返回任务回执。等 `wait_parse_ids` 中的任务全部成功后，就可以读取结果。对同一文件再次运行示例时，已缓存的页面可以直接复用。全部命中缓存时，任务列表为空，代码会直接读取页面。

跨文档搜索、目录监听和按定位符续读的用法见 [Doclib SDK 参考](../../next/sdk/doclib-client.md)。

## 不使用 SDK 的 HTTP 调用

创建 → 上传 → 轮询 → 下载的闭环也可以直接用 HTTP 调用完成。[V1 HTTP API 完整示例](http_api.md) 提供单文件 curl 流程与可恢复的脚本客户端，覆盖 PUT 上传、终态处理和结果下载。上传后无需额外 complete 请求。

4.1 主 API 使用 `/v1/tasks`，不提供旧 `/file_parse` 和 `/tasks` 路由；同步 `/v1/file_parse` 由独立包装服务提供。既有客户端迁移见[迁移指南](../reference/migration_4.md)，Python 渲染与结果保存见[输出格式](../reference/output_files.md)。
