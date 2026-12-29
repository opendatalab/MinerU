# 本地解析 SDK

核对入口：`mineru/parser/__init__.py`、`mineru/parser/mineru_parser.py`、`mineru/backend/analyze.py`。

## 公开入口

`mineru.parser` 导出 `parse`、`parse_async`、`MinerUParser`、`MinerUApiParser`、`DocumentParser`、
`ParseResult`、`MIDDLE_JSON_SCHEMA_VERSION`、`ApiTaskStatus` 和 `ApiJobStatus`。
`ApiJobStatus` 只是 `ApiTaskStatus` 的 Python 类型别名，不恢复 Jobs HTTP 接口。

`parse()` 和 `parse_async()` 接受同一组参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `path` | 必填 | 本地 `str` 或 `Path` |
| `tier` | `standard` | `flash/basic/standard/advanced`；不接受 `None` 或 `auto` |
| `ocr_mode` | `auto` | `auto/txt/ocr` |
| `image_analysis` | `True` | 图片分析开关 |
| `page_range` | 空字符串 | PDF 页范围；空字符串表示全部 |
| `source_context` | `None` | 内部调用方保留 HTML 来源上下文 |
| `vlm_config` | `None` | 使用全局 VLM 配置；显式对象完整覆盖并复制 |

`MinerUParser` 构造参数为 `tier/parse_mode/image_analysis/vlm_config`，其中 `parse_mode` 对应便捷函数的 `ocr_mode`。
实例的 `parse()` / `parse_async()` 接收 `path/page_range/source_context`。

```python
from mineru.parser import MinerUParser
from mineru.parser.writer import FileBasedDataWriter

with MinerUParser(tier="flash", parse_mode="txt") as parser:
    result = parser.parse("report.pdf", page_range="1-3")
    result.save(FileBasedDataWriter("output"))
```

## 路由与执行

本地路径读取后按文件类型进入 `doc_analyze()` / `aio_doc_analyze()`。
图片先转为 PDF。PDF 支持 [页范围](../page-ranges.md)，非 PDF 输入的非空页范围报错。
启用自动分页时，支持横向分页的 DocVortex 会检查宽幅图片中的重复竖线、虚线和分色边界。
识别出至少三个独立折面后，按画面从左到右生成页面。仅有栏间留白或一条中缝时保持整页。
折页计划采用 `axis="x"`，切点对应转正后的图片横坐标。设置 `MINERU_LONG_PAGE_PAGINATION=off` 可关闭自动分页。

Standard OCR 对明显缩小的宽幅单图，优先从验证过的整页图像中裁取小正文框，保留版面和页码。
已经纠偏、无法确认原图坐标或超过像素预算时，继续使用页面渲染图。

使用本地 V4 版面的 OCR 页默认启用 `model.page_rectification`。整页矫正综合方向置信度、旋转、
剪切和透视参数。小角度候选需要页面不同区域的长边共同支持。

版面确定后，横排文字和独立公式可在当前页矩形、原图矩形和四角拉平图中选择识别输入。
整页变换使局部字行明显更斜时，可以回取仅做直角回正的原图，短页码也能受益。
若同一块还满足拉平条件，会从原图一次采样，确认切边安全、字行更平且水平投影更集中后才替换原图裁片。
局部选择不改变块坐标和导出素材。表格、行内公式及图片保持页级裁图。关闭该开关会同时停用整页和局部矫正。

Basic 在实际执行整页联合矫正后，会检查表格切图的横竖线。规整的全线表仍可首选 UNet，
网格证据不足时优先使用 LynxTSR。只有横竖线都支持分格且结构存在穿线或切字风险时，才用 UNet 复核。
如果 LynxTSR 的单元格与文字框一一对应且没有切字，只有表格内部也有分隔线证据，才会采用单元格更多的 UNet 结果。
未经联合矫正的页面（包括仅做直角旋转的页面）沿用原有选型。

OFD、Microsoft Office、WPS Office、OpenDocument、Apple iWork、RTF、CSV/TSV、LaTeX、EPUB 和网页文档由 DocVortex 解析并记录实际 Flash/txt 元数据。
直接 Python parser 的有效 tier 参数不改变这些原生路径；CLI 单文件对显式质量档位另有校验，见 [档位边界](tiers-errors.md)。

Flash PDF 的 `auto` 会分类，`txt` 直接走原生解析，`ocr` 走 Flash OCR；不会在显式 txt 后追加 OCR 回退。
Basic/Standard/Advanced 的 effort 分别为 medium/high/xhigh。

`DocumentParser` 的默认异步实现在线程中调用同步方法，默认 batch 按输入顺序调用，异步 batch 使用 gather。
`MinerUParser` 覆盖异步方法并调用实际异步分析门面，不能将所有引擎概括为线程池实现。
`close()` 与上下文管理器属于 parser 生命周期；结果不依赖已关闭的源文档。

SDK 不使用 Doclib 数据库或缓存。导入公开包不启动服务或加载推理模型；实际执行按需加载。
远程 VLM 配置会把模型输入发往指定推理服务，它与使用 [MinerUApiParser](api-parser.md) 上传整份源文件的 Tasks 接口不同。
