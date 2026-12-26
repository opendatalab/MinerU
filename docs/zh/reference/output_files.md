# 输出格式与结果协议

选择输出前，先按下表找到使用的入口。命令响应、可供继续渲染的协议文件和面向阅读的下载文件各有用途。

## 入口支持范围

| 入口 | 输出 |
| --- | --- |
| `mineru parse` | Markdown；`--json` 为含状态、内容、定位和继续阅读信息的命令响应 |
| `mineru read` | Markdown 或 `--format image`；只读取已缓存内容 |
| `mineru-kit parse` | `markdown`、`middle_json`、`zip` |
| V1 Tasks / file-parse | `default`、`docx`、`html`、`latex`，支持组合；`default` 是 Markdown、Middle JSON、Structured Content 和图片组成的 ZIP |
| [WebUI 下载](../usage/webui.md#downloads) | Markdown ZIP、JSON ZIP（Structured Content）、HTML、DOCX、LaTeX ZIP、EPUB、PDF。PDF 从解析结果渲染。 |
| `ParseResult` | `markdown()`、`structured_content()`、`to_dict()`、`to_json()`、`save(writer)` |
| `mineru.render.render()` | 下列九种目标格式 |

`mineru parse --json` 的响应不是 MiddleJson，不能直接传给 `ParseResult.from_dict()`。远端服务的产物范围由该服务声明。

## ZIP 图片命名

`mineru-kit parse --format zip`、V1 API ZIP 和 Gradio 的 Markdown/JSON/LaTeX 下载共用
DocVortex 图片物化与命名规则。ZIP 文件名和正文成员组织仍由各入口决定。

| 图片位置 | 路径示例 |
| --- | --- |
| 图片、表格、图表的直接载荷 | `images/page_0_image_1.png`、`images/page_0_table_2.png`、`images/page_0_chart_3.png` |
| 图片正文的内嵌图 | `images/page_0_image_1_1.png` |
| 表格、图表正文的内嵌图 | `images/page_0_table_image_2_1.png`、`images/page_0_chart_image_3_1.png` |
| 独立公式图片 | `images/page_0_equation_4.png` |

页号是从 0 开始的原始 `page_idx`，块号取所属视觉父块 index；正文内序号从 1 开始，
按所有 `<img src=...>` 的顺序计数，外链图片保留原地址但也占序号。
同名同字节复用，同名不同字节追加 `_duplicate_n`；不同语义位置不按内容合并名称。
默认结果包将扩展名转为小写，保留原有图片字节，并同步更新正文中的引用。

历史 ZIP 按已有引用读取，不自动改名或生成旧名称别名。下游应读取实际图片引用，避免拼接旧的
`image_body` / `table_body` 文件名。WebUI 从已保存的结果包读取素材。

### PDF 切图与段内小图

解析生成的切图统一使用有损 WebP（`quality=90`、`method=0`），例如 `images/page_0_image_1.webp`。读取素材时请使用 Markdown 或 JSON 中的实际路径。已有结果和其他来源的图片仍可能使用 PNG、JPEG 等格式。

Tasks 和 WebUI 导出 LaTeX 压缩包时，会把引用的 WebP 转成 PNG 并更新 `.tex` 中的路径。一次请求同时导出默认结果和 LaTeX 时，同一张图可能有两份文件。Markdown 和 Middle JSON 仍引用 WebP，LaTeX 引用 PNG。

正文中的 `[IMG-1]` 链接指向同页的小图。每页重新编号，跨页或分批汇总时请用链接的 `url` 匹配目标的 `anchor`。例如，`page_idx=4` 的首个段内小图链接为 `#mineru-inline-p5-img-1`。

## 九种渲染目标

| `RenderFormat` | 格式 | Python 返回类型 |
| --- | --- | --- |
| `MARKDOWN` | Markdown | `str` |
| `HTML` | HTML | `str` |
| `LATEX` | LaTeX | `str` |
| `DOCX` | Word | `bytes` |
| `EPUB` | EPUB | `bytes` |
| `PDF` | 原始块布局或语义重排 PDF | `bytes` |
| `STRUCTURED_CONTENT` | 通用结构化内容 | `dict` |
| `CONTENT_LIST` | Content List V1 | `list[dict]` |
| `CONTENT_LIST_V2` | 按页组织的 Content List V2 | `list[list[dict]]` |

PDF 默认采用 `PdfLayout.AUTO`：PDF 来源且几何完整时按原始块布局导出；旧结果缺少几何时整份回退重排并记录诊断。`ORIGINAL` 严格要求 PDF 来源、页面尺寸和必要 bbox；`REFLOW` 显式使用语义重排。OFD、Office 等来源默认仍重排。块内文字可选择和复制，表格、图表允许使用区域图；不承诺逐像素复刻。

```python
from mineru.render import PdfLayout, PdfRenderOptions, RenderFormat, render, render_pdf

pdf_bytes = render_pdf(result.middle_json, layout=PdfLayout.ORIGINAL)
pdf_bytes = render(result.middle_json, RenderFormat.PDF,
                   options=PdfRenderOptions(layout=PdfLayout.REFLOW))
```

原布局导出保留源页数和空白页。调试排版时，可查阅[开发参考中的布局规则](../../next/middle-json/rendering.md#mineru-pdf)。

Flash 解析 PDF 时，行间公式使用保留的公式图像导出。已有缓存保留原结果，重新解析后获得更新的几何和图片。DocVortex 的依赖范围见对应版本的 [MinerU 包声明](https://github.com/opendatalab/MinerU/blob/master/pyproject.toml)。

```python
from pathlib import Path
from mineru.parser import parse
from mineru.render import render, RenderFormat

result = parse("report.docx", tier="flash")
html = render(result.middle_json, RenderFormat.HTML)
Path("report.html").write_text(html, encoding="utf-8")
```

### 在 Markdown 中保留页眉和页脚

默认的 Markdown 渲染会省略页眉和页脚。如果解析阶段识别到了这些内容，
`result.structured_content()` 仍会保留对应的 `header` 和 `footer` 块。
使用 `RenderMode.FULL` 渲染同一结果，即可将这些块写入 Markdown。

```python
from mineru.render import RenderMode, render_markdown

full_markdown = render_markdown(result.middle_json, mode=RenderMode.FULL)
```

`RenderMode.FULL` 还会输出识别到的页码和旁注，在页间插入 `---` 分隔线，并保留跨页段落和表格在原文中的分页。
若只需提取合同编号，可直接读取 `result.structured_content()` 中的 `header` 或 `footer` 块。

## 中间 JSON

`ModelJson` 保存分析结果 `pages` 和 `page_index_map`；`MiddleJson` 保存后处理后的有序页面和语义块。JSON 消费端通过序列化后的 `schema` 与 `schema_version` 两个键识别数据（`docvortex.model` 或 `docvortex.middle`，协议版本 `2.0`）。协议身份在 Python 类型中的属性名为 `schema_id`，但序列化键名是 `schema`；读写 JSON 时一律使用序列化键。不要只根据版本数字判断文档种类。

`metadata` 包含文件类型、生产者和文档属性；`extensions["mineru"]` 记录实际执行的 `tier` 与最终 `parse_mode`。版本来自 `metadata.producer.version`，不重复放在产品扩展中。页面包含 `page_idx` 与 `blocks`，`page_idx` 从 0 开始，区别于 CLI 中从 1 开始的 PDF 页码。

所有 PDF tier 的同步和异步分析都会写入 `extensions.docvortex_layout`。扩展版本为 1，`pages` 包含源 `page_idx`、`width_pt`、`height_pt` 及可选的 `image_rotations`。宽高按 bbox 的可见方向，以 pt 为单位四舍五入为正整数，例如 `342.5` 保存为 `343`。旧版 Model JSON 和 Middle JSON 中的浮点宽高在读取时按同一规则转换。选页、空白页、多窗口和分页缓存汇总按源页号保留几何。主协议版本为 2.0，导出只需要 MiddleJson 和图片素材。

以下示例由当前公开类型序列化生成，`4.0.0` 是正式版文档的示意生产者版本；可选字段可被省略，实际输出为准：

```json
{
  "metadata": {
    "file_suffix": "html",
    "producer": {
      "name": "mineru",
      "version": "4.0.0"
    }
  },
  "extensions": {
    "mineru": {
      "tier": "flash",
      "parse_mode": "txt"
    }
  },
  "pages": [
    {
      "page_idx": 0,
      "blocks": [
        {
          "type": "text",
          "index": 0,
          "content": [
            {
              "type": "text",
              "content": "Hello MinerU"
            }
          ]
        }
      ]
    }
  ],
  "is_full_document": true,
  "schema": "docvortex.middle",
  "schema_version": "2.0"
}
```

可以通过 `ParseResult.from_json(result.to_json())` 往返读取当前结果。旧版 `_backend`、`pdf_info`、`_version_name` 不属于此协议；历史数据兼容见[迁移指南](migration_4.md)，不要手工改一个版本号就当作格式已迁移。

### 把矫正后的区域标回原文

OCR 旋转或矫正整页后，块的 `bbox` 使用矫正页的归一化坐标。WebUI 和 Doclib 截图会自动映射回原文。自行绘制标框时，请读取 Middle JSON 的可选字段 `extensions.mineru_source_transforms`。键是从 0 开始的 `page_idx` 转成的字符串，例如第 5 页使用 `"4"`。若该页没有矩阵，沿用原坐标。

对矩形的四个角点分别应用该页的 3 × 3 逆变换矩阵。将矩阵左乘列向量 `[x, y, 1]ᵀ` 得到 `[u, v, w]ᵀ`，用 `(u/w, v/w)` 作为原页上的归一化点。取四个投影点的外接框，裁到页内后再按显示宽高换算成像素。原 PDF 的页面旋转已计入映射。

## Structured Content

`structured_content()` 返回面向消费端的内容结构，而非中间协议的另一个名称。它保留 `metadata` 和 `extensions`，将自然语言 span 转为更易消费的文本；它不携带协议身份，不要为它补造 `schema` 或 `schema_version` 字段。

```json
{
  "pages": [
    {
      "page_idx": 0,
      "blocks": [
        {
          "type": "text",
          "content": "Hello MinerU"
        }
      ]
    }
  ],
  "metadata": {
    "file_suffix": "html",
    "producer": {
      "name": "mineru",
      "version": "4.0.0"
    }
  },
  "extensions": {
    "mineru": {
      "tier": "flash",
      "parse_mode": "txt"
    }
  },
  "is_full_document": true
}
```

## 文件保存、ZIP 与素材

`ParseResult.save(writer)` 先在文档副本上物化图片，再写出 `markdown.md`、`middle_json.json`、`structured_content.json` 和 `images/` 素材。`mineru-kit parse --format zip` 使用这一保存入口；Tasks 通过独立的多格式打包流程生成 [default 或其他格式](../usage/tasks.md#outputs-and-downloads)。ModelJson 仅用于内部分析，不进入 SDK、CLI、Tasks 或 Gradio 结果。包内三种消费格式引用同一组素材，图片字节、源页号、块索引及旋转元数据保持不变。

```python
from mineru.parser.writer import FileBasedDataWriter

result.save(FileBasedDataWriter("output"))
```

PDF 的 `ParseResult.to_dict()` / `to_json()` 仍省略块中的 `image_base64`，因此独立结构 JSON 不等于携带素材的结果包。`save(writer)` 不重新裁图或旋转图片；已有路径却缺少字节时在写出前失败，不隐式读取当前目录或网络。API 客户端设置 `include_images=True` 后，从 ZIP 恢复直接图片和视觉 HTML 内嵌图片；Gradio 复用这些素材，PDF 导出只需 MiddleJson 与图片文件，无需源 PDF 或 ModelJson。`include_images=False` 保持结构读取行为。历史错误结果包需要重新生成。

在 WebUI 中核对布局时，区域框直接叠加在原文预览上。下载菜单中的 PDF 由保存的解析结果渲染。操作步骤见 [WebUI 原文定位](../usage/webui.md#source-tracing)。

<figure class="mineru-figure mineru-figure--layout" markdown>

![示例 PDF 上叠加的版面区域和阅读顺序编号](../../images/layout_example.png){ loading=lazy width=1014 height=1317 }

<figcaption>这张双栏页面中，粉色框为正文，蓝色框为标题，绿色框为公式。红色编号标出阅读顺序：先读左栏的 1–4，再读右栏的 5–16。</figcaption>
</figure>
