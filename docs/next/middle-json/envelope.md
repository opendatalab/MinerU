# Model / Middle JSON 统一外层协议

DocVortex 0.10.0 与 MinerU 4.5.6 起使用 Middle JSON 2.1。

两边共用 `docvortex.schema` 定义的文档类型。Model JSON 保持 2.0，Middle JSON 使用 2.1。

```json
{
  "schema": "docvortex.middle",
  "schema_version": "2.1",
  "metadata": {
    "file_suffix": "pdf",
    "producer": {"name": "mineru", "version": "4.5.6"}
  },
  "extensions": {"mineru": {"tier": "standard", "parse_mode": "txt"}},
  "is_full_document": true,
  "pages": []
}
```

Model 使用 `docvortex.model`、`page_index_map` 及原来的逐页 raw block 列表；
Middle 保留 `is_full_document`、PageInfo、Block 和 Span。默认写出保留协议头、
完整 metadata 和空 extensions。JSON Schema 由同一组声明字段生成。

Python 使用 `document.metadata.file_suffix` 和 `document.metadata.producer`，
旧顶层字段和转发属性全部移除。构造器要求明确提供格式和生产者；解析入口参数不变。
`ModelJson.from_dict/from_json`、`MiddleJson.from_dict/from_json` 是统一读取入口，
`ParseResult.from_dict/from_json` 直接委托并校验可选的 MinerU 扩展。

## 来源与产品扩展

Model 和 Middle 共用可选的 `extensions.source_file_suffix`，记录原始文件名最后一个扩展名，转为小写并去掉前导点。
它与解析格式相同时仍写入。例如 `a.PDF` 对应 `pdf` 和 `pdf`，`a.JPG` 对应 `jpg` 和 `pdf`。
路由、渲染和坐标判断继续使用 `metadata.file_suffix`。裸字节、无后缀输入及旧结果允许缺省来源后缀。
Tasks 以逻辑文件名为准，WebUI 使用图片转 PDF 之前的文件名。Structured Content 与结果包保留来源后缀。
DocLib 按内容共享的批次不保存路径后缀。调用 `read_cached_middle_json(path, source_path=...)` 时才从指定原件路径恢复。

`producer` 只表达真实生成来源。加载、渲染、保存不改写，Model 到 Middle 深拷贝
来源和扩展。没有 MinerU 扩展的 DocVortex 文档可以直接在 MinerU 渲染。

`extensions.mineru` 仅含实际 `tier` 和最终 `parse_mode`；
`flash/medium/high/xhigh` 映射为 `flash/basic/standard/advanced`。
仅接受 `txt/ocr`，不存请求值或 `auto`，不重复存 `effort/mineru_version`。
MinerU 校验已存在的自身扩展；DocVortex 不依赖产品枚举，完整保留其他应用扩展。

### 矫正页的原文定位

OCR 页成功执行整页旋转或联合矫正后，块坐标和布局尺寸以矫正页为准。
可选的 `extensions.mineru_source_transforms` 按原文零基页号的十进制字符串保存
3 × 3 逆变换矩阵，仅记录已矫正的页。选页时，键与 `PageInfo.page_idx` 同步映射。

局部四角拉平和回取原图仅改变识别输入。OCR 行框在写入前已变换回当前页面，
块定位和素材沿用页面坐标。局部处理不会新增来源矩阵，调用方无需再对单块做逆变换。

回到原文定位时，将矫正页归一化点 `[x, y, 1]ᵀ` 左乘对应矩阵，再除以第三分量，
得到原页显示方向的归一化坐标。原 PDF 自带的旋转已计入显示方向。
矩形需投影四角，取外接框并裁到页内。缺少映射时沿用原坐标。
视觉块逐个投影主体和说明后再求可见区域的外接框。投影中不可见的主体不提供原文截图，
可见说明仍可定位。原文视图仅供截图和预览，下载的 Middle JSON 保持矫正坐标。
Advanced 在联合矫正页复用 V4 版面，仍保留 `tier="advanced"` 和调用时的图片分析设置。

## 序列化和素材

DocumentResult 与 ParseResult 继续存在。MinerU 的 PDF ParseResult 序列化仍省略
递归 image_base64，非 PDF 保持原有图片表示；源对象不被修改。因此协议统一不代表
所有结果包装的图片字段完全相同。DocVortex 继续使用 AssetStore 和显式素材外置。
Structured Content 迁移 metadata/extensions，但不带 Model/Middle 协议标识；
Content List V1/V2 内容契约不变。
HTTP 请求、输出文件名和 ZIP 布局保持不变；ZIP 内文档必须使用完整新版协议。

## 严格协议与 Doclib 历史缓存

通用 ParseResult、DocVortex codec、HTTP/ZIP 和 Gradio 仍联合校验 schema 与版本，
不接受历史协议，不提供旧格式写出。Bundle 清单继续使用 `docvortex.bundle` 2.0。包内 Middle 必须是 2.1，可选 Model 必须是 2.0。

Doclib 的持久化读取边界单独兼容 3.4.5（含旧 1.0 pages 包装）、旧 MinerU 2.0 和 DocVortex Middle 2.0，
在内存中转换为当前 MiddleJson。兼容成功的批次可用于读取、缓存命中、覆盖范围和 FTS。
压缩先转换并比较来源、扩展及整本标识，一致才合并并写出新协议；损坏或冲突时保留源数据。
详见 [Doclib 历史兼容](doclib-compatibility.md)。普通读取不修改历史文件和数据库记录。
