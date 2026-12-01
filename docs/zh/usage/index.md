# 使用指南 {#_1}

## 按任务选择入口 {#_2}

<div class="grid cards" markdown>

-   :material-console:{ .lg .middle } **转换文件或目录**

    用 `mineru-kit parse` 导出 Markdown、Middle JSON 或 ZIP。默认解析 PDF 全部页，`-o` 指定输出位置。

    :octicons-arrow-right-24: [第一次转换](../quick_start/index.md)

-   :material-file-eye-outline:{ .lg .middle } **在浏览器核对原文**

    选择文件和页范围，点击原文或解析结果即可双向定位。

    :octicons-arrow-right-24: [WebUI 操作指南](webui.md)

-   :material-bookshelf:{ .lg .middle } **保存、搜索与续读**

    用 `mineru parse` 将文件入库，再用 `mineru search` 和 `mineru read` 访问缓存内容。

    :octicons-arrow-right-24: [文档库与 Agent 阅读](quick_usage.md)

-   :material-code-braces:{ .lg .middle } **在程序中处理文档**

    Python 可在本地解析或连接远程服务。HTTP 调用可选择异步批次或同步返回单个附件。

    :octicons-arrow-right-24: [Python SDK](sdk_api.md) · [异步 Tasks](tasks.md) · [单文件同步接口](file_parse.md)

-   :material-connection:{ .lg .middle } **接入现有工作流**

    获取 n8n 下载模板，或查看各历史教程适用的版本与场景。

    :octicons-arrow-right-24: [第三方集成](integrations.md)

</div>

## 参数和排障 {#_3}

查看[命令行工具](cli_tools.md)了解导出和等待参数，查看[输出格式](../reference/output_files.md)确定需要的文件。部署模型、API 或多 GPU 服务请从[部署与运维](../deployment/index.md)开始。[常见问题](../faq/index.md)
