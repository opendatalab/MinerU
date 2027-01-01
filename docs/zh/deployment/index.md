# 部署与运维

## 选择运行方式 {#services}

<div class="grid cards" markdown>

-   :material-monitor:{ .lg .middle } **本机交互解析**

    安装 `mineru[webui]` 后，`mineru-kit webui` 默认托管本地解析 worker。打开启动时打印的地址，转换一个文件。

    :octicons-arrow-right-24: [WebUI 指南](../usage/webui.md)

-   :material-api:{ .lg .middle } **为应用提供解析服务**

    `mineru-kit api-server` 提供异步 Tasks。检查 `/v1/health` 和 `/v1/tiers`，再提交一个文件。

    :octicons-arrow-right-24: [单文件 HTTP 示例](../usage/http_api.md#curl-example)

-   :material-server-network:{ .lg .middle } **让多个服务共用一个地址**

    用 Router 调度多 GPU 或多个已有解析服务。向 Router 地址提交同一个 Tasks 示例即可检查部署。

    :octicons-arrow-right-24: [部署 Router](router.md)

-   :material-download-outline:{ .lg .middle } **上传文件并收取附件**

    在 Tasks 服务前启动 file-parse，检查同步返回的附件或 `202` 响应中的查询地址。

    :octicons-arrow-right-24: [file-parse 服务](../usage/file_parse.md)

-   :material-chip:{ .lg .middle } **提供远程 VLM 推理**

    运行 `mineru-kit vlm-server` 或使用已有的 OpenAI 兼容模型服务。在解析端设置 `model.vlm.server_url`，用 Standard 或 Advanced 解析样本。

    :octicons-arrow-right-24: [远程连接配置](../usage/model_source.md)

</div>

## 准备硬件与模型 {#prepare}

1. **检查设备**

    运行 `mineru-kit hardware info --json` 查看设备、运行时及已有校准记录。要获取推荐档位，运行 `mineru-kit hardware detect`；首次 ONNX 校准可能下载模型。[档位与运行环境](../usage/tiers.md)

2. **选择运行环境**

    原生文档可直接使用基础包。部署模型推理时，按目标设备选择[扩展模块](../quick_start/extension_modules.md)、[NVIDIA Docker 镜像](../quick_start/docker_deployment.md)或[昇腾 NPU 部署指南](ascend.md)。多 GPU 设备分配见 [GPU 与引擎参数](../usage/advanced_cli_parameters.md)。

3. **准备模型**

    按部署使用的后端和引擎[下载、验证模型](../usage/model_source.md)。`mineru-kit models show` 展示实际选择和就绪状态，`models verify` 可以用退出码检查所需文件。离线运行前先完成下载和验证。

4. **启动服务**

    服务的 `--tier` 是 PDF/图片的开放上限；原生文档使用 Flash。

!!! tip "核对请求与产物"
    先用原生 HTML 核对请求与下载，再用代表实际负载的 PDF 或图片验证需要的推理档位。
