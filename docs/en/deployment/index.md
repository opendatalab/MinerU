# Deployment

## Choose a service {#services}

<div class="grid cards" markdown>

-   :material-monitor:{ .lg .middle } **Parse interactively on one machine**

    Install `mineru[webui]`. The `mineru-kit webui` command manages a local parsing worker by default. Open the address printed at startup and convert a file.

    :octicons-arrow-right-24: [WebUI guide](../usage/webui.md)

-   :material-api:{ .lg .middle } **Offer parsing to applications**

    `mineru-kit api-server` exposes the asynchronous Tasks API. Inspect `/v1/health` and `/v1/tiers`, then submit a file.

    :octicons-arrow-right-24: [Single-file HTTP example](../usage/http_api.md#curl-example)

-   :material-server-network:{ .lg .middle } **Share one service address**

    A Router can schedule work across GPUs or existing parsing services. Submit the same Tasks example to its address.

    :octicons-arrow-right-24: [Deploy a Router](router.md)

-   :material-download-outline:{ .lg .middle } **Return a single attachment**

    Run file-parse in front of a Tasks service. Check the attachment or the status URL in a `202` response.

    :octicons-arrow-right-24: [file-parse service](../usage/file_parse.md)

-   :material-chip:{ .lg .middle } **Serve remote VLM inference**

    Run `mineru-kit vlm-server` or use an existing OpenAI-compatible model service. Set `model.vlm.server_url` on the parser and try a Standard or Advanced parse.

    :octicons-arrow-right-24: [Remote service configuration](../usage/model_source.md)

</div>

## Prepare hardware and models {#prepare}

1. **Inspect devices**

    Use `mineru-kit hardware info --json` to inspect devices, runtimes, and existing calibration records. Use `mineru-kit hardware detect` for a tier recommendation. Initial ONNX calibration may download a model. [Tiers and runtimes](../usage/tiers.md)

2. **Choose a runtime**

    The base package can parse native documents directly. For model inference, select the [optional modules](../quick_start/extension_modules.md), an [NVIDIA Docker image](../quick_start/docker_deployment.md), or the [Ascend NPU deployment guide](ascend.md) for the target device. For multi-GPU assignments, see [GPU and engine parameters](../usage/advanced_cli_parameters.md).

3. **Prepare models**

    [Download and verify the models](../usage/model_source.md) for the backend and engine you will run. `mineru-kit models show` reports selection and readiness. Use the exit code from `models verify` to check required files. Complete both steps before going offline.

4. **Start the service**

    The server's `--tier` sets the ceiling for PDFs and images. Native documents use Flash.

!!! tip "Verify a result"
    Use native HTML to check the request and download path, then parse a representative PDF or image at the inference tier you need.
