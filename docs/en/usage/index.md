# Usage Guide

## Choose a workflow {#table-of-contents}

<div class="grid cards" markdown>

-   :material-console:{ .lg .middle } **Convert a file or folder**

    Use `mineru-kit parse` for Markdown, Middle JSON, or a ZIP. It processes all PDF pages by default and writes to the path supplied with `-o`.

    :octicons-arrow-right-24: [First conversion](../quick_start/index.md)

-   :material-file-eye-outline:{ .lg .middle } **Review a file in the browser**

    Select a file and page range, then click the source or result to see its counterpart.

    :octicons-arrow-right-24: [WebUI guide](webui.md)

-   :material-bookshelf:{ .lg .middle } **Keep and search parsed results**

    Add a file with `mineru parse`, then use `mineru search` and `mineru read` to access cached passages.

    :octicons-arrow-right-24: [Document library and agents](quick_usage.md)

-   :material-code-braces:{ .lg .middle } **Parse from an application**

    Call a local or remote parser from Python. Over HTTP, submit an asynchronous batch or wait for a single attachment.

    :octicons-arrow-right-24: [Python SDK](sdk_api.md) · [Tasks](tasks.md) · [Synchronous API](file_parse.md)

-   :material-connection:{ .lg .middle } **Connect an existing workflow**

    Get the n8n download template or check which releases the historical tutorials cover.

    :octicons-arrow-right-24: [Third-party integrations](integrations.md)

</div>

## Options and troubleshooting {#getting-started}

Look up export and wait options in the [CLI guide](cli_tools.md) and available files in [output formats](../reference/output_files.md). For models, API servers, and multi-GPU workers, start with [deployment](../deployment/index.md). [FAQ](../faq/index.md)
