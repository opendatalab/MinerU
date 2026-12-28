import "./native-preview.css";

// 工具栏仅使用 WebUI 词典和固定标记，文档内容始终按文本或图片展示。
export async function showNative(root, suffix, text, loadBlob) {
    const toolbar = document.createElement("header");
    const body = document.createElement("main");
    root.replaceChildren(toolbar, body);
    root.removeAttribute("role");
    root.className = "native-preview";
    if (suffix === "tex" || suffix === "latex") {
        const blob = await loadBlob();
        return showTex(toolbar, body, text, blob);
    }
    const cover = window.frameElement?.dataset.cover;
    toolbar.textContent = text("preview_first_page");
    const page = document.createElement("section");
    const img = new Image();
    img.alt = toolbar.textContent;
    img.src = "data:image/jpeg;base64," + cover;
    page.className = "cover";
    page.append(img);
    body.append(page);

    const controls = document.createElement("div");
    controls.className = "zoom";
    controls.innerHTML = '<button>−</button><button>100%</button><button>+</button>';
    toolbar.append(controls);
    let zoom = 100;
    const labels = ["office_zoom_out", "office_zoom_fit", "office_zoom_in"];
    [...controls.children].forEach((button, index) => {
        button.title = text(labels[index]);
        button.setAttribute("aria-label", button.title);
        button.onclick = () => {
            zoom = index === 1 ? 100 : Math.max(25, Math.min(400, zoom + (index - 1) * 25));
            img.style.width = zoom + "%";
            controls.children[1].textContent = zoom + "%";
        };
    });
}

// 严格读取单份 UTF-8 源码，不加载引用文件，不执行宏或文档脚本。
async function showTex(toolbar, body, text, blob) {
    toolbar.textContent = text("tex_source");
    let source;
    try {
        source = new TextDecoder("utf-8", { fatal: true }).decode(await blob.arrayBuffer());
        if (source.includes("\0")) throw new Error("Invalid TeX");
    } catch {
        body.setAttribute("role", "alert");
        body.textContent = text("tex_preview_failed");
        return;
    }
    const pre = document.createElement("pre");
    const code = document.createElement("code");
    pre.className = "tex-source";
    code.textContent = source;
    pre.append(code);
    body.append(pre);
    // 大文件保留完整纯文本，限制高亮与逐行测量产生的 DOM 数量。
    if (blob.size > 512 * 1024 || source.split("\n", 10001).length > 10000) return;
    try {
        const base = location.pathname.split("/gradio_api/file=")[0] + "/_mineru/render/prismjs/components/";
        window.Prism = { manual: true };
        await import(/* @vite-ignore */ base + "prism-core.min.js");
        await import(/* @vite-ignore */ base + "prism-latex.min.js");
        await import("prismjs/plugins/line-numbers/prism-line-numbers.js");
        code.className = "language-latex";
        pre.classList.add("line-numbers");
        window.Prism.highlightElement(code);
    } catch {
        code.textContent = source;
        pre.classList.remove("line-numbers");
    }
}
