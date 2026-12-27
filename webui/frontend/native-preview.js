import "./native-preview.css";

// 工具栏仅使用 WebUI 词典和固定标记，文档内容始终按文本或图片展示。
export async function showNative(root, suffix, text, loadBlob, openSlides) {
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
    const pages = suffix === "pages";
    const page = document.createElement("section");
    const controls = document.createElement("div");
    if (cover) {
        const img = new Image();
        img.alt = text(pages ? "preview_first_page" : "preview_cover");
        img.src = "data:image/jpeg;base64," + cover;
        page.className = "cover";
        page.append(img);
        body.append(page);
        controls.className = "zoom";
        controls.innerHTML = '<button>−</button><button>100%</button><button>+</button>';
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
    if (pages) {
        toolbar.textContent = text("preview_first_page");
        toolbar.append(controls);
        return;
    }
    const slides = document.createElement("section");
    body.append(slides);
    const choices = document.createElement("div");
    const hint = document.createElement("span");
    hint.textContent = text("preview_slide_hint");
    toolbar.append(choices, controls, hint);
    const first = document.createElement("button");
    const deck = document.createElement("button");
    first.textContent = text("preview_cover");
    deck.textContent = text("preview_slides");
    if (cover) choices.append(first, deck);
    else choices.textContent = deck.textContent;

    // 首次打开才加载幻灯片，之后只切换显隐以保留页码。
    function select(showSlides) {
        first.setAttribute("aria-pressed", String(!showSlides));
        deck.setAttribute("aria-pressed", String(showSlides));
        controls.hidden = page.hidden = showSlides;
        hint.hidden = slides.hidden = !showSlides;
        if (showSlides && !slides.hasChildNodes()) {
            slides.textContent = text("office_loading");
            openSlides(slides).catch(() => {
                slides.setAttribute("role", "alert");
                slides.textContent = text("office_error_office");
            });
        }
    }
    first.onclick = () => select(false);
    deck.onclick = () => select(true);
    select(!cover);
}

// 用户触发复制时优先使用剪贴板接口，局域网 HTTP 下使用浏览器选区复制。
async function copySource(source) {
    if (navigator.clipboard?.writeText) return navigator.clipboard.writeText(source);
    const input = document.createElement("textarea");
    input.value = source;
    document.body.append(input);
    try {
        input.select();
        if (!document.execCommand("copy")) throw new Error("Copy failed");
    } finally {
        input.remove();
    }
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
    pre.className = "tex-source wrap";
    code.textContent = source;
    pre.append(code);
    body.append(pre);
    const wrap = document.createElement("button");
    const copy = document.createElement("button");
    toolbar.append(wrap, copy);
    copy.textContent = text("tex_copy");
    copy.onclick = async () => {
        try {
            await copySource(source);
            copy.textContent = text("tex_copied");
        } catch {
            copy.textContent = text("tex_copy_failed");
        }
        setTimeout(() => { copy.textContent = text("tex_copy"); }, 1800);
    };
    wrap.textContent = text("tex_wrap");
    wrap.setAttribute("aria-pressed", "true");
    wrap.onclick = () => {
        wrap.setAttribute("aria-pressed", String(pre.classList.toggle("wrap")));
        window.Prism?.plugins?.lineNumbers?.resize(pre);
    };
    // 大文件保留完整纯文本和复制操作，限制高亮与逐行测量产生的 DOM 数量。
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
