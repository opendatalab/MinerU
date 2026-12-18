const root = location.origin + location.pathname.split("/gradio_api/file=")[0] + "/_mineru/render/";
let ready;

// 只在出现 Office 公式时加载 MathML 和 SVG 组件，使用可直接绘制到画布的 STIX2 路径。
async function createEngine() {
    window.MathJax = {
        startup: { typeset: false, input: ["mml"] },
        loader: { paths: { fonts: root + "fonts" }, load: ["input/mml", "output/svg", "ui/safe"] },
        output: { font: "mathjax-stix2" },
        svg: { fontCache: "none", displayOverflow: "overflow", linebreaks: { inline: false } },
        options: { safeOptions: { allow: { URLs: "none", classes: "none", cssIDs: "none", styles: "none" } } },
    };
    const script = document.createElement("script");
    script.id = "MathJax-script";
    script.src = root + "mathjax/startup.js";
    script.integrity = __MATHJAX_INTEGRITY__;
    script.crossOrigin = "anonymous";
    await new Promise((resolve, reject) => {
        script.onload = resolve;
        script.onerror = reject;
        document.head.append(script);
    });
    await window.MathJax.startup.promise;
}

// 同一个预览框内的公式并发请求共享初始化过程。
async function loadMathJax() {
    ready ??= createEngine();
    await ready;
}

// 沿用 OOXML 引擎的千分之一 em 单位，给画布布局返回宽度和基线上下的高度。
async function mathMLToSvg(mml) {
    await loadMathJax();
    const node = await window.MathJax.mathml2svgPromise(mml, { display: true });
    const svg = node.querySelector("svg");
    if (!svg || node.querySelector("[data-mjx-error]")) throw new Error("Invalid formula SVG");
    const { y, width, height } = svg.viewBox.baseVal;
    return {
        svg: new XMLSerializer().serializeToString(svg),
        widthEm: width / 1000,
        ascentEm: Math.max(0, -y / 1000),
        descentEm: Math.max(0, (height + y) / 1000),
    };
}

export const math = { loadMathJax, mathMLToSvg };
