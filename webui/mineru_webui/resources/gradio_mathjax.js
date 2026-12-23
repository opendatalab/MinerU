// 入口使用 defer，在它执行前复用 DocVortex 的 TeX 限制和 ui/safe 配置。
(() => {
    const config = window.MathJax;
    const entry = document.getElementById("MathJax-script");
    config.loader.paths = { fonts: new URL("../fonts", entry.src).href };
    config.loader.load.unshift("input/tex", "output/svg");
    // 预览保留 textsc 的参数和分组，省略不支持的小型大写样式。导出文本不变。
    config.tex.macros = { ...config.tex.macros, textsc: ["{#1}", 1] };
    config.output = { font: "mathjax-newcm" };
    // 内联字形路径，避免依赖外部字体和 <base href="about:srcdoc"> 下的 <use> 片段引用。
    config.svg = { fontCache: "none" };
    // 按需构建未装载菜单与语音组件，无需注册它们的选项和初始化回调。
    delete config.options.enableMenu;
    delete config.options.enableEnrichment;
    delete config.startup.ready;
})();
