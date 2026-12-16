// 入口使用 defer，在它执行前复用 DocVortex 的 TeX 限制和 ui/safe 配置。
(() => {
    const config = window.MathJax;
    const entry = document.getElementById("MathJax-script");
    config.loader.paths = { fonts: new URL("../fonts", entry.src).href };
    config.loader.load.unshift("input/tex", "output/chtml");
    config.output = { font: "mathjax-newcm" };
    // 按需构建未装载菜单与语音组件，无需注册它们的选项和初始化回调。
    delete config.options.enableMenu;
    delete config.options.enableEnrichment;
    delete config.startup.ready;
})();
