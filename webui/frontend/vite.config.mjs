import { cpSync, readFileSync, realpathSync } from "node:fs";
import { createHash } from "node:crypto";
import { resolve } from "node:path";
import { defineConfig } from "vite";

const outDir = resolve(import.meta.dirname, "../mineru_webui/resources/office_preview");
const digest = createHash("sha384").update(readFileSync("node_modules/mathjax/startup.js")).digest("base64");
// 用 npm 版本锁定同一套 Exav 补丁，防止升级后混用旧 WASM 和新版 JS 绑定。
const exavVersion = JSON.parse(readFileSync("node_modules/@exav/viewer/package.json", "utf8")).version;
const exavDir = realpathSync(`vendor/exav-${exavVersion}`);

export default defineConfig({
    base: "./",
    define: { __MATHJAX_INTEGRITY__: JSON.stringify("sha384-" + digest) },
    resolve: {
        alias: {
            "mineru-office-math": resolve(import.meta.dirname, "shared-math.js"),
            "exav_viewer_docs_bg.wasm": resolve(exavDir, "exav_viewer_docs_bg.wasm"),
            "exav_viewer_sheets_bg.wasm": resolve(exavDir, "exav_viewer_sheets_bg.wasm"),
            "exav_viewer_slides_bg.wasm": resolve(exavDir, "exav_viewer_slides_bg.wasm"),
        },
    },
    build: {
        target: "esnext",
        outDir,
        emptyOutDir: true,
        rollupOptions: { input: "viewer.html" },
    },
    plugins: [{
        name: "mineru-exav-office",
        // 沿用原模块路径解析相对导入，加载支持隐藏表的渲染器并注入离线公式引擎。
        load(id) {
            if (!id.endsWith("/@exav/viewer/dist/office/renderer.js")) return;
            const source = readFileSync(resolve(exavDir, "renderer.js"), "utf8");
            const option = "useGoogleFonts: ctx.options.useGoogleFonts ?? false,";
            if (!source.includes(option) || !source.includes("ctx.options.hiddenSheetMode")) {
                this.error("Check the exav Office renderer options before upgrading.");
            }
            return 'import { math } from "mineru-office-math";\n' + source.replace(option, "math,");
        },
        // 浏览器运行时依赖的许可证随预览资源一起分发。
        writeBundle() {
            for (const file of [
                "@exav/viewer/LICENSE", "@exav/viewer/NOTICE", "@exav/viewer/LICENSES",
                "@silurus/ooxml/LICENSE", "@silurus/ooxml/THIRD_PARTY_NOTICES.md",
                "react/LICENSE", "react-dom/LICENSE", "scheduler/LICENSE",
            ]) {
                cpSync("node_modules/" + file, outDir + "/licenses/" + file, { recursive: true });
            }
        },
    }],
});
