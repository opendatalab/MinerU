import { cpSync, readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { resolve } from "node:path";
import { defineConfig } from "vite";

const outDir = resolve(import.meta.dirname, "../mineru_webui/resources/office_preview");
const digest = createHash("sha384").update(readFileSync("node_modules/mathjax/startup.js")).digest("base64");

export default defineConfig({
    base: "./",
    define: { __MATHJAX_INTEGRITY__: JSON.stringify("sha384-" + digest) },
    resolve: { alias: { "mineru-office-math": resolve(import.meta.dirname, "shared-math.js") } },
    build: {
        target: "esnext",
        outDir,
        emptyOutDir: true,
        rollupOptions: { input: "viewer.html" },
    },
    plugins: [{
        name: "mineru-exav-office",
        // exav 0.0.3 未公开 math 选项。在三个 OOXML 阅读器共用的参数中启用公式，禁止远程字体。
        transform(source, id) {
            if (!id.endsWith("/@exav/viewer/dist/office/renderer.js")) return;
            const option = "useGoogleFonts: ctx.options.useGoogleFonts ?? false,";
            if (!source.includes(option)) this.error("Check the exav Office renderer options before upgrading.");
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
