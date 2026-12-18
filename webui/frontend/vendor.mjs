// 从锁定的 npm 发行包复制浏览器所需资源。Python 安装和运行阶段都无需 Node.js。
import { createHash } from "node:crypto";
import { cpSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";

const root = resolve(import.meta.dirname, "../mineru_webui/resources/render");
const versions = JSON.parse(readFileSync("package.json", "utf8")).dependencies;
const integrity = {};
rmSync(root, { recursive: true, force: true });

// 只处理显式列出的运行时文件，保留按需扩展的相对路径和原始字节。
function copy(source, target = source) {
    const path = resolve(root, target);
    mkdirSync(dirname(path), { recursive: true });
    cpSync("node_modules/" + source, path, { recursive: true });
}

for (const file of ["startup.js", "core.js", "input/tex.js", "input/mml.js", "input/tex/extensions",
    "output/chtml.js", "output/svg.js", "ui/safe.js"]) {
    copy("mathjax/" + file);
}
for (const [name, output] of [["newcm", "chtml"], ["stix2", "svg"]]) {
    const font = "mathjax-" + name + "-font";
    for (const suffix of [output, output + ".js"]) {
        copy("@mathjax/" + font + "/" + suffix, "fonts/" + font + "/" + suffix);
    }
}
for (const file of readdirSync("node_modules/prismjs/components")) {
    if (file.endsWith(".min.js")) copy("prismjs/components/" + file);
}
copy("prismjs/plugins/autoloader/prism-autoloader.min.js", "prismjs/prism-autoloader.min.js");
copy("mermaid/dist/mermaid.min.js", "mermaid/mermaid.min.js");
for (const name of ["prismjs", "mermaid", "mathjax"]) copy(name + "/LICENSE");
for (const file of ["mathjax/startup.js", "prismjs/components/prism-core.min.js",
    "prismjs/prism-autoloader.min.js", "mermaid/mermaid.min.js"]) {
    integrity[file] = "sha384-" + createHash("sha384").update(readFileSync(resolve(root, file))).digest("base64");
}
writeFileSync(resolve(root, "manifest.json"), JSON.stringify({ versions, integrity }, null, 2) + "\n");
