const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const downloads = [];

global.document = {
    body: { appendChild() { /* 模拟临时下载链接挂载。 */ } },
    createElement() {
        // 记录真实脚本发起的下载，重复成功事件不得重复触发链接。
        return { click() { downloads.push([this.href, this.download]); }, remove() {} };
    },
};
// 使用产品词典和真实语言解析器；默认中文以保留既有行为断言。
Object.defineProperty(globalThis, "navigator", { value: { languages: ["zh-CN"] }, configurable: true });
global.window = { __mineruI18n: vm.runInThisContext(fs.readFileSync(
    path.join(__dirname, "../../webui/mineru_webui/resources/gradio_i18n.js"), "utf8"
))(JSON.parse(fs.readFileSync(0, "utf8"))) };
const reduce = vm.runInThisContext(fs.readFileSync(path.join(__dirname, "../../webui/mineru_webui/resources/gradio_download.js"), "utf8"));
const formats = [["markdown", "Markdown"], ["json", "JSON"], ["html", "HTML"], ["docx", "DOCX"], ["latex", "LaTeX"], ["epub", "EPUB"], ["pdf", "PDF"]];
// 调用实际产品脚本，保持 DOM 替身只负责记录下载行为。
const step = (action, format = "", ...args) => reduce(action, formats, format, formats.find(([name]) => name === format)?.[1], ...args);
const receipt = (request, error = "") => JSON.stringify({ request, error });
const file = { url: "/gradio_api/file=/cache/test.html", orig_name: "含 空格.html" };
step("activate", "", "run-a");
for (const [format, label] of formats) {
    for (let click = 0; click < 2; click++) {
        const [token, busy] = step("begin", format, "run-a");
        assert.equal(busy.interactive, false);
        assert.match(busy.value, /准备中/);
        assert.deepEqual(step("begin", format, "run-a"), ["", { __type__: "update" }, { __type__: "update" }]);
        const count = downloads.length;
        // 重复开始的空令牌回执不能消费尚未完成的有效请求。
        assert.deepEqual(
            step("complete", format, null, receipt("", "ignored duplicate"), "run-a"),
            [{ __type__: "update" }, { __type__: "update" }],
        );
        assert.equal(downloads.length, count);
        const [ready, notice] = step("complete", format, file, receipt(token), "run-a");
        assert.equal(downloads.length, count + 1);
        assert.deepEqual(downloads.at(-1), [file.url, file.orig_name]);
        assert.equal(ready.value, label);
        assert.equal(ready.interactive, true);
        assert.equal(notice, "");
        step("complete", format, file, receipt(token), "run-a");
        assert.equal(downloads.length, count + 1);
    }
}
const [failed] = step("begin", "pdf", "run-a");
const [restored, error] = step("complete", "pdf", null, receipt(failed, "<bad> & failed"), "run-a");
assert.equal(restored.interactive, true);
assert.ok(error.includes("&lt;bad&gt; &amp; failed"));
assert.ok(!error.includes("<bad>"));
const [retry] = step("begin", "pdf", "run-a");
const count = downloads.length;
const reset = step("reset");
assert.equal(reset[0], "");
assert.deepEqual(reset.slice(1, 8), Array(7).fill(null));
assert.ok(reset.slice(-8, -1).every(update => update.interactive === false));
step("activate", "", "run-b");
const [current] = step("begin", "pdf", "run-b");
assert.deepEqual(step("begin", "pdf", "run-a"), ["", { __type__: "update" }, { __type__: "update" }]);
assert.deepEqual(step("begin", "pdf", ""), ["", { __type__: "update" }, { __type__: "update" }]);
assert.deepEqual(step("complete", "pdf", file, receipt(retry), "run-b"), [{ __type__: "update" }, { __type__: "update" }]);
assert.equal(downloads.length, count);
step("complete", "pdf", file, receipt(current), "run-b");
assert.equal(downloads.length, count + 1);

// 重复文件事件保留完整下载状态，包括已经生成的结果和尚未返回的下载令牌。
const source = {id: "a".repeat(32), revision: 1, path: "/cache/source.pdf"};
window.__mineruPdfPreview = {sourceId: source.id, source: source.path};
step("source", "", JSON.stringify(source));
step("activate", "", "run-c");
const [duplicateToken] = step("begin", "html", "run-c");
const duplicate = step("source", "", JSON.stringify(source));
assert.equal(duplicate.length, formats.length * 4 + 2);
assert.ok(duplicate.every(value => value.__type__ === "update" && Object.keys(value).length === 1));
const beforeDuplicate = downloads.length;
step("complete", "html", file, receipt(duplicateToken), "run-c");
assert.equal(downloads.length, beforeDuplicate + 1);

// 新的本地选择立即撤销旧下载，迟到的旧选择票据不能撤销新结果。
const replacement = {id: "b".repeat(32), revision: 2, path: ""};
window.__mineruPdfPreview = {sourceId: replacement.id, source: ""};
const changed = step("source", "", JSON.stringify(replacement));
assert.equal(changed[0], "");
assert.ok(changed.slice(-8, -1).every(update => update.interactive === false));
step("activate", "", "run-d");
const [replacementToken] = step("begin", "pdf", "run-d");
const stale = step("source", "", JSON.stringify(source));
assert.equal(stale.length, formats.length * 4 + 2);
assert.ok(stale.every(value => value.__type__ === "update" && Object.keys(value).length === 1));
step("complete", "pdf", file, receipt(replacementToken), "run-d");
assert.equal(downloads.length, beforeDuplicate + 2);
console.log("download lifecycle passed");
