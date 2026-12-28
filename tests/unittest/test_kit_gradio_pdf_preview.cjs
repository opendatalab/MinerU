// 执行生产预览控制器，验证本地文件、服务器准备及结果更新共享唯一 iframe。
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const crypto = require("node:crypto").webcrypto;
const script = fs.readFileSync(require("node:path").join(__dirname, "../../webui/mineru_webui/resources/gradio_pdf_preview.js"), "utf8");
const location = new URL("https://mineru.test/prefix/");
let disposed = 0;
let revoked = 0;
let blobs = 0;
const activations = [];
const events = {};
const host = { children: [], replaceChildren(...nodes) { this.children = nodes; } };
// 最小 DOM 替身只观察真实创建、释放和 URL，不模拟 Gradio 内部状态。
const document = {
    querySelector: selector => selector === ".mineru-pdf-host" ? host : null,
    createElement: tag => ({
        tag, attributes: {},
        // 单独保存帧的加载失败事件，模拟迟到的旧帧通知。
        addEventListener(name, handler) { this[name] = handler; },
        setAttribute(name, value) { this.attributes[name] = value; },
        remove() { host.children = host.children.filter(node => node !== this); },
        contentWindow: { __mineruPdfDisposePreview() { disposed++; } },
    })
};
class LocalURL extends URL {
    // 使用浏览器同源 Blob URL，记录释放次数。
    static createObjectURL() { return `blob:${location.origin}/${++blobs}`; }
    static revokeObjectURL() { revoked++; }
}
const window = {
    addEventListener: (name, fn) => events[name] = fn,
    __mineruI18n: { text: key => key },
    __mineruTrace: { reset() {}, activate(...values) { activations.push(values); } },
    __mineruUpload: { isImage: name => name.endsWith(".png"), invalidate() {}, sync() {}, prepared(error) { this.error = error; } },
};
const invoke = vm.runInNewContext(`(${script})`, { window, document, location, crypto, URL: LocalURL, URLSearchParams });
// 使用真实文件路径而非编码后的 URL 判断文件身份。
const file = name => ({ path: `/cache/${name}`, url: `/prefix/gradio_api/file=/cache/${name}`, orig_name: name });
const first = file('中文 #?%&".pdf');
const viewer = file("assets/viewer.html");
invoke("setup", viewer);
const state = window.__mineruPdfPreview;
state.local({ name: first.orig_name }, "local-one");
const originalFrame = state.frame;
assert.ok(originalFrame && state.uploading);
assert.equal(new URLSearchParams(new URL(originalFrame.src).hash.slice(1)).get("file"), `blob:${location.origin}/1`);
invoke("reset", null);
assert.equal(state.frame, originalFrame);
// 上传开始的空 FileData 仍须产生本次选择票据，让后端立即清除旧结果。
const selectedTicket = JSON.parse(invoke("prepare", null));
assert.equal(selectedTicket.id, "local-one");
assert.equal(selectedTicket.path, "");
assert.equal(selectedTicket.revision, state.revision);
assert.equal(state.frame, originalFrame);
// 失效旧源的空路径回执不能清空已经显示的上传失败信息。
window.__mineruUpload.error = "upload failed";
assert.equal(invoke("prepared", JSON.stringify({ ...selectedTicket, error: "" })), "");
assert.equal(window.__mineruUpload.error, "upload failed");
const uploadingRevision = state.revision;
assert.equal(state.bind(first, "local-one"), true);
assert.ok(state.revision > uploadingRevision);
invoke("reset", first);
const ticket = JSON.parse(invoke("prepare", first));
const preparedFirst = file("sources/local-one/document.pdf");
assert.equal(invoke("prepared", JSON.stringify({ ...ticket, pdf: preparedFirst })), first.path);
invoke("source", first, first, viewer);
for (const id of ["run-one", "run-two"]) {
    invoke("begin");
    invoke("result", preparedFirst, first, viewer, id);
    assert.equal(state.frame, originalFrame);
}
assert.deepEqual(activations.map(values => [...values]), [["run-one", "local-one"], ["run-two", "local-one"]]);
assert.equal(disposed, 0);
invoke("prepared", JSON.stringify({ ...ticket, error: "copy failed" }));
assert.equal(host.children[0], originalFrame);
invoke("clear");
assert.equal(disposed, 1);
assert.equal(revoked, 1);
assert.equal(invoke("prepared", JSON.stringify({ ...ticket, pdf: first })).value, undefined);
assert.equal(state.frame, null);

// 图片上传后就加载准备好的 PDF，转换结果不得再次创建查看器。
const picture = file("photo.png");
state.local({ name: "photo.png" }, "image-one");
assert.equal(state.frame, null);
state.bind(picture, "image-one");
invoke("reset", picture);
const imageTicket = JSON.parse(invoke("prepare", picture));
invoke("prepared", JSON.stringify({ ...imageTicket, pdf: file("sources/photo.pdf") }));
const imageFrame = state.frame;
assert.ok(imageFrame);
invoke("begin");
invoke("result", file("sources/photo.pdf"), picture, viewer, "image-run");
assert.equal(state.frame, imageFrame);
state.local({ name: "photo.png" }, "image-two");
assert.equal(state.bind(picture, "image-one"), false);
invoke("prepared", JSON.stringify({ ...imageTicket, pdf: file("old.pdf") }));
assert.equal(state.frame, null);

// 示例及 Windows 路径继续正确编码，并拒绝跨源文件。
invoke("clear");
invoke("reset", first);
invoke("source", first, first, viewer);
let params = new URLSearchParams(new URL(state.frame.src).hash.slice(1));
assert.equal(decodeURIComponent(new URL(params.get("file")).pathname), `/prefix/gradio_api/file=${first.path}`);
const win = { path: "C:\\cache\\中文 #1.pdf", url: "/prefix/gradio_api/file=C:/cache/中文 #1.pdf" };
invoke("reset", win);
invoke("source", win, win, viewer);
params = new URLSearchParams(new URL(state.frame.src).hash.slice(1));
assert.equal(decodeURIComponent(new URL(params.get("file")).pathname), "/prefix/gradio_api/file=C:/cache/中文 #1.pdf");
const external = { path: "/cache/external.pdf", url: "https://other.test/gradio_api/file=/cache/external.pdf" };
invoke("reset", external);
invoke("source", external, external, viewer);
assert.equal(state.frame, null);
assert.equal(host.children[0].attributes.role, "alert");
events.pagehide();

// 分页回执须从本地单页 Blob 切换到服务端 PDF，迟到的原件预览不能覆盖它。
state.local({ name: "large.pdf" }, "long-pdf");
const longSource = file("large.pdf");
const longBlobFrame = state.frame;
state.bind(longSource, "long-pdf");
const longTicket = JSON.parse(invoke("prepare", longSource));
const derived = file("sources/large.paginated.pdf");
invoke("prepared", JSON.stringify({ ...longTicket, pdf: derived, replace_preview: true }));
const derivedFrame = state.frame;
assert.notEqual(derivedFrame, longBlobFrame);
assert.equal(new URL(new URLSearchParams(new URL(derivedFrame.src).hash.slice(1)).get("file")).pathname,
    "/prefix/gradio_api/file=/cache/sources/large.paginated.pdf");
invoke("source", longSource, longSource, viewer);
assert.equal(state.frame, derivedFrame);

// 外部服务重新分页后，实际结果 PDF 替换上传预览；迟到的准备回执不能改回旧坐标。
invoke("begin");
const serverPdf = file("run-server/paginated.pdf");
invoke("result", serverPdf, longSource, viewer, "run-server");
const serverFrame = state.frame;
assert.notEqual(serverFrame, derivedFrame);
assert.equal(new URLSearchParams(new URL(serverFrame.src).hash.slice(1)).get("file"), new URL(serverPdf.url, location).href);
invoke("prepared", JSON.stringify({ ...longTicket, pdf: derived, replace_preview: true }));
invoke("source", longSource, longSource, viewer);
assert.equal(state.frame, serverFrame);
assert.deepEqual([...activations.at(-1)], ["run-server", "long-pdf"]);
// 同一上传改选普通页面时，成功回执可切回原先准备的整本 PDF。
invoke("begin");
invoke("result", derived, longSource, viewer, "run-original");
assert.equal(new URLSearchParams(new URL(state.frame.src).hash.slice(1)).get("file"), new URL(derived.url, location).href);

// 准备回执早于查看器初始化时，迟到的原件通知仍须挂载派生 PDF。
invoke("clear");
state.viewer = null;
const early = file("before-setup.pdf");
const earlyTicket = JSON.parse(invoke("prepare", early));
invoke("prepared", JSON.stringify({ ...earlyTicket, pdf: derived, replace_preview: true }));
assert.equal(state.frame, null);
invoke("source", early, early, viewer);
assert.equal(new URLSearchParams(new URL(state.frame.src).hash.slice(1)).get("file"), new URL(derived.url, location).href);

// Pages 不依赖预览就绪即可转换，旧回执和旧 iframe 的错误均不能替换当前预览。
const pages = file("文档 #1.PAGES");
const pagesTicket = JSON.parse(invoke("prepare", pages));
assert.equal(state.readyPath, pages.path);
const pagesPdf = file("sources/文档 #1.pdf");
const pagesReceipt = JSON.stringify({ ...pagesTicket, pdf: pagesPdf });
invoke("prepared", pagesReceipt);
const pagesFrame = state.frame;
assert.equal(host.children.length, 1);
assert.equal(host.children[0], pagesFrame);
assert.match(pagesFrame.className, /\bmineru-quicklook-frame\b/);
assert.equal(decodeURIComponent(new URL(new URLSearchParams(new URL(pagesFrame.src).hash.slice(1)).get("file")).pathname),
    "/prefix/gradio_api/file=" + pagesPdf.path);
pagesFrame["mineru-pdf-load-error"]();
assert.equal(state.frame, null);
assert.equal(host.children.length, 0);
assert.equal(state.readyPath, pages.path);
invoke("clear");
invoke("prepared", pagesReceipt);
assert.equal(state.frame, null);
invoke("reset", first);
invoke("source", first, first, viewer);
const replaced = state.frame;
pagesFrame["mineru-pdf-load-error"]();
invoke("prepared", pagesReceipt);
assert.equal(state.frame, replaced);
assert.equal(host.children.length, 1);
// Keynote 可先转换再显示快速查看，失败时撤掉提示，换成 Numbers 后不接受迟到的 PDF。
const keynote = file("讲稿.KEY");
const keyTicket = JSON.parse(invoke("prepare", keynote, true));
assert.equal(state.readyPath, keynote.path);
assert.equal(host.children[0].attributes.role, "status");
invoke("begin");
invoke("result", null, keynote, viewer, "key-run");
const keyReceipt = JSON.stringify({ ...keyTicket, pdf: file("sources/讲稿.pdf") });
invoke("prepared", keyReceipt);
assert.match(state.frame.className, /\bmineru-quicklook-frame\b/);
state.frame["mineru-pdf-load-error"]();
assert.equal(host.children.length, 0);
assert.equal(state.readyPath, keynote.path);
invoke("clear");
const fallbackTicket = JSON.parse(invoke("prepare", keynote, true));
invoke("prepared", JSON.stringify({ ...fallbackTicket, pdf: null }));
assert.equal(host.children.length, 0);
assert.equal(state.readyPath, keynote.path);
const numbers = file("账本.numbers");
invoke("prepare", numbers);
invoke("prepared", JSON.stringify({ ...fallbackTicket, pdf: file("late.pdf") }));
assert.equal(state.frame, null);
assert.equal(host.children.length, 0);
// 非 Mac 宿主不显示快速查看的加载提示。
invoke("prepare", keynote, false);
assert.equal(host.children.length, 0);
console.log("Persistent PDF, local upload identity, image preparation and URL checks passed");
