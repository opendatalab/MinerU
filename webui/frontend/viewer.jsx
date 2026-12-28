import React from "react";
import { createRoot } from "react-dom/client";
import "@exav/viewer/styles.css";
import { doc, docx, keynote, numbers, odp, ods, odt, ppt, pptx, rtf, xls, xlsx } from "@exav/viewer/office";
import { ViewerBody, ViewerProvider, builtinTranslate } from "@exav/viewer/react";

// OLE 预览按扩展名选阅读器，OOXML 仍由包内容判型。保留用户上传的原始文件名。
function withWpsExtension(plugin, extension) {
    const match = { ...plugin.match, extensions: [...plugin.match.extensions, extension] };
    return { ...plugin, match };
}

const plugins = [
    docx(), xlsx(), pptx(),
    withWpsExtension(doc(), ".wps"), withWpsExtension(xls(), ".et"), withWpsExtension(ppt(), ".dps"),
    odt(), ods(), odp(), rtf(), numbers(), keynote(),
];
const root = document.getElementById("viewer");
const i18n = window.parent.__mineruI18n;
const fallback = builtinTranslate("en");

// 复用 WebUI 的双语文案，第三方组件的其他消息保留原文。
function translate(key, values) {
    const name = "office_" + key;
    const text = i18n?.text(name, values);
    return text && text !== name ? text : fallback(key, values);
}

// 只读取当前 Gradio 实例的文件，不允许通过预览地址指定外部服务。
async function showDocument() {
    const marker = "/gradio_api/file=";
    const prefix = location.pathname.split(marker)[0] + marker;
    const source = new URL(new URLSearchParams(location.search).get("file"), location.origin);
    if (source.origin !== location.origin || !source.pathname.startsWith(prefix)) throw new Error("Invalid Office preview URL");
    const name = decodeURIComponent(source.pathname.split("/").pop());
    const suffix = name.split(".").pop().toLowerCase();
    // 浏览器仅在需要显示内容时读取原件，预览封面不下载整个包。
    async function loadBlob() {
        const response = await fetch(source, { mode: "same-origin", redirect: "error" });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.blob();
    }
    // Keynote 和已有 Office 文件共用只读引擎。
    async function openOffice(target) {
        const blob = await loadBlob();
        const file = { id: name, name, type: blob.type, source: { blob } };
        target.removeAttribute("role");
        target.replaceChildren();
        createRoot(target).render(
            <ViewerProvider plugins={plugins} translate={translate}>
                <ViewerBody file={file} />
            </ViewerProvider>
        );
    }
    if (["pages", "key", "tex", "latex"].includes(suffix)) {
        const { showNative } = await import("./native-preview.js");
        return showNative(root, suffix, i18n.text, loadBlob, openOffice);
    }
    return openOffice(root);
}

root.textContent = translate("loading");
// 失败仅影响原文预览，解析仍由 WebUI 独立提交。
showDocument().catch((error) => {
    console.warn("Office preview failed", error);
    root.setAttribute("role", "alert");
    root.textContent = translate("error_office");
});
