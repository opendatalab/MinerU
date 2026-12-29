// 等正文和可选目录工具栏都就绪后，在结果 iframe 内冻结原表头。
document.addEventListener("DOMContentLoaded", () => {
    const toolbar = document.querySelector(".mineru-outline-toolbar");
    const visible = new Map();

    // 表格本身负责横向滚动，sticky 的 top 也相对表格。换算成正文视口位置，
    // 让浏览器保留原列宽、横向滚动和表尾约束，不再创建纵向滚动区。
    const update = () => {
        if (!visible.size) return;
        const top = toolbar?.getBoundingClientRect().bottom ?? 0;
        const available = innerHeight - top;
        for (const [table, header] of visible) {
            const rect = table.getBoundingClientRect();
            // 短表无需冻结，过高的首行也不能遮住大半个阅读区。
            const freeze = rect.top < top && rect.bottom > top && rect.height > available &&
                header.offsetHeight < available / 2;
            header.classList.toggle("mineru-frozen-header", freeze);
            header.style.top = freeze ? `${top - rect.top}px` : "";
        }
    };

    // 只跟踪进入视口的外层表格，长文档滚动时不遍历全部表格。
    const observer = new IntersectionObserver(entries => {
        for (const { target: table, isIntersecting } of entries) {
            if (isIntersecting) visible.set(table, table.tHead || table.rows[0]);
            else visible.delete(table);
        }
        update();
    });
    for (const table of document.querySelectorAll(".docvortex-document table:not(table table)")) {
        // 有 thead 时整组冻结。无标记时沿用 Markdown 首行，跨入正文的合并单元格保留原位。
        const first = table.rows[0];
        if (!first || (!table.tHead && [...first.cells].some(cell => cell.rowSpan !== 1))) continue;
        observer.observe(table);
    }
    const resize = new ResizeObserver(update);
    resize.observe(document.body);
    window.addEventListener("scroll", update, { passive: true });
    window.addEventListener("resize", update);
    // 结果切换时释放本页监听和观察器。
    window.addEventListener("pagehide", () => {
        observer.disconnect();
        resize.disconnect();
        window.removeEventListener("scroll", update);
        window.removeEventListener("resize", update);
    }, { once: true });
}, { once: true });
