// 纵向吸顶完全交给浏览器；表格尺寸变化时才重新判断是否需要横向滚动。
document.addEventListener("DOMContentLoaded", () => {
    const toolbar = document.querySelector(".mineru-outline-toolbar");
    const layouts = new Map();
    const controller = new AbortController();

    // 同一张表的表头、表身可能同时变宽，每次布局只处理一次。
    const resize = new ResizeObserver(entries => {
        const changed = new Set(entries.map(entry => entry.target.closest("table")));
        for (const table of changed) layouts.get(table)();
    });
    for (const table of document.querySelectorAll(".docvortex-document table:not(table table)")) {
        // 没有显式表头时沿用首行，跨入正文的合并单元格保留原位。
        const header = table.tHead || table.rows[0];
        if (!header || (!table.tHead && [...header.cells].some(cell => cell.rowSpan !== 1))) continue;

        let mirror;
        // 宽表保留原生横滚，只同步横向位置，纵向滚动不读写布局。
        const sync = () => { mirror.scrollLeft = table.scrollLeft; };
        // 只按表头高度保留遮挡保护，短表和长表采用相同的吸顶规则。
        const layout = () => {
            const available = innerHeight - (toolbar?.offsetHeight || 0);
            const height = header.offsetHeight;
            const enabled = height > 0 && height < available / 2;
            const wide = table.scrollWidth > table.clientWidth;
            table.classList.toggle("mineru-fit-table", enabled && !wide);
            header.classList.toggle("mineru-frozen-header", enabled && !wide);
            if (!enabled || !wide) {
                if (mirror) {
                    table.removeEventListener("scroll", sync);
                    table.parentElement.replaceWith(table);
                    mirror = null;
                }
                return;
            }

            // 横滚容器会截断 sticky 的纵向参照。只把表头的展示副本放到同一网格，
            // 由原表负责列宽、内容选择和溯源，网格底边限制表头随表尾退出。
            if (!mirror) {
                const grid = document.createElement("div");
                grid.className = "mineru-table-grid";
                mirror = document.createElement("div");
                mirror.className = "mineru-header-copy mineru-frozen-header";
                mirror.inert = true;
                mirror.setAttribute("aria-hidden", "true");
                table.before(grid);
                grid.append(table, mirror);
                table.addEventListener("scroll", sync, { passive: true, signal: controller.signal });
            }
            // 表内标题在首行之前，吸顶副本从首行的真实位置开始，避免遮住标题。
            if (table.caption) {
                mirror.style.marginTop = `${header.getBoundingClientRect().top - table.getBoundingClientRect().top}px`;
            }
            const copy = header.cloneNode(true);
            const cells = header.querySelectorAll("th, td");
            // 复用浏览器算好的单元格宽度，避免按表头文字重新分配多级表头的列宽。
            copy.querySelectorAll("th, td").forEach((cell, i) => {
                cell.style.width = cell.style.minWidth = `${cells[i].getBoundingClientRect().width}px`;
            });
            // 首行可能缺少末列标题，按完整表宽保留与正文相同的横滚范围。
            const track = document.createElement("div");
            track.style.width = `${table.scrollWidth}px`;
            track.append(copy);
            mirror.replaceChildren(track);
            sync();
        };
        layouts.set(table, layout);
        resize.observe(table);
        resize.observe(header);
    }
    // 仅视口高度变化时，表格本身可能不触发 ResizeObserver。
    window.addEventListener("resize", () => {
        for (const layout of layouts.values()) layout();
    }, { signal: controller.signal });
    // 预览卸载时一起释放尺寸观察和横滚监听。
    window.addEventListener("pagehide", () => {
        resize.disconnect();
        controller.abort();
    }, { once: true });
}, { once: true });
