// 用 playwright-cli run-code --filename 执行。demo1.pdf 的五张原表应分别冻结 1、2、2、2、2 行。
async (page) => {
    const iframe = page.locator("iframe.mineru-rendered-html-frame");
    await iframe.scrollIntoViewIfNeeded();
    const frame = await (await iframe.elementHandle()).contentFrame();
    // 用预览脚本验证完整行边界。第二行另起的合并格应延伸到第三行，不能多取正文。
    const sample = await page.context().newPage();
    try {
        const script = await frame.locator("script[data-mineru-table-headers]").textContent();
        const first = '<tr><td rowspan="2">Site</td><td colspan="2">Percentile</td></tr>';
        const second = '<tr><td>10</td><td>20</td></tr>';
        const chain = '<tr><td rowspan="2">A</td><td>B</td></tr><tr><td>C</td><td>D</td></tr>';
        const body = '<tr><td>Data</td><td>1</td><td>2</td></tr>';
        await sample.setContent(`<article class="docvortex-document">
            <table>${first}${second}${body}</table><table>${first}${chain}${body}</table>
            <table>${first}${chain}</table></article><script>${script}</script>`);
        const counts = await sample.locator("table").evaluateAll(tables => tables.map(t => t.tHead?.rows.length || 0));
        if (counts.join() !== "2,3,0") throw new Error(`Unexpected visual header rows: ${counts}`);
    } finally {
        await sample.close();
    }
    // 在结果视口中连续往返滚动。每帧滚动后立即读坐标，避免等 scroll 回调修正后才检查。
    return frame.evaluate(async () => {
        // 让连续两次滚动分属不同的动画帧。
        const tick = () => new Promise(resolve => requestAnimationFrame(resolve));
        const top = document.querySelector(".mineru-outline-toolbar")?.getBoundingClientRect().bottom || 0;
        const results = [];
        const initial = scrollY;
        // 即使短表位于文档末尾，也要能滚过整个表格。
        const spacer = document.createElement("div");
        spacer.style.height = "100vh";
        document.body.append(spacer);
        try {
            await tick();
            for (const table of document.querySelectorAll(".docvortex-document table:not(table table)")) {
                const source = table.tHead || table.rows[0];
                if (!source?.offsetHeight || table.closest("details:not([open])")) continue;
                const headerRows = table.tHead?.rows.length || 1;
                // 跨行首格未单独成组时，整张表只有一个视觉行，没有可滚动的正文。
                if (!table.tHead && [...source.cells].some(cell => cell.rowSpan !== 1)) continue;
                const header = table.parentElement.querySelector(":scope > .mineru-header-copy") || source;
                const rect = table.getBoundingClientRect();
                const range = rect.height - header.offsetHeight;
                if (range < 2 || source.offsetHeight >= (innerHeight - top) / 2) continue;
                const start = scrollY + rect.top - top;
                let drift = 0;
                for (const fraction of [0.1, 0.2, 0.35, 0.5, 0.65, 0.5, 0.35, 0.2, 0.1]) {
                    await tick();
                    scrollTo(0, start + range * fraction);
                    drift = Math.max(drift, Math.abs(header.getBoundingClientRect().top - top));
                }
                if (drift > 1) throw new Error(`Header moved by ${drift}px during vertical scrolling`);

                // 横滚到表尾，即使首行缺少末列标题，展示的每个表头格也应与原列对齐。
                const previous = table.scrollLeft;
                table.scrollLeft = table.scrollWidth;
                await tick();
                await tick();
                const cells = source.querySelectorAll("th, td");
                const shown = header.querySelectorAll("th, td");
                if (shown.length !== cells.length || [...shown].some((cell, i) =>
                    Math.abs(cell.getBoundingClientRect().left - cells[i].getBoundingClientRect().left) > 1)) {
                    throw new Error("Frozen header no longer follows the columns");
                }
                results.push({
                    rows: table.rows.length, headerRows, short: rect.height <= innerHeight - top, drift, scrollLeft: table.scrollLeft,
                });
                table.scrollLeft = previous;
                scrollTo(0, start + rect.height);
                if (header.getBoundingClientRect().bottom > table.getBoundingClientRect().bottom + 1) {
                    throw new Error("Header overlapped the content after the table");
                }
            }
        } finally {
            spacer.remove();
            scrollTo(0, initial);
        }
        if (!results.length) throw new Error("Expected at least one scrollable table with a usable header");
        return results;
    });
}
