// 用 playwright-cli run-code --filename 执行，先在 WebUI 转换含多行 thead 或普通首行的长表文档。
async (page) => {
    const iframe = page.locator("iframe.mineru-rendered-html-frame");
    await iframe.scrollIntoViewIfNeeded();
    const frame = await (await iframe.elementHandle()).contentFrame();
    const tables = await frame.locator(".docvortex-document table:not(table table)").elementHandles();
    const results = [];
    for (const table of tables) {
        // 让表格中段经过阅读区顶部，保持由正文承担纵向滚动。
        const long = await table.evaluate(node => {
            const rect = node.getBoundingClientRect();
            if (rect.height <= innerHeight) return false;
            scrollBy(0, rect.top + rect.height / 3);
            return true;
        });
        if (!long) continue;
        // 等待原始表头贴住工具栏或视口顶部，同时确认数据行已滚过。
        await frame.waitForFunction(node => {
            const top = document.querySelector(".mineru-outline-toolbar")?.getBoundingClientRect().bottom || 0;
            const header = node.tHead || node.rows[0];
            return node.getBoundingClientRect().top < 0 && Math.abs(header.getBoundingClientRect().top - top) < 1;
        }, table);
        // 横向滚动不应改变表头和数据列之间的相对位置。
        const result = await table.evaluate(node => {
            node.scrollLeft = 0;
            const first = node.rows[0].cells[0];
            const start = first.getBoundingClientRect().left;
            node.scrollLeft = 160;
            const left = first.getBoundingClientRect().left;
            const body = node.rows[node.tHead?.rows.length || 1].cells[0];
            const expected = Math.min(160, node.scrollWidth - node.clientWidth);
            if (Math.abs(left - body.getBoundingClientRect().left) > 1 || Math.abs(start - left - expected) > 1) {
                throw new Error("Frozen header no longer follows the columns");
            }
            const result = { rows: node.rows.length, header: node.tHead ? "thead" : "tr", scrollLeft: node.scrollLeft };
            node.scrollLeft = 0;
            scrollBy(0, node.getBoundingClientRect().bottom);
            return result;
        });
        // 表尾有后续正文时，旧表头必须完整退出。
        await frame.waitForFunction(node => {
            const header = node.tHead || node.rows[0];
            return header.getBoundingClientRect().bottom <= node.getBoundingClientRect().bottom + 1;
        }, table);
        results.push(result);
    }
    if (!results.length) throw new Error("Expected at least one long table");
    return results;
}
