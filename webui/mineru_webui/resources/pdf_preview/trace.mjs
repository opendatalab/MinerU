// PDF.js 的溯源层只依赖宿主查看器及公开页视图，状态按文档隔离。
export function installTrace({ viewer, eventBus, container, sourceId, messages, updateControls }) {
    let documentId = "";
    let initialized = false;
    const layers = new Map();
    let entries = [];
    let sourcesByPage = new Map();
    let layoutByPage = new Map();
    let layoutBySource = new Map();
    let traceableSources = new Set();
    let mergedEntries = new Map();
    let selectedId = "";
    let selectedSourceKey = "";
    let hoveredBox = null;
    let focusedBox = null;
    let pending = null;
    let requestedPage = null;
    let toolbarPage = null;
    const motion = createMineruPreviewScroll(container);
    // 用户接管后丢弃惰性渲染的旧定位，页面随后加载也不能把视口拉回。
    const cancelNavigation = () => {
        motion.cancel();
        requestedPage = null;
        if (toolbarPage !== null) {
            toolbarPage = null;
            updateControls?.();
        }
        pending = null;
    };
    let showAll = true;
    const abort = new AbortController();
    const options = { signal: abort.signal };
    let connectionFrame = 0;
    // SVG 独立覆盖滚动视口，跨页线段可穿过页面边界，且不会随 PDF 缩放改变笔画粗细。
    const svgNode = (name, attributes = {}) => {
        const node = document.createElementNS("http://www.w3.org/2000/svg", name);
        for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, String(value));
        return node;
    };
    const connections = svgNode("svg", { class: "mineru-merge-layer", "aria-hidden": "true" });
    document.body.append(connections);
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.id = "trace-toggle";
    toggle.textContent = messages.trace_regions;
    toggle.setAttribute("aria-pressed", "true");
    toggle.hidden = true;
    document.getElementById("toolbar").append(toggle);
    const syncToggle = document.createElement("button");
    syncToggle.type = "button";
    syncToggle.id = "page-sync-toggle";
    syncToggle.textContent = messages.trace_page_sync;
    syncToggle.hidden = true;
    document.getElementById("toolbar").append(syncToggle);
    let pageSync = false;
    let pdfDrives = false;
    let pageFrame = 0;
    // 能力随产物重建，用户开关由父页面保存，图片预览不展示翻页控件。
    const setPageSync = (mode) => {
        pageSync = mode === true;
        syncToggle.hidden = typeof mode !== "boolean";
        syncToggle.setAttribute("aria-pressed", String(pageSync));
        pdfDrives = false;
    };
    // 普通调用语句保留当前调用帧，避免 WebKit 在严格模式尾调用中把消息来源归到父窗口。
    const send = (message) => {
        parent.postMessage({ ...message, channel: "mineru-trace", documentId, sourceId }, location.origin);
    };
    // 物理身份包含原始页、顶层块号和完整子路径，跨页合并后仍能精确关联。
    const sourceKey = (source) => JSON.stringify([source.page_idx, source.block_index, source.child_path]);
    // 独立的视觉父框使用自己的来源身份，同框时复用主体标注。
    const layoutRegion = (source) => layoutBySource.get(sourceKey(source));
    // 两侧预览都由共享 RGB 数值构造类型色，浅色类型的深色阶由 CSS 统一计算。
    const themeColor = (region) => {
        const color = region?.color || [0.35, 0.4, 0.45];
        return `rgb(${color.map(value => Math.round(value * 255)).join(" ")})`;
    };
    // 同框父子按现有命中顺序优先取最具体的合并节点，单来源块暂时隐藏已选中的连接。
    const activeMerge = () => {
        const inspected = [hoveredBox, focusedBox].find(box => box?.isConnected);
        if (inspected) return inspected.traceIds.map(id => mergedEntries.get(id)).find(Boolean);
        return mergedEntries.get(selectedId);
    };
    // 读取真实页框而非缓存的命中元素，页面画布被回收后仍能使用已加载的页面尺寸。
    const sourceRect = (source, host) => {
        const pageNumber = source.page_idx + 1;
        const page = viewer.getPageView(pageNumber - 1);
        const bbox = source.bbox;
        if (!page?.pdfPage || !page.div.isConnected || bbox[2] <= bbox[0] || bbox[3] <= bbox[1]) return null;
        const rect = page.div.getBoundingClientRect();
        if (!rect.width || !rect.height) return null;
        return {
            left: rect.left - host.left + bbox[0] * rect.width,
            top: rect.top - host.top + bbox[1] * rect.height,
            right: rect.left - host.left + bbox[2] * rect.width,
            bottom: rect.top - host.top + bbox[3] * rect.height
        };
    };
    // 每段固定使用前块右下角与后块左上角，来源次序直接来自 renderer 的实际合并结果。
    const drawConnections = () => {
        connectionFrame = 0;
        connections.replaceChildren();
        const entry = activeMerge();
        connections.dataset.traceId = entry?.id || "";
        if (!entry) return;
        const bounds = container.getBoundingClientRect();
        const host = { left: bounds.left + container.clientLeft, top: bounds.top + container.clientTop };
        const width = container.clientWidth;
        const height = container.clientHeight;
        Object.assign(connections.style, {
            left: `${host.left}px`, top: `${host.top}px`, width: `${width}px`, height: `${height}px`
        });
        const rects = entry.sources.map(source => sourceRect(source, host));
        for (let index = 1; index < rects.length; index++) {
            const previous = rects[index - 1];
            const current = rects[index];
            if (!previous || !current) continue;
            const x1 = previous.right;
            const y1 = previous.bottom;
            const x2 = current.left;
            const y2 = current.top;
            // 整段在视口外时省略 DOM，跨越视口的线段由 SVG 边界自然裁剪。
            if (Math.max(x1, x2) < 0 || Math.min(x1, x2) > width ||
                Math.max(y1, y2) < 0 || Math.min(y1, y2) > height) continue;
            const group = svgNode("g");
            group.dataset.fromSource = sourceKey(entry.sources[index - 1]);
            group.dataset.toSource = sourceKey(entry.sources[index]);
            group.style.setProperty("--trace-color", themeColor(layoutRegion(entry.sources[index - 1])));
            group.append(
                svgNode("line", { x1, y1, x2, y2 }),
                svgNode("circle", { cx: x1, cy: y1, r: 2.5 }),
                svgNode("circle", { cx: x2, cy: y2, r: 2.5 })
            );
            connections.append(group);
            const x = (x1 + x2) / 2;
            const y = (y1 + y2) / 2;
            const label = svgNode("text", { x, y, "text-anchor": "middle", "dominant-baseline": "central" });
            label.textContent = messages.trace_merged;
            group.append(label);
            const labelWidth = label.getComputedTextLength() + 8;
            // 短线保留端点和无障碍说明，标签只在能完整容纳的中点显示。
            if (Math.hypot(x2 - x1, y2 - y1) < labelWidth + 12 ||
                x - labelWidth / 2 < 0 || x + labelWidth / 2 > width || y < 9 || y > height - 9) {
                label.remove();
                continue;
            }
            group.insertBefore(svgNode("rect", {
                x: x - labelWidth / 2, y: y - 9, width: labelWidth, height: 18, rx: 3
            }), label);
        }
    };
    // 一帧内的悬停、滚动、缩放和 PDF.js 重绘共用一次几何测量。
    const scheduleConnections = () => {
        if (!connectionFrame) connectionFrame = requestAnimationFrame(drawConnections);
    };
    // 失效立即清空旧文档的连接，并撤销尚未执行的绘制。
    const clearConnections = () => {
        cancelAnimationFrame(connectionFrame);
        connectionFrame = 0;
        connections.replaceChildren();
        connections.dataset.traceId = "";
    };
    // 两种浮层统一使用显示方向下的归一化坐标。
    const placeRegion = (node, bbox) => {
        node.style.left = `${bbox[0] * 100}%`;
        node.style.top = `${bbox[1] * 100}%`;
        node.style.width = `${(bbox[2] - bbox[0]) * 100}%`;
        node.style.height = `${(bbox[3] - bbox[1]) * 100}%`;
    };
    // 初始化时按页建索引，翻页和重绘只扫描当前页的来源与布局。
    const indexRegions = (regions) => {
        sourcesByPage = new Map();
        layoutByPage = new Map();
        layoutBySource = new Map();
        traceableSources = new Set();
        mergedEntries = new Map();
        for (const entry of entries) {
            const seen = new Set();
            // 按首次出现的位置保留物理区域，父子共框及重复来源只参与一次连接。
            const sources = entry.sources.filter(source => {
                const key = JSON.stringify([source.page_idx, source.bbox]);
                if (seen.has(key)) return false;
                seen.add(key);
                return true;
            });
            if (sources.length > 1) mergedEntries.set(entry.id, { ...entry, sources });
            for (const source of entry.sources) {
                if (!sourcesByPage.has(source.page_idx)) sourcesByPage.set(source.page_idx, []);
                sourcesByPage.get(source.page_idx).push({ entry, bbox: source.bbox, source });
                traceableSources.add(sourceKey(source));
            }
        }
        for (const region of regions) {
            layoutBySource.set(sourceKey(region), region);
            // 同框时复用主体，已有独立父框时不能覆盖它的来源身份。
            if (region.type.endsWith("_body") && region.child_path.length === 1) {
                const parentKey = sourceKey({ ...region, child_path: [] });
                if (!layoutBySource.has(parentKey)) layoutBySource.set(parentKey, region);
            }
            if (!layoutByPage.has(region.page_idx)) layoutByPage.set(region.page_idx, []);
            layoutByPage.get(region.page_idx).push(region);
        }
    };
    // 默认仅排列紧凑序号，当前交互来源的完整标签优先贴着所属框显示。
    const positionLabels = ({ layout, annotations }) => {
        const width = layout.clientWidth;
        const height = layout.clientHeight;
        if (!width || !height) return;
        const occupied = [];
        const ordered = [...annotations].sort((a, b) => Number(b.expanded) - Number(a.expanded));
        const active = ordered[0]?.expanded ? ordered[0].region : null;
        for (const item of ordered) {
            const { label, region, expanded } = item;
            label.textContent = expanded ? item.fullLabel : item.shortLabel;
            // 外框与主体共用一个序号，平时标在主体上，展开外框时只保留整组标签。
            const activeBody = active?.visual_parent && region.block_index === active.block_index && region.type.endsWith("_body");
            const duplicate = !expanded && (region.visual_parent || activeBody);
            label.style.display = duplicate ? "none" : "";
            if (duplicate) continue;
            label.style.maxWidth = `${width}px`;
            const labelHeight = label.offsetHeight;
            const labelWidth = label.offsetWidth;
            let left = Math.max(0, Math.min(region.bbox[0] * width, width - labelWidth));
            const top = Math.max(0, region.bbox[1] * height - labelHeight - 1);
            // 只比较同一行附近的标签，沿框的上沿寻找空位。
            const nearby = occupied.filter((rect) => top < rect.bottom && top + labelHeight > rect.top);
            if (nearby.some((rect) => left < rect.right && left + labelWidth > rect.left)) {
                for (const rect of nearby.sort((a, b) => a.left - b.left)) {
                    if (left < rect.right && left + labelWidth > rect.left) left = rect.right + 2;
                }
                left = Math.max(0, Math.min(left, width - labelWidth));
            }
            label.style.left = `${left - region.bbox[0] * width}px`;
            label.style.top = `${top - region.bbox[1] * height}px`;
            occupied.push({ left, right: left + labelWidth + 2, top, bottom: top + labelHeight });
        }
    };
    // 清除已挂载区域，同时保留 PDF.js 自己管理的画布及批注。
    const clearLayers = () => {
        for (const { hit, layout } of layers.values()) {
            hit.remove();
            layout.remove();
        }
        layers.clear();
        clearConnections();
    };
    // 重绘时从文档状态恢复选中样式，避免依赖已销毁的 DOM 引用。
    const updateSelection = () => {
        const inspected = [hoveredBox, focusedBox].find(box => box?.isConnected);
        const inspectedKey = inspected?.dataset.sourceKey || "";
        const expandedKey = inspectedKey || selectedSourceKey;
        const selectedSources = entries.find(entry => entry.id === selectedId)?.sources || [];
        const selectedKeys = new Set(selectedSources.map(source => sourceKey(layoutRegion(source) || source)));
        for (const layer of layers.values()) {
            layer.layout.classList.toggle("show-all", showAll);
            for (const box of layer.hit.children) {
                const selected = box.traceIds.includes(selectedId);
                box.classList.toggle("selected", selected);
                if (!box.source) continue;
                // 同框父子使用当前选中来源的类型色，鼠标命中仍由具体子块负责。
                const source = selected && selectedSources.find(item => item.page_idx === box.source.page_idx
                    && item.bbox.every((value, index) => value === box.source.bbox[index]));
                box.style.setProperty("--trace-color", themeColor(layoutRegion(source || box.source)));
            }
            let labelsChanged = false;
            for (const item of layer.annotations) {
                const key = item.node.dataset.sourceKey;
                const expanded = key === expandedKey;
                labelsChanged ||= expanded !== item.expanded;
                item.expanded = expanded;
                item.node.classList.toggle("selected", selectedKeys.has(key));
                item.node.classList.toggle("hovered", key === inspectedKey);
                item.node.classList.toggle("expanded", expanded);
            }
            if (labelsChanged) positionLabels(layer);
        }
        scheduleConnections();
    };
    // 可跳转块和辅助块共用悬停、键盘检查入口，已销毁元素的状态自动失效。
    const inspectOnFocus = (node) => {
        // 键盘定位或重绘后，指针仍可能停在原框内。首次移动恢复检查，其余移动跳过排版。
        for (const name of ["pointerenter", "pointermove"]) {
            node.addEventListener(name, () => {
                if (hoveredBox === node) return;
                hoveredBox = node;
                updateSelection();
            });
        }
        node.addEventListener("pointerleave", () => {
            if (hoveredBox === node) hoveredBox = null;
            updateSelection();
        });
        node.addEventListener("focus", () => {
            focusedBox = node;
            updateSelection();
        });
        node.addEventListener("blur", () => {
            if (focusedBox === node) focusedBox = null;
            updateSelection();
        });
    };
    // 直接从页框与归一化来源计算终点，远处的页无需先跳到页首再等待命中层。
    const finishNavigation = () => {
        if (!pending) return false;
        const { pageIdx, bbox } = pending;
        const page = viewer.getPageView(pageIdx);
        const rect = page?.div.getBoundingClientRect();
        if (!rect?.width || !rect.height) return false;
        const host = container.getBoundingClientRect();
        let top = container.scrollTop + rect.top - host.top - container.clientTop;
        let left = container.scrollLeft;
        if (bbox) {
            const width = (bbox[2] - bbox[0]) * rect.width;
            const height = (bbox[3] - bbox[1]) * rect.height;
            top += bbox[1] * rect.height - Math.max(16, (container.clientHeight - Math.min(height, container.clientHeight - 32)) / 2);
            left += rect.left - host.left - container.clientLeft + bbox[0] * rect.width
                - Math.max(16, (container.clientWidth - Math.min(width, container.clientWidth - 32)) / 2);
        }
        if (page.pdfPage) pending = null;
        motion.move(top, left, () => {
            requestedPage = null;
            toolbarPage = null;
            // 多个短页完全可见时，PDF.js 可能保留旧页号，显式翻页仍需选中目标页。
            viewer.update();
            if (viewer.currentPageNumber !== pageIdx + 1) {
                viewer.currentPageNumber = pageIdx + 1;
                // 页码 setter 会滚到页首，溯源时在同一帧恢复已经对齐的块坐标。
                if (bbox) container.scrollTo({ top, left, behavior: "instant" });
            }
            updateControls?.();
        });
        return true;
    };
    // 连续模式立即使用页占位尺寸，单页模式由 PDF.js 先挂载目标页。
    const navigate = (pageIdx, bbox = null) => {
        requestedPage = pageIdx + 1;
        pending = { pageIdx, bbox };
        if (!finishNavigation()) {
            viewer.scrollPageIntoView({ pageNumber: pageIdx + 1 });
            finishNavigation();
        }
    };
    // 同框父子优先具体节点，剩余重叠按面积从小到大排列命中层级。
    const mount = (pageNumber) => {
        const page = viewer.getPageView(pageNumber - 1);
        if (!page?.div.querySelector("canvas")) return;
        for (const [number, layer] of layers) if (!layer.hit.isConnected) layers.delete(number);
        const old = layers.get(pageNumber);
        if (old) {
            old.hit.remove();
            old.layout.remove();
        }
        const pageIdx = pageNumber - 1;
        const candidates = [...(sourcesByPage.get(pageIdx) || [])];
        candidates.sort((a, b) => b.entry.depth - a.entry.depth);
        const unique = new Map();
        for (const item of candidates) {
            const key = item.bbox.join(",");
            if (!unique.has(key)) unique.set(key, { ...item, ids: [] });
            unique.get(key).ids.push(item.entry.id);
        }
        const regions = [...unique.values()];
        regions.sort(
            (a, b) => (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1]) - (a.bbox[2] - a.bbox[0]) * (a.bbox[3] - a.bbox[1])
        );
        const layer = document.createElement("div");
        layer.className = "mineru-trace-layer";
        const layout = document.createElement("div");
        layout.className = "mineru-layout-layer";
        layout.setAttribute("aria-hidden", "true");
        const annotations = [];
        const labelsBySource = new Map();
        for (const region of layoutByPage.get(pageIdx) || []) {
            const node = document.createElement("div");
            node.className = "mineru-layout-region";
            node.dataset.blockType = region.type;
            node.dataset.blockIndex = String(region.index ?? "");
            node.dataset.sourceKey = sourceKey(region);
            if (region.visual_parent) node.dataset.visualParent = "";
            node.style.setProperty("--trace-color", themeColor(region));
            placeRegion(node, region.bbox);
            // 阅读序号统一转换为一基显示，缺失块号的子块使用同样的一基层级路径。
            const shortLabel = region.index == null
                ? `${region.block_index + 1}/${region.child_path.map(index => index + 1).join(".")}`
                : String(region.index + 1);
            const fullLabel = `${region.type} · ${shortLabel}`;
            labelsBySource.set(sourceKey(region), fullLabel);
            const label = document.createElement("span");
            label.className = "mineru-layout-label";
            label.textContent = shortLabel;
            node.append(label);
            layout.append(node);
            annotations.push({
                node, label, region, shortLabel, fullLabel, expanded: false
            });
            // 正文过滤掉的区域仍可检查完整标签，使用描述元素表达其只读性质。
            if (!traceableSources.has(sourceKey(region))) {
                const inspector = document.createElement("div");
                inspector.className = "mineru-layout-inspector";
                inspector.dataset.sourceKey = sourceKey(region);
                inspector.traceIds = [];
                inspector.tabIndex = 0;
                inspector.setAttribute("role", "img");
                inspector.setAttribute("aria-label", `${messages.trace_source} ${pageIdx + 1} · ${fullLabel}`);
                placeRegion(inspector, region.bbox);
                inspectOnFocus(inspector);
                layer.append(inspector);
            }
        }
        for (const { entry, bbox, ids, source } of regions) {
            const box = document.createElement("button");
            box.type = "button";
            box.dataset.traceId = entry.id;
            box.source = source;
            const region = layoutRegion(source);
            box.dataset.sourceKey = sourceKey(region || source);
            // 外框只接收留白处的点击，其他块即使面积更大也优先命中。
            if (region?.visual_parent) box.dataset.visualParent = "";
            box.style.setProperty("--trace-color", themeColor(region));
            box.traceIds = ids;
            const description = [messages.trace_source, pageIdx + 1, labelsBySource.get(sourceKey(source))]
                .filter(Boolean).join(" · ");
            box.setAttribute("aria-label", description);
            const merged = ids.map(id => mergedEntries.get(id)).find(Boolean);
            if (merged) box.setAttribute("aria-description", messages.trace_merged_description.replace("{count}", merged.sources.length));
            placeRegion(box, bbox);
            box.addEventListener("click", () => send({ type: "select", id: entry.id, pageIdx, sourceKey: sourceKey(source) }));
            inspectOnFocus(box);
            layer.append(box);
        }
        page.div.append(layer, layout);
        const mounted = { hit: layer, layout, annotations };
        layers.set(pageNumber, mounted);
        updateSelection();
        positionLabels(mounted);
        finishNavigation();
    };
    // 仅接受当前宿主、当前产物的结构化消息。
    window.addEventListener(
        "message",
        (event) => {
            const data = event.data;
            if (
                event.source !== parent ||
                event.origin !== location.origin ||
                data?.channel !== "mineru-trace" ||
                data.sourceId !== sourceId
            )
                return;
            if (data.type === "bind") {
                if (documentId === data.documentId) return;
                documentId = data.documentId;
                initialized = false;
            } else if (data.documentId !== documentId) return;
            if (data.type === "clear" || data.type === "bind") {
                cancelNavigation();
                setPageSync(null);
                cancelAnimationFrame(pageFrame);
                pageFrame = 0;
                entries = [];
                selectedId = "";
                selectedSourceKey = "";
                hoveredBox = null;
                focusedBox = null;
                indexRegions([]);
                clearLayers();
                toggle.hidden = true;
            } else if (data.type === "init") {
                if (!documentId || !Array.isArray(data.entries)) return;
                setPageSync(data.pageSync);
                entries = data.entries.filter(
                    (entry) =>
                        typeof entry.id === "string" &&
                        Array.isArray(entry.sources) &&
                        entry.sources.every(
                            (source) =>
                                Number.isInteger(source.page_idx) &&
                                Array.isArray(source.bbox) &&
                                source.bbox.length === 4 &&
                                source.bbox.every((value) => Number.isFinite(value) && value >= 0 && value <= 1)
                        )
                );
                const layoutRegions = Array.isArray(data.layoutRegions) ? data.layoutRegions.filter((region) =>
                    Number.isInteger(region.page_idx) && Number.isInteger(region.block_index) &&
                    Array.isArray(region.child_path) && region.child_path.every((value) => Number.isInteger(value) && value >= 0) &&
                    typeof region.type === "string" && (region.index === null || Number.isInteger(region.index)) &&
                    Array.isArray(region.bbox) && region.bbox.length === 4 &&
                    region.bbox.every((value) => Number.isFinite(value) && value >= 0 && value <= 1) &&
                    Array.isArray(region.color) && region.color.length === 3 &&
                    region.color.every((value) => Number.isFinite(value) && value >= 0 && value <= 1)
                ) : [];
                indexRegions(layoutRegions);
                clearLayers();
                hoveredBox = null;
                focusedBox = null;
                toggle.hidden = !layoutRegions.length && !entries.length;
                for (const page of viewer.getCachedPageViews()) mount(page.id);
                scheduleConnections();
                if (!initialized) {
                    initialized = true;
                    const pageNumber = data.initialPageIdx + 1;
                    if (Number.isInteger(data.initialPageIdx) && pageNumber >= 1 && pageNumber <= viewer.pagesCount) {
                        viewer.scrollPageIntoView({ pageNumber });
                    }
                }
            } else if (data.type === "page-sync-mode") {
                // 本地开关已立即生效，迟到的同值回执不能取消用户随后发起的跳转。
                if (data.pageSync !== pageSync) {
                    cancelNavigation();
                    setPageSync(data.pageSync);
                }
            } else if (data.type === "html-page" && pageSync && Array.isArray(data.pages)) {
                const pageNumber = data.pages[0] + 1;
                if (!Number.isInteger(pageNumber) || pageNumber < 1 || pageNumber > viewer.pagesCount) return;
                pdfDrives = false;
                if (!data.pages.includes((requestedPage ?? viewer.currentPageNumber) - 1)) {
                    cancelNavigation();
                    if (!data.pages.includes(viewer.currentPageNumber - 1)) navigate(pageNumber - 1);
                }
            } else if (data.type === "select" && entries.some((entry) => entry.id === data.id)) {
                pdfDrives = false;
                cancelNavigation();
                selectedId = data.id;
                const entry = entries.find(item => item.id === data.id);
                const source = entry.sources.find(item => sourceKey(item) === data.sourceKey)
                    || entry.sources.find(item => item.page_idx === data.pageIdx) || entry.sources[0];
                selectedSourceKey = source ? sourceKey(layoutRegion(source) || source) : "";
                hoveredBox = null;
                focusedBox = null;
                updateSelection();
                if (data.scroll && source && source.page_idx >= 0 && source.page_idx < viewer.pagesCount) {
                    navigate(source.page_idx, source.bbox);
                }
            }
        },
        options
    );
    toggle.addEventListener(
        "click",
        () => {
            showAll = !showAll;
            toggle.setAttribute("aria-pressed", String(showAll));
            updateSelection();
        },
        options
    );
    syncToggle.addEventListener("click", () => {
        cancelNavigation();
        setPageSync(!pageSync);
        send({ type: "toggle-page-sync", enabled: pageSync });
    }, options);
    // 同一帧连续翻页只发布最终工具栏页码；HTML 驱动的 PDF.js 延迟更新也不会回传。
    const pageChanged = () => {
        if (!pageSync || !pdfDrives || pageFrame) return;
        pageFrame = requestAnimationFrame(() => {
            pageFrame = 0;
            if (pageSync && pdfDrives) send({ type: "pdf-page", pageIdx: viewer.currentPageNumber - 1 });
        });
    };
    // 仅用户在 PDF 阅读区或翻页控件的操作接管联动；缩放、重排和被动定位不会反推正文。
    const takePageControl = (event) => {
        if (event.type === "wheel" && (event.ctrlKey || event.metaKey)) return;
        if (event.target.closest?.("#viewer-container")) {
            const interrupted = requestedPage !== null;
            cancelNavigation();
            pdfDrives = true;
            // 动画途中经过的页未上报，停在同一页也要让正文跟到实际位置。
            if (interrupted) pageChanged();
        }
    };
    for (const name of ["wheel", "pointerdown", "touchstart", "keydown", "click", "change"]) {
        window.addEventListener(name, takePageControl, { ...options, capture: true, passive: true });
    }
    // 缩放后 PDF.js 会重新评估可见页，等下一次主动阅读再同步。
    const pauseForScale = () => {
        cancelNavigation();
        pdfDrives = false;
        scheduleConnections();
    };
    eventBus.on("pagechanging", pageChanged);
    eventBus.on("scalechanging", pauseForScale);
    // 查看器事件在缩放和缓存重建后重新挂载区域。
    const onRendered = (event) => {
        if (!event.error) mount(event.pageNumber);
    };
    eventBus.on("pagerendered", onRendered);
    const connectionEvents = ["updateviewarea", "pagesloaded"];
    for (const name of connectionEvents) eventBus.on(name, scheduleConnections);
    container.addEventListener("scroll", scheduleConnections, { ...options, passive: true });
    const connectionObserver = new ResizeObserver(scheduleConnections);
    connectionObserver.observe(container);
    send({ type: "ready" });
    // 工具栏显式翻页时两栏同时起步；中途经过的页只更新 PDF.js 视图。
    const goToPage = number => {
        if (toolbarPage === number) return;
        if (!initialized) {
            viewer.currentPageNumber = number;
            return;
        }
        pdfDrives = false;
        cancelNavigation();
        toolbarPage = number;
        navigate(number - 1);
        if (pageSync) send({ type: "pdf-page", pageIdx: number - 1 });
    };
    // 卸载时释放本次文档拥有的监听器、动画和浮层。
    const dispose = () => {
        abort.abort();
        cancelNavigation();
        cancelAnimationFrame(pageFrame);
        eventBus.off("pagechanging", pageChanged);
        eventBus.off("scalechanging", pauseForScale);
        eventBus.off("pagerendered", onRendered);
        for (const name of connectionEvents) eventBus.off(name, scheduleConnections);
        connectionObserver.disconnect();
        clearLayers();
        connections.remove();
        toggle.remove();
        syncToggle.remove();
    };
    return {
        goToPage, dispose,
        // 连点上一页/下一页时从上次请求的页码继续，手动滚动时采用 PDF.js 当前页。
        get pageNumber() { return toolbarPage ?? viewer.currentPageNumber; }
    };
}
