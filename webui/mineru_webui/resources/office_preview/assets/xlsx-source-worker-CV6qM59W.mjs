//#endregion
//#region packages/core/src/worker/resource-policy.ts
var e = Object.freeze({
	maxArchiveEntryBytes: 134217728,
	maxTotalInflatedBytes: 268435456,
	maxArchiveEntries: 4096,
	internalLimitScale: 1
});
function t(t) {
	if (t === void 0) return e.internalLimitScale;
	if (!Number.isSafeInteger(t) || t < 1 || t > 1024) throw RangeError("resourceLimits.internalLimitScale must be a safe integer between 1 and 1024");
	return t;
}
//#endregion
//#region packages/core/src/internal/abort.ts
function n(e) {
	let t = Error(e);
	return t.name = "AbortError", t;
}
function r(e, t) {
	if (e?.aborted) throw n(t);
}
//#endregion
//#region packages/core/src/source/model-source.ts
var i = "model source load was aborted", a = "ooxml-model-source-module/v2", o = new Set([
	"docx",
	"xlsx",
	"pptx"
]), s = new Set([
	"http:",
	"https:",
	"file:",
	"blob:"
]), c = [
	"protocol",
	"target",
	"moduleUrl",
	"config"
], l = 8192, u = 32, d = 8192, f = 16, p = /^[A-Za-z][A-Za-z0-9_]{0,63}$/;
function m(e) {
	if (!(e instanceof Uint8Array)) throw TypeError("model source archive must return Uint8Array bytes");
	let t = new Uint8Array(e.byteLength);
	return t.set(e), t.buffer;
}
function h(e, t) {
	if (typeof e != "object" || !e || Array.isArray(e)) throw TypeError("model source module descriptor must be an object");
	let n = Reflect.ownKeys(e);
	if (n.length !== c.length || c.some((e) => !n.includes(e))) throw TypeError("model source module descriptor has unknown or missing fields");
	let r = Object.getOwnPropertyDescriptors(e);
	if (c.some((e) => !r[e]?.enumerable || !("value" in r[e]))) throw TypeError("model source module descriptor fields must be data properties");
	let i = r.protocol.value, u = r.target.value, d = r.moduleUrl.value;
	if (i !== "ooxml-model-source-module/v2") throw TypeError("unsupported model source module protocol");
	if (typeof u != "string" || !o.has(u)) throw TypeError("unsupported model source target");
	if (t !== void 0 && u !== t) throw TypeError(`a ${u} model source module cannot load ${t} input`);
	if (typeof d != "string" || d.length === 0 || d.length > l || d.trim() !== d) throw TypeError("model source moduleUrl must be a nonempty absolute URL");
	let f;
	try {
		f = new URL(d);
	} catch {
		throw TypeError("model source moduleUrl must be a nonempty absolute URL");
	}
	if (!s.has(f.protocol)) throw TypeError("model source moduleUrl protocol is unsupported");
	return Object.freeze({
		protocol: a,
		target: u,
		moduleUrl: d,
		config: g(r.config.value)
	});
}
function g(e) {
	if (!w(e)) throw TypeError("model source config must be a plain object");
	let t = Reflect.ownKeys(e);
	if (t.length > u) throw RangeError(`model source config accepts at most ${u} entries`);
	let n = {};
	for (let r of t) {
		if (typeof r != "string" || !p.test(r)) throw TypeError("model source config keys must be short identifiers");
		let t = Object.getOwnPropertyDescriptor(e, r);
		if (!t?.enumerable || !("value" in t)) throw TypeError("model source config entries must be data properties");
		let i = t.value;
		if (typeof i == "string") {
			if (i.length > d) throw RangeError("model source config string is too long");
		} else if (typeof i == "number") {
			if (!Number.isFinite(i)) throw TypeError("model source config numbers must be finite");
		} else if (typeof i != "boolean" && i !== null) throw TypeError("model source config values must be strings, numbers, booleans or null");
		n[r] = i;
	}
	return Object.freeze(n);
}
async function _(e, t, n, a, o = [], s) {
	let c = h(e);
	r(a, i);
	let l = await import(
		/* @vite-ignore */
		c.moduleUrl
), u = typeof l == "object" && l ? l.openModelSource : void 0;
	if (typeof u != "function") throw TypeError("model source module must export openModelSource()");
	r(a, i);
	let d = await u(t, c.config, a, o, s === void 0 ? void 0 : ee(s));
	if (typeof d != "object" || !d) throw TypeError("openModelSource() must return an object");
	let f = d, p = f.close;
	if (typeof p != "function") throw TypeError("an opened model source must provide close()");
	let m = !1, g = () => {
		m || (m = !0, p.call(d));
	};
	try {
		let e = n(f.archive), t = b(f.viewDefaults);
		return r(a, i), Object.freeze({
			archive: e,
			viewDefaults: t,
			close: g
		});
	} catch (e) {
		try {
			g();
		} catch {}
		throw e;
	}
}
function v(e, t) {
	if (t && e === null) return null;
	if (typeof e != "number" || !Number.isSafeInteger(e) || e < 0) throw TypeError("model source context limits must be non-negative safe integers");
	return e;
}
function y(e) {
	let t = typeof e == "object" && e ? e : {};
	return Object.freeze({
		maxRows: v(t.maxRows, !1),
		maxCells: v(t.maxCells, !1),
		maxOwnedUtf8Bytes: v(t.maxOwnedUtf8Bytes, !1),
		maxJsonBytes: v(t.maxJsonBytes, !1)
	});
}
function ee(e) {
	let n = e.resourcePolicy, r = Object.freeze({
		maxArchiveEntryBytes: v(n?.maxArchiveEntryBytes, !0),
		maxTotalInflatedBytes: v(n?.maxTotalInflatedBytes, !0),
		maxArchiveEntries: v(n?.maxArchiveEntries, !0),
		internalLimitScale: t(n?.internalLimitScale)
	}), i = e.worksheetPolicy;
	return Object.freeze(i === void 0 ? { resourcePolicy: r } : {
		resourcePolicy: r,
		worksheetPolicy: Object.freeze({
			worksheet: y(i.worksheet),
			cache: y(i.cache),
			maxCoordinateIndexEntries: v(i.maxCoordinateIndexEntries, !1)
		})
	});
}
function b(e) {
	if (e === void 0) return Object.freeze({});
	if (!w(e)) throw TypeError("model source viewDefaults must be a plain object");
	let t = Reflect.ownKeys(e);
	if (t.length > f) throw RangeError("model source viewDefaults has too many entries");
	let n = {};
	for (let r of t) {
		let t = typeof r == "string" ? Object.getOwnPropertyDescriptor(e, r) : void 0;
		if (typeof r != "string" || !p.test(r) || !t?.enumerable || !("value" in t) || typeof t.value != "boolean") throw TypeError("model source viewDefaults entries must be boolean data properties");
		n[r] = t.value;
	}
	return Object.freeze(n);
}
function x(e, t, n) {
	if (typeof e != "object" && typeof e != "function" || e === null) throw TypeError(`${t} model source archive must be an object`);
	for (let r of n) if (typeof e[r] != "function") throw TypeError(`${t} model source archive must implement ${r}()`);
}
function S(e, t) {
	return (typeof e == "object" || typeof e == "function") && e !== null && typeof e[t] == "function";
}
function C(e) {
	return /* @__PURE__ */ Error(`${e} is unsupported for this source`);
}
function w(e) {
	if (typeof e != "object" || !e || Array.isArray(e)) return !1;
	let t = Object.getPrototypeOf(e);
	return t === Object.prototype || t === null;
}
//#endregion
//#region packages/core/src/errors/ooxml-error.ts
var T = class e extends Error {
	code = "ooxml-resource-limit";
	details;
	constructor(t, n) {
		super(t), this.name = "OoxmlResourceLimitError";
		let r = n.violation, i = Object.freeze({
			format: r.format,
			operation: r.operation,
			resource: r.resource,
			metric: r.metric,
			...r.part === void 0 ? {} : { part: r.part },
			limit: r.limit,
			observed: r.observed,
			configurable: r.configurable,
			scalable: r.scalable,
			usage: Object.freeze({
				archiveEntryCount: r.usage.archiveEntryCount,
				declaredInflatedBytes: r.usage.declaredInflatedBytes,
				...r.usage.largestInflatedEntryBytes === void 0 ? {} : { largestInflatedEntryBytes: r.usage.largestInflatedEntryBytes },
				distinctInflatedBytes: r.usage.distinctInflatedBytes,
				operationInflatedBytes: r.usage.operationInflatedBytes
			})
		});
		this.details = Object.freeze({
			stage: n.stage,
			violation: i
		}), Object.setPrototypeOf(this, e.prototype);
	}
}, E = "OOXML_RESOURCE_LIMIT:", te = 128, D = 256, O = 4096;
function k(e) {
	return typeof e == "number" && Number.isSafeInteger(e) && e >= 0;
}
function A(e) {
	if (!e || typeof e != "object" || Array.isArray(e)) return !1;
	let t = e;
	return k(t.archiveEntryCount) && k(t.declaredInflatedBytes) && (t.largestInflatedEntryBytes === void 0 || k(t.largestInflatedEntryBytes)) && k(t.distinctInflatedBytes) && k(t.operationInflatedBytes);
}
function j(e) {
	return e === "docx" || e === "xlsx" || e === "pptx";
}
function M(e) {
	return e === "container" || e === "decompression" || e === "parsing" || e === "serialization" || e === "layout" || e === "rendering" || e === "worker";
}
function N(e, t) {
	return typeof e == "string" && e.length > 0 && e.length <= t && !/[\u0000-\u001f\u007f]/u.test(e);
}
function P(e) {
	return N(e, te) && /^[a-z0-9][a-z0-9-]*$/u.test(e);
}
function F(e) {
	return !N(e, O) || e.startsWith("/") || e.startsWith("\\") || e.includes("\\") || e.includes("?") || e.includes("#") || e.includes("://") || /^[a-z]:/iu.test(e) ? !1 : e.split("/").every((e) => e !== "" && e !== "." && e !== "..");
}
var I = new Map([
	["archive-entry:declared-inflated-bytes", {
		stage: "container",
		part: "required"
	}],
	["archive-entry:actual-inflated-bytes", {
		stage: "decompression",
		part: "required"
	}],
	["archive:entry-count", {
		stage: "container",
		part: "forbidden"
	}],
	["archive:central-directory-bytes", {
		stage: "container",
		part: "forbidden",
		configurable: !1
	}],
	["archive:distinct-inflated-bytes", {
		stage: "decompression",
		part: "required"
	}],
	["xml-event:bytes", {
		stage: "parsing",
		part: "optional",
		configurable: !1
	}],
	["xml-context:bytes", {
		stage: "parsing",
		part: "optional",
		configurable: !1
	}],
	["image-effect:work", {
		stage: "parsing",
		part: "forbidden",
		configurable: !1
	}],
	["chartex-allocation:elements", {
		stage: "parsing",
		part: "forbidden",
		configurable: !1
	}],
	["chartex-allocation:bytes", {
		stage: "parsing",
		part: "forbidden",
		configurable: !1
	}],
	["chart-cache:points", {
		stage: "parsing",
		part: "forbidden",
		configurable: !1
	}],
	["numbering-marker:bytes", {
		stage: "parsing",
		part: "forbidden",
		configurable: !1
	}],
	["chart-style-formats:entries", {
		stage: "parsing",
		part: "required",
		configurable: !1
	}],
	["chart-custom-number-formats:entries", {
		stage: "parsing",
		part: "required",
		configurable: !1
	}],
	["chart-number-format-bytes:bytes", {
		stage: "parsing",
		part: "required",
		configurable: !1
	}],
	["xml-tree:depth", {
		stage: "parsing",
		part: "optional",
		configurable: !1,
		scalable: !1
	}],
	["worksheet-row:projected-bytes", {
		stage: "parsing",
		part: "optional",
		configurable: !1
	}],
	["worksheet-shell:projected-bytes", {
		stage: "parsing",
		part: "optional",
		configurable: !1
	}],
	["theme-style-reparse:bytes", {
		stage: "parsing",
		part: "forbidden",
		configurable: !1
	}],
	["style-inheritance:depth", {
		stage: "parsing",
		part: "required",
		configurable: !1,
		scalable: !1
	}],
	["complex-field:depth", {
		stage: "parsing",
		part: "forbidden",
		configurable: !1,
		scalable: !1
	}]
]), L = new Set([...I.keys()].map((e) => e.slice(0, e.indexOf(":")))), R = new Set([...I.keys()].map((e) => e.slice(e.indexOf(":") + 1)));
function z(e) {
	if (!e || typeof e != "object" || Array.isArray(e)) return !1;
	let t = e;
	return !j(t.format) || !N(t.operation, D) || !P(t.resource) || !P(t.metric) || !k(t.limit) || !k(t.observed) || typeof t.configurable != "boolean" || typeof t.scalable != "boolean" || t.configurable && t.scalable || !A(t.usage) ? !1 : !("part" in t) || F(t.part);
}
function B(e) {
	if (!e || typeof e != "object" || Array.isArray(e)) return !1;
	let t = e;
	if (!M(t.stage) || !z(t.violation)) return !1;
	let n = t.violation, r = I.get(`${n.resource}:${n.metric}`);
	return r ? t.stage !== r.stage || r.configurable === !1 && n.configurable !== !1 || r.scalable !== void 0 && n.scalable !== r.scalable ? !1 : r.part === "required" ? n.part !== void 0 : r.part === "forbidden" ? n.part === void 0 : !0 : !(L.has(n.resource) && R.has(n.metric));
}
function V(e) {
	let t = e.violation;
	return `OOXML resource limit exceeded${t.part ? ` for ${t.part}` : ""} (${t.resource}, ${e.stage}): ${t.metric} ${t.observed} > ${t.limit}`;
}
function ne(e) {
	let t = e instanceof Error ? e.message : String(e);
	if (!t.startsWith(E)) return;
	let n;
	try {
		n = JSON.parse(t.slice(21));
	} catch {
		return;
	}
	if (!n || typeof n != "object") return;
	let r = n;
	if (!(r.code !== "ooxml-resource-limit" || !B(r.details))) return new T(V(r.details), r.details);
}
function H(e) {
	try {
		return e();
	} catch (e) {
		throw e instanceof T || typeof e != "string" && !(e instanceof Error) ? e : ne(e) ?? e;
	}
}
//#endregion
//#region packages/core/src/worker/wasm-guard.ts
function U(e) {
	let t = globalThis.WebAssembly?.RuntimeError;
	return t && e instanceof t || e instanceof RangeError ? !0 : e instanceof Error ? e.name === "RuntimeError" || e.name === "CompileError" || e.name === "LinkError" || e.name === "InternalError" || e.name === "OOMError" : !1;
}
//#endregion
//#region packages/core/src/source/worker-model-source.ts
function W(e, t) {
	return new Proxy(e, { get(e, n) {
		if (n === t) return (...n) => new Uint8Array(m(Reflect.apply(e[t], e, n)));
		let r = Reflect.get(e, n);
		return typeof r == "function" ? r.bind(e) : r;
	} });
}
function G(e, t) {
	try {
		return H(e);
	} catch (e) {
		if (U(e)) try {
			t();
		} catch {}
		throw e;
	}
}
//#endregion
//#region packages/xlsx/src/internal/host-layout.ts
var K = "xlsx-host-layout-request", q = 4096, J = 255, Y = 65535 / 20, X = 4096;
function Z(e) {
	if (!(e instanceof Uint8Array) || e.byteLength > q) throw RangeError("XLSX host layout request byte budget exceeded");
	let t;
	try {
		t = JSON.parse(new TextDecoder("utf-8", { fatal: !0 }).decode(e));
	} catch {
		throw TypeError("invalid XLSX host layout request");
	}
	return t === null ? null : re(t);
}
function re(e) {
	if (typeof e != "object" || !e || Array.isArray(e)) throw TypeError("invalid XLSX host layout font");
	let t = Object.keys(e), n = [
		"family",
		"sizePt",
		"bold",
		"italic"
	];
	if (t.length !== n.length || !n.every((t) => Object.hasOwn(e, t))) throw TypeError("invalid XLSX host layout font");
	let { family: r, sizePt: i, bold: a, italic: o } = e;
	if (typeof r != "string" || r.length === 0 || r.length > J || typeof i != "number" || !Number.isFinite(i) || i <= 0 || i > Y || typeof a != "boolean" || typeof o != "boolean") throw TypeError("invalid XLSX host layout font");
	return Object.freeze({
		family: r,
		sizePt: i,
		bold: a,
		italic: o
	});
}
function Q(e) {
	return typeof e == "number" && Number.isInteger(e) && e >= 1 && e <= X ? e : void 0;
}
async function ie(e, t) {
	if (typeof e.host_layout_request != "function") return;
	if (typeof e.configure_host_layout != "function") throw TypeError("XLSX model source archive must implement configure_host_layout()");
	let n = Z(e.host_layout_request()), r = n ? Q(await t(n)) : void 0;
	return e.configure_host_layout(r), r;
}
var ae = 1;
function oe(e, t) {
	let n = ae++;
	return new Promise((r) => {
		let i = (t) => {
			let a = t.data;
			!$(a) || a.requestId !== n || (e.removeEventListener("message", i), r(Q(a.maximumDigitWidth)));
		};
		e.addEventListener("message", i);
		try {
			e.postMessage({
				type: K,
				requestId: n,
				font: t
			});
		} catch {
			e.removeEventListener("message", i), r(void 0);
		}
	});
}
function $(e) {
	return typeof e == "object" && !!e && e.type === "xlsx-host-layout-result" && typeof e.requestId == "number";
}
//#endregion
//#region packages/xlsx/src/internal/worker-worksheet-source.ts
var se = [
	"open_sheet_cursor",
	"pull_sheet_cursor",
	"sheet_cursor_pull_finished",
	"acknowledge_sheet_cursor_terminal",
	"cancel_sheet_cursor",
	"close_sheet_cursor",
	"assert_healthy",
	"parse",
	"extract_image"
];
function ce(e) {
	return x(e, "XLSX", se), e;
}
function le(e) {
	let [t] = Object.keys(e);
	if (t !== void 0) throw TypeError(`unsupported XLSX model source view default: ${t}`);
}
var ue = (e, t, n, r) => _(e, t, ce, void 0, n, r), de = class {
	ooxmlHost;
	openSource;
	modelSource;
	measuredMaximumDigitWidth;
	copyBytes(e) {
		return m(e);
	}
	isHostLayoutResult(e) {
		return $(e);
	}
	requestHostLayoutFromPage(e, t) {
		return oe(e, t);
	}
	extractImage(e) {
		return this.execute((t) => this.copyBytes(t.extract_image(e)));
	}
	constructor(e, t = ue) {
		this.ooxmlHost = e, this.openSource = t;
	}
	get kind() {
		return this.modelSource ? "model-source" : "ooxml";
	}
	async openModelSource(e, t, n, r = [], i) {
		if (this.modelSource || this.ooxmlHost.archive) throw Error("Workbook source already loaded");
		let a = await this.openSource(t, e, r, i);
		try {
			if (le(a.viewDefaults), this.modelSource || this.ooxmlHost.archive) throw Error("Workbook source open was superseded");
		} catch (e) {
			try {
				a.close();
			} catch {}
			throw e;
		}
		let o = W(a.archive, "pull_sheet_cursor"), s = {
			archive: a.archive,
			transferArchive: o,
			close: a.close
		};
		this.modelSource = s;
		try {
			if (this.measuredMaximumDigitWidth = await ie(a.archive, n), this.modelSource !== s) throw Error("Workbook source open was superseded");
		} catch (e) {
			if (this.modelSource === s) try {
				this.closeModelSource();
			} catch {}
			throw e;
		}
	}
	get maximumDigitWidth() {
		return this.measuredMaximumDigitWidth;
	}
	cursor() {
		return this.modelSource?.archive ?? this.ooxmlHost.archive;
	}
	execute(e) {
		let t = this.modelSource;
		if (!t) {
			let t = this.ooxmlHost.archive;
			if (!t) throw Error("Workbook not loaded");
			return this.ooxmlHost.run(() => e(t));
		}
		return G(() => e(t.transferArchive), () => {
			this.modelSource === t && this.closeModelSource();
		});
	}
	resourceUsage() {
		let e = this.modelSource;
		if (e) return S(e.archive, "resource_usage") ? this.execute(() => e.archive.resource_usage()) : void 0;
		let t = this.ooxml();
		return this.ooxmlHost.run(() => t.resource_usage());
	}
	toMarkdown() {
		let e = this.modelSource;
		if (e) {
			if (!S(e.archive, "to_markdown")) throw C("Markdown conversion");
			return this.execute(() => e.archive.to_markdown());
		}
		let t = this.ooxml();
		return this.ooxmlHost.run(() => t.to_markdown());
	}
	closeModelSource() {
		let e = this.modelSource;
		this.modelSource = void 0, this.measuredMaximumDigitWidth = void 0, e?.close();
	}
	ooxml() {
		let e = this.ooxmlHost.archive;
		if (!e) throw Error("Workbook not loaded");
		return e;
	}
};
//#endregion
export { de as WorkerWorksheetSourceOwner };
