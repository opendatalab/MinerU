//#region \0rolldown/runtime.js
var e = (e, t) => () => (e && (t = e(e = 0)), t);
//#endregion
//#region packages/core/src/internal/abort.ts
function t(e) {
	let t = Error(e);
	return t.name = "AbortError", t;
}
function n(e, n) {
	if (e?.aborted) throw t(n);
}
//#endregion
//#region packages/core/src/worker/archive-unavailable.ts
function r(e) {
	return Object.assign(Error(e), { code: i });
}
var i, a = e((() => {
	i = "ooxml-archive-unavailable";
})), o;
//#endregion
//#region packages/core/src/worker/error-wire.ts
e((() => {
	o = class e extends Error {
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
	};
}))();
var s = "OOXML_RESOURCE_LIMIT:", c = 128, l = 256, u = 4096;
function d(e) {
	return typeof e == "number" && Number.isSafeInteger(e) && e >= 0;
}
function f(e) {
	if (!e || typeof e != "object" || Array.isArray(e)) return !1;
	let t = e;
	return d(t.archiveEntryCount) && d(t.declaredInflatedBytes) && (t.largestInflatedEntryBytes === void 0 || d(t.largestInflatedEntryBytes)) && d(t.distinctInflatedBytes) && d(t.operationInflatedBytes);
}
function p(e) {
	return e === "docx" || e === "xlsx" || e === "pptx";
}
function m(e) {
	return e === "container" || e === "decompression" || e === "parsing" || e === "serialization" || e === "layout" || e === "rendering" || e === "worker";
}
function h(e, t) {
	return typeof e == "string" && e.length > 0 && e.length <= t && !/[\u0000-\u001f\u007f]/u.test(e);
}
function g(e) {
	return h(e, c) && /^[a-z0-9][a-z0-9-]*$/u.test(e);
}
function ee(e) {
	return !h(e, u) || e.startsWith("/") || e.startsWith("\\") || e.includes("\\") || e.includes("?") || e.includes("#") || e.includes("://") || /^[a-z]:/iu.test(e) ? !1 : e.split("/").every((e) => e !== "" && e !== "." && e !== "..");
}
var _ = new Map([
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
]), v = new Set([..._.keys()].map((e) => e.slice(0, e.indexOf(":")))), y = new Set([..._.keys()].map((e) => e.slice(e.indexOf(":") + 1)));
function b(e) {
	if (!e || typeof e != "object" || Array.isArray(e)) return !1;
	let t = e;
	return !p(t.format) || !h(t.operation, l) || !g(t.resource) || !g(t.metric) || !d(t.limit) || !d(t.observed) || typeof t.configurable != "boolean" || typeof t.scalable != "boolean" || t.configurable && t.scalable || !f(t.usage) ? !1 : !("part" in t) || ee(t.part);
}
function x(e) {
	if (!e || typeof e != "object" || Array.isArray(e)) return !1;
	let t = e;
	if (!m(t.stage) || !b(t.violation)) return !1;
	let n = t.violation, r = _.get(`${n.resource}:${n.metric}`);
	return r ? t.stage !== r.stage || r.configurable === !1 && n.configurable !== !1 || r.scalable !== void 0 && n.scalable !== r.scalable ? !1 : r.part === "required" ? n.part !== void 0 : r.part === "forbidden" ? n.part === void 0 : !0 : !(v.has(n.resource) && y.has(n.metric));
}
function S(e) {
	let t = e.violation;
	return `OOXML resource limit exceeded${t.part ? ` for ${t.part}` : ""} (${t.resource}, ${e.stage}): ${t.metric} ${t.observed} > ${t.limit}`;
}
function C(e) {
	let t = e instanceof Error ? e.message : String(e);
	if (!t.startsWith(s)) return;
	let n;
	try {
		n = JSON.parse(t.slice(21));
	} catch {
		return;
	}
	if (!n || typeof n != "object") return;
	let r = n;
	if (!(r.code !== "ooxml-resource-limit" || !x(r.details))) return new o(S(r.details), r.details);
}
function w(e) {
	try {
		return e();
	} catch (e) {
		throw e instanceof o || typeof e != "string" && !(e instanceof Error) ? e : C(e) ?? e;
	}
}
//#endregion
//#region packages/core/src/worker/wasm-guard.ts
function T(e) {
	let t = globalThis.WebAssembly?.RuntimeError;
	return t && e instanceof t || e instanceof RangeError ? !0 : e instanceof Error ? e.name === "RuntimeError" || e.name === "CompileError" || e.name === "LinkError" || e.name === "InternalError" || e.name === "OOMError" : !1;
}
//#endregion
//#region packages/core/src/worker/resource-policy.ts
var te = Object.freeze({
	maxArchiveEntryBytes: 134217728,
	maxTotalInflatedBytes: 268435456,
	maxArchiveEntries: 4096,
	internalLimitScale: 1
});
function ne(e) {
	if (e === void 0) return te.internalLimitScale;
	if (!Number.isSafeInteger(e) || e < 1 || e > 1024) throw RangeError("resourceLimits.internalLimitScale must be a safe integer between 1 and 1024");
	return e;
}
//#endregion
//#region packages/core/src/source/model-source.ts
var E = "model source load was aborted", re = "ooxml-model-source-module/v2", D = new Set([
	"docx",
	"xlsx",
	"pptx"
]), O = new Set([
	"http:",
	"https:",
	"file:",
	"blob:"
]), k = [
	"protocol",
	"target",
	"moduleUrl",
	"config"
], A = 8192, j = 32, M = 8192, N = 16, P = /^[A-Za-z][A-Za-z0-9_]{0,63}$/;
function F(e) {
	if (!(e instanceof Uint8Array)) throw TypeError("model source archive must return Uint8Array bytes");
	let t = new Uint8Array(e.byteLength);
	return t.set(e), t.buffer;
}
function I(e, t) {
	if (typeof e != "object" || !e || Array.isArray(e)) throw TypeError("model source module descriptor must be an object");
	let n = Reflect.ownKeys(e);
	if (n.length !== k.length || k.some((e) => !n.includes(e))) throw TypeError("model source module descriptor has unknown or missing fields");
	let r = Object.getOwnPropertyDescriptors(e);
	if (k.some((e) => !r[e]?.enumerable || !("value" in r[e]))) throw TypeError("model source module descriptor fields must be data properties");
	let i = r.protocol.value, a = r.target.value, o = r.moduleUrl.value;
	if (i !== "ooxml-model-source-module/v2") throw TypeError("unsupported model source module protocol");
	if (typeof a != "string" || !D.has(a)) throw TypeError("unsupported model source target");
	if (t !== void 0 && a !== t) throw TypeError(`a ${a} model source module cannot load ${t} input`);
	if (typeof o != "string" || o.length === 0 || o.length > A || o.trim() !== o) throw TypeError("model source moduleUrl must be a nonempty absolute URL");
	let s;
	try {
		s = new URL(o);
	} catch {
		throw TypeError("model source moduleUrl must be a nonempty absolute URL");
	}
	if (!O.has(s.protocol)) throw TypeError("model source moduleUrl protocol is unsupported");
	return Object.freeze({
		protocol: re,
		target: a,
		moduleUrl: o,
		config: L(r.config.value)
	});
}
function L(e) {
	if (!K(e)) throw TypeError("model source config must be a plain object");
	let t = Reflect.ownKeys(e);
	if (t.length > j) throw RangeError(`model source config accepts at most ${j} entries`);
	let n = {};
	for (let r of t) {
		if (typeof r != "string" || !P.test(r)) throw TypeError("model source config keys must be short identifiers");
		let t = Object.getOwnPropertyDescriptor(e, r);
		if (!t?.enumerable || !("value" in t)) throw TypeError("model source config entries must be data properties");
		let i = t.value;
		if (typeof i == "string") {
			if (i.length > M) throw RangeError("model source config string is too long");
		} else if (typeof i == "number") {
			if (!Number.isFinite(i)) throw TypeError("model source config numbers must be finite");
		} else if (typeof i != "boolean" && i !== null) throw TypeError("model source config values must be strings, numbers, booleans or null");
		n[r] = i;
	}
	return Object.freeze(n);
}
async function R(e, t, r, i, a = [], o) {
	let s = I(e);
	n(i, E);
	let c = await import(
		/* webpackIgnore: true */
		/* @vite-ignore */
		s.moduleUrl
), l = typeof c == "object" && c ? c.openModelSource : void 0;
	if (typeof l != "function") throw TypeError("model source module must export openModelSource()");
	n(i, E);
	let u = await l(t, s.config, i, a, o === void 0 ? void 0 : V(o));
	if (typeof u != "object" || !u) throw TypeError("openModelSource() must return an object");
	let d = u, f = d.close;
	if (typeof f != "function") throw TypeError("an opened model source must provide close()");
	let p = !1, m = () => {
		p || (p = !0, f.call(u));
	};
	try {
		let e = r(d.archive), t = H(d.viewDefaults);
		return n(i, E), Object.freeze({
			archive: e,
			viewDefaults: t,
			close: m
		});
	} catch (e) {
		try {
			m();
		} catch {}
		throw e;
	}
}
function z(e, t) {
	if (t && e === null) return null;
	if (typeof e != "number" || !Number.isSafeInteger(e) || e < 0) throw TypeError("model source context limits must be non-negative safe integers");
	return e;
}
function B(e) {
	let t = typeof e == "object" && e ? e : {};
	return Object.freeze({
		maxRows: z(t.maxRows, !1),
		maxCells: z(t.maxCells, !1),
		maxOwnedUtf8Bytes: z(t.maxOwnedUtf8Bytes, !1),
		maxJsonBytes: z(t.maxJsonBytes, !1)
	});
}
function V(e) {
	let t = e.resourcePolicy, n = Object.freeze({
		maxArchiveEntryBytes: z(t?.maxArchiveEntryBytes, !0),
		maxTotalInflatedBytes: z(t?.maxTotalInflatedBytes, !0),
		maxArchiveEntries: z(t?.maxArchiveEntries, !0),
		internalLimitScale: ne(t?.internalLimitScale)
	}), r = e.worksheetPolicy;
	return Object.freeze(r === void 0 ? { resourcePolicy: n } : {
		resourcePolicy: n,
		worksheetPolicy: Object.freeze({
			worksheet: B(r.worksheet),
			cache: B(r.cache),
			maxCoordinateIndexEntries: z(r.maxCoordinateIndexEntries, !1)
		})
	});
}
function H(e) {
	if (e === void 0) return Object.freeze({});
	if (!K(e)) throw TypeError("model source viewDefaults must be a plain object");
	let t = Reflect.ownKeys(e);
	if (t.length > N) throw RangeError("model source viewDefaults has too many entries");
	let n = {};
	for (let r of t) {
		let t = typeof r == "string" ? Object.getOwnPropertyDescriptor(e, r) : void 0;
		if (typeof r != "string" || !P.test(r) || !t?.enumerable || !("value" in t) || typeof t.value != "boolean") throw TypeError("model source viewDefaults entries must be boolean data properties");
		n[r] = t.value;
	}
	return Object.freeze(n);
}
function U(e, t, n) {
	if (typeof e != "object" && typeof e != "function" || e === null) throw TypeError(`${t} model source archive must be an object`);
	for (let r of n) if (typeof e[r] != "function") throw TypeError(`${t} model source archive must implement ${r}()`);
}
function W(e, t) {
	return (typeof e == "object" || typeof e == "function") && e !== null && typeof e[t] == "function";
}
function G(e) {
	return /* @__PURE__ */ Error(`${e} is unsupported for this source`);
}
function K(e) {
	if (typeof e != "object" || !e || Array.isArray(e)) return !1;
	let t = Object.getPrototypeOf(e);
	return t === Object.prototype || t === null;
}
//#endregion
//#region packages/core/src/source/worker-model-source.ts
function ie(e, t) {
	return new Proxy(e, { get(e, n) {
		if (n === t) return (...n) => new Uint8Array(F(Reflect.apply(e[t], e, n)));
		let r = Reflect.get(e, n);
		return typeof r == "function" ? r.bind(e) : r;
	} });
}
function q(e, t) {
	try {
		return w(e);
	} catch (e) {
		if (T(e)) try {
			t();
		} catch {}
		throw e;
	}
}
//#endregion
//#region packages/xlsx/src/internal/host-layout.ts
var J = "xlsx-host-layout-request", Y = 4096, ae = 255, oe = 65535 / 20, se = 4096;
function ce(e) {
	if (!(e instanceof Uint8Array) || e.byteLength > Y) throw RangeError("XLSX host layout request byte budget exceeded");
	let t;
	try {
		t = JSON.parse(new TextDecoder("utf-8", { fatal: !0 }).decode(e));
	} catch {
		throw TypeError("invalid XLSX host layout request");
	}
	return t === null ? null : le(t);
}
function le(e) {
	if (typeof e != "object" || !e || Array.isArray(e)) throw TypeError("invalid XLSX host layout font");
	let t = Object.keys(e), n = [
		"family",
		"sizePt",
		"bold",
		"italic"
	], r = ["fontFamily", "charset"];
	if (!n.every((t) => Object.hasOwn(e, t)) || !t.every((e) => n.includes(e) || r.includes(e))) throw TypeError("invalid XLSX host layout font");
	let { family: i, sizePt: a, bold: o, italic: s, fontFamily: c, charset: l } = e;
	if (typeof i != "string" || i.length === 0 || i.length > ae || typeof a != "number" || !Number.isFinite(a) || a <= 0 || a > oe || typeof o != "boolean" || typeof s != "boolean" || c !== void 0 && !X(c) || l !== void 0 && !X(l)) throw TypeError("invalid XLSX host layout font");
	return Object.freeze({
		family: i,
		sizePt: a,
		bold: o,
		italic: s,
		...c === void 0 ? {} : { fontFamily: c },
		...l === void 0 ? {} : { charset: l }
	});
}
function X(e) {
	return typeof e == "number" && Number.isInteger(e) && e >= 0 && e <= 255;
}
function Z(e) {
	return typeof e == "number" && Number.isInteger(e) && e >= 1 && e <= se ? e : void 0;
}
async function ue(e, t, n = {}) {
	if (typeof e.host_layout_request != "function") return;
	if (typeof e.configure_host_layout != "function") throw TypeError("XLSX model source archive must implement configure_host_layout()");
	let r = ce(e.host_layout_request()), i = r ? Z(await t(r)) : void 0;
	return n.approximate === !0 && i !== void 0 ? e.configure_host_layout(i, !0) : e.configure_host_layout(i), i;
}
var Q = 1;
function de(e, t) {
	let n = Q++;
	return new Promise((r) => {
		let i = (t) => {
			let a = t.data;
			!$(a) || a.requestId !== n || (e.removeEventListener("message", i), r(Z(a.maximumDigitWidth)));
		};
		e.addEventListener("message", i);
		try {
			e.postMessage({
				type: J,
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
a();
var fe = [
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
function pe(e) {
	return U(e, "XLSX", fe), e;
}
function me(e) {
	let [t] = Object.keys(e);
	if (t !== void 0) throw TypeError(`unsupported XLSX model source view default: ${t}`);
}
var he = (e, t, n, r) => R(e, t, pe, void 0, n, r), ge = class {
	ooxmlHost;
	openSource;
	modelSource;
	measuredMaximumDigitWidth;
	copyBytes(e) {
		return F(e);
	}
	isHostLayoutResult(e) {
		return $(e);
	}
	requestHostLayoutFromPage(e, t) {
		return de(e, t);
	}
	extractImage(e) {
		return this.execute((t) => this.copyBytes(t.extract_image(e)));
	}
	constructor(e, t = he) {
		this.ooxmlHost = e, this.openSource = t;
	}
	get kind() {
		return this.modelSource ? "model-source" : "ooxml";
	}
	async openModelSource(e, t, n, r = [], i) {
		if (this.modelSource || this.ooxmlHost.archive) throw Error("Workbook source already loaded");
		let a = await this.openSource(t, e, r, i);
		try {
			if (me(a.viewDefaults), this.modelSource || this.ooxmlHost.archive) throw Error("Workbook source open was superseded");
		} catch (e) {
			try {
				a.close();
			} catch {}
			throw e;
		}
		let o = ie(a.archive, "pull_sheet_cursor"), s = {
			archive: a.archive,
			transferArchive: o,
			close: a.close
		};
		this.modelSource = s;
		try {
			if (this.measuredMaximumDigitWidth = await ue(a.archive, n), this.modelSource !== s) throw Error("Workbook source open was superseded");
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
			if (!t) throw r("Workbook not loaded");
			return this.ooxmlHost.run(() => e(t));
		}
		return q(() => e(t.transferArchive), () => {
			this.modelSource === t && this.closeModelSource();
		});
	}
	resourceUsage() {
		let e = this.modelSource;
		if (e) return W(e.archive, "resource_usage") ? this.execute(() => e.archive.resource_usage()) : void 0;
		let t = this.ooxml();
		return this.ooxmlHost.run(() => t.resource_usage());
	}
	toMarkdown() {
		let e = this.modelSource;
		if (e) {
			if (!W(e.archive, "to_markdown")) throw G("Markdown conversion");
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
export { ge as WorkerWorksheetSourceOwner };
