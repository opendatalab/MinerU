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
function _(e) {
	return !h(e, u) || e.startsWith("/") || e.startsWith("\\") || e.includes("\\") || e.includes("?") || e.includes("#") || e.includes("://") || /^[a-z]:/iu.test(e) ? !1 : e.split("/").every((e) => e !== "" && e !== "." && e !== "..");
}
var v = new Map([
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
]), y = new Set([...v.keys()].map((e) => e.slice(0, e.indexOf(":")))), b = new Set([...v.keys()].map((e) => e.slice(e.indexOf(":") + 1)));
function x(e) {
	if (!e || typeof e != "object" || Array.isArray(e)) return !1;
	let t = e;
	return !p(t.format) || !h(t.operation, l) || !g(t.resource) || !g(t.metric) || !d(t.limit) || !d(t.observed) || typeof t.configurable != "boolean" || typeof t.scalable != "boolean" || t.configurable && t.scalable || !f(t.usage) ? !1 : !("part" in t) || _(t.part);
}
function S(e) {
	if (!e || typeof e != "object" || Array.isArray(e)) return !1;
	let t = e;
	if (!m(t.stage) || !x(t.violation)) return !1;
	let n = t.violation, r = v.get(`${n.resource}:${n.metric}`);
	return r ? t.stage !== r.stage || r.configurable === !1 && n.configurable !== !1 || r.scalable !== void 0 && n.scalable !== r.scalable ? !1 : r.part === "required" ? n.part !== void 0 : r.part === "forbidden" ? n.part === void 0 : !0 : !(y.has(n.resource) && b.has(n.metric));
}
function C(e) {
	let t = e.violation;
	return `OOXML resource limit exceeded${t.part ? ` for ${t.part}` : ""} (${t.resource}, ${e.stage}): ${t.metric} ${t.observed} > ${t.limit}`;
}
function w(e) {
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
	if (!(r.code !== "ooxml-resource-limit" || !S(r.details))) return new o(C(r.details), r.details);
}
function T(e) {
	try {
		return e();
	} catch (e) {
		throw e instanceof o || typeof e != "string" && !(e instanceof Error) ? e : w(e) ?? e;
	}
}
//#endregion
//#region packages/core/src/worker/wasm-guard.ts
function E(e) {
	let t = globalThis.WebAssembly?.RuntimeError;
	return t && e instanceof t || e instanceof RangeError ? !0 : e instanceof Error ? e.name === "RuntimeError" || e.name === "CompileError" || e.name === "LinkError" || e.name === "InternalError" || e.name === "OOMError" : !1;
}
//#endregion
//#region packages/core/src/worker/resource-policy.ts
var D = Object.freeze({
	maxArchiveEntryBytes: 134217728,
	maxTotalInflatedBytes: 268435456,
	maxArchiveEntries: 4096,
	internalLimitScale: 1
});
function O(e) {
	if (e === void 0) return D.internalLimitScale;
	if (!Number.isSafeInteger(e) || e < 1 || e > 1024) throw RangeError("resourceLimits.internalLimitScale must be a safe integer between 1 and 1024");
	return e;
}
//#endregion
//#region packages/core/src/source/model-source.ts
var k = "model source load was aborted", A = "ooxml-model-source-module/v2", j = new Set([
	"docx",
	"xlsx",
	"pptx"
]), M = new Set([
	"http:",
	"https:",
	"file:",
	"blob:"
]), N = [
	"protocol",
	"target",
	"moduleUrl",
	"config"
], P = 8192, F = 32, I = 8192, L = 16, R = /^[A-Za-z][A-Za-z0-9_]{0,63}$/;
function z(e) {
	if (!(e instanceof Uint8Array)) throw TypeError("model source archive must return Uint8Array bytes");
	let t = new Uint8Array(e.byteLength);
	return t.set(e), t.buffer;
}
function B(e, t) {
	if (typeof e != "object" || !e || Array.isArray(e)) throw TypeError("model source module descriptor must be an object");
	let n = Reflect.ownKeys(e);
	if (n.length !== N.length || N.some((e) => !n.includes(e))) throw TypeError("model source module descriptor has unknown or missing fields");
	let r = Object.getOwnPropertyDescriptors(e);
	if (N.some((e) => !r[e]?.enumerable || !("value" in r[e]))) throw TypeError("model source module descriptor fields must be data properties");
	let i = r.protocol.value, a = r.target.value, o = r.moduleUrl.value;
	if (i !== "ooxml-model-source-module/v2") throw TypeError("unsupported model source module protocol");
	if (typeof a != "string" || !j.has(a)) throw TypeError("unsupported model source target");
	if (t !== void 0 && a !== t) throw TypeError(`a ${a} model source module cannot load ${t} input`);
	if (typeof o != "string" || o.length === 0 || o.length > P || o.trim() !== o) throw TypeError("model source moduleUrl must be a nonempty absolute URL");
	let s;
	try {
		s = new URL(o);
	} catch {
		throw TypeError("model source moduleUrl must be a nonempty absolute URL");
	}
	if (!M.has(s.protocol)) throw TypeError("model source moduleUrl protocol is unsupported");
	return Object.freeze({
		protocol: A,
		target: a,
		moduleUrl: o,
		config: V(r.config.value)
	});
}
function V(e) {
	if (!X(e)) throw TypeError("model source config must be a plain object");
	let t = Reflect.ownKeys(e);
	if (t.length > F) throw RangeError(`model source config accepts at most ${F} entries`);
	let n = {};
	for (let r of t) {
		if (typeof r != "string" || !R.test(r)) throw TypeError("model source config keys must be short identifiers");
		let t = Object.getOwnPropertyDescriptor(e, r);
		if (!t?.enumerable || !("value" in t)) throw TypeError("model source config entries must be data properties");
		let i = t.value;
		if (typeof i == "string") {
			if (i.length > I) throw RangeError("model source config string is too long");
		} else if (typeof i == "number") {
			if (!Number.isFinite(i)) throw TypeError("model source config numbers must be finite");
		} else if (typeof i != "boolean" && i !== null) throw TypeError("model source config values must be strings, numbers, booleans or null");
		n[r] = i;
	}
	return Object.freeze(n);
}
async function H(e, t, r, i, a = [], o) {
	let s = B(e);
	n(i, k);
	let c = await import(
		/* webpackIgnore: true */
		/* @vite-ignore */
		s.moduleUrl
), l = typeof c == "object" && c ? c.openModelSource : void 0;
	if (typeof l != "function") throw TypeError("model source module must export openModelSource()");
	n(i, k);
	let u = await l(t, s.config, i, a, o === void 0 ? void 0 : G(o));
	if (typeof u != "object" || !u) throw TypeError("openModelSource() must return an object");
	let d = u, f = d.close;
	if (typeof f != "function") throw TypeError("an opened model source must provide close()");
	let p = !1, m = () => {
		p || (p = !0, f.call(u));
	};
	try {
		let e = r(d.archive), t = K(d.viewDefaults);
		return n(i, k), Object.freeze({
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
function U(e, t) {
	if (t && e === null) return null;
	if (typeof e != "number" || !Number.isSafeInteger(e) || e < 0) throw TypeError("model source context limits must be non-negative safe integers");
	return e;
}
function W(e) {
	let t = typeof e == "object" && e ? e : {};
	return Object.freeze({
		maxRows: U(t.maxRows, !1),
		maxCells: U(t.maxCells, !1),
		maxOwnedUtf8Bytes: U(t.maxOwnedUtf8Bytes, !1),
		maxJsonBytes: U(t.maxJsonBytes, !1)
	});
}
function G(e) {
	let t = e.resourcePolicy, n = Object.freeze({
		maxArchiveEntryBytes: U(t?.maxArchiveEntryBytes, !0),
		maxTotalInflatedBytes: U(t?.maxTotalInflatedBytes, !0),
		maxArchiveEntries: U(t?.maxArchiveEntries, !0),
		internalLimitScale: O(t?.internalLimitScale)
	}), r = e.worksheetPolicy;
	return Object.freeze(r === void 0 ? { resourcePolicy: n } : {
		resourcePolicy: n,
		worksheetPolicy: Object.freeze({
			worksheet: W(r.worksheet),
			cache: W(r.cache),
			maxCoordinateIndexEntries: U(r.maxCoordinateIndexEntries, !1)
		})
	});
}
function K(e) {
	if (e === void 0) return Object.freeze({});
	if (!X(e)) throw TypeError("model source viewDefaults must be a plain object");
	let t = Reflect.ownKeys(e);
	if (t.length > L) throw RangeError("model source viewDefaults has too many entries");
	let n = {};
	for (let r of t) {
		let t = typeof r == "string" ? Object.getOwnPropertyDescriptor(e, r) : void 0;
		if (typeof r != "string" || !R.test(r) || !t?.enumerable || !("value" in t) || typeof t.value != "boolean") throw TypeError("model source viewDefaults entries must be boolean data properties");
		n[r] = t.value;
	}
	return Object.freeze(n);
}
function q(e, t, n) {
	if (typeof e != "object" && typeof e != "function" || e === null) throw TypeError(`${t} model source archive must be an object`);
	for (let r of n) if (typeof e[r] != "function") throw TypeError(`${t} model source archive must implement ${r}()`);
}
function J(e, t) {
	return (typeof e == "object" || typeof e == "function") && e !== null && typeof e[t] == "function";
}
function Y(e) {
	return /* @__PURE__ */ Error(`${e} is unsupported for this source`);
}
function X(e) {
	if (typeof e != "object" || !e || Array.isArray(e)) return !1;
	let t = Object.getPrototypeOf(e);
	return t === Object.prototype || t === null;
}
//#endregion
//#region packages/core/src/source/worker-model-source.ts
function Z(e, t) {
	return new Proxy(e, { get(e, n) {
		if (n === t) return (...n) => new Uint8Array(z(Reflect.apply(e[t], e, n)));
		let r = Reflect.get(e, n);
		return typeof r == "function" ? r.bind(e) : r;
	} });
}
function Q(e, t) {
	try {
		return T(e);
	} catch (e) {
		if (E(e)) try {
			t();
		} catch {}
		throw e;
	}
}
//#endregion
//#region packages/docx/src/internal/worker-document-source.ts
a();
var $ = [
	"open_document_cursor",
	"pull_document_chunk",
	"document_chunk_done",
	"acknowledge_document_chunk",
	"cancel_document_cursor",
	"close_document_session",
	"assert_healthy",
	"extract_image"
];
function ee(e) {
	return q(e, "DOCX", $), e;
}
function te(e) {
	for (let t of Object.keys(e)) if (t !== "showTrackedChanges") throw TypeError(`unsupported DOCX model source view default: ${t}`);
	return e.showTrackedChanges === void 0 ? {} : { showTrackedChanges: e.showTrackedChanges };
}
var ne = (e, t, n, r) => H(e, t, ee, void 0, n, r), re = class {
	ooxmlHost;
	openSource;
	modelSource;
	pending;
	copyBytes(e) {
		return z(e);
	}
	extractImage(e) {
		return this.execute((t) => this.copyBytes(t.extract_image(e)));
	}
	constructor(e, t = ne) {
		this.ooxmlHost = e, this.openSource = t;
	}
	get kind() {
		return this.modelSource ? "model-source" : "ooxml";
	}
	async openModelSource(e, t, n = [], r) {
		if (this.modelSource || this.pending || this.ooxmlHost.archive) throw Error("Document source already loaded or opening");
		let i = {};
		this.pending = i;
		try {
			let a = await this.openSource(t, e, n, r), o;
			try {
				if (o = te(a.viewDefaults), this.pending !== i || this.ooxmlHost.archive) throw Error("Document source open was superseded");
			} catch (e) {
				try {
					a.close();
				} catch {}
				throw e;
			}
			let s = Z(a.archive, "pull_document_chunk");
			return this.modelSource = {
				archive: a.archive,
				transferArchive: s,
				viewDefaults: o,
				close: a.close
			}, o;
		} finally {
			this.pending === i && (this.pending = void 0);
		}
	}
	get viewDefaults() {
		return this.modelSource?.viewDefaults ?? {};
	}
	cursor() {
		return this.modelSource?.archive ?? this.ooxmlHost.archive;
	}
	execute(e) {
		let t = this.modelSource;
		if (!t) {
			let t = this.ooxmlHost.archive;
			if (!t) throw r("Document not loaded");
			return this.ooxmlHost.run(() => e(t));
		}
		return Q(() => e(t.transferArchive), () => {
			this.modelSource === t && this.closeModelSource();
		});
	}
	resourceUsage() {
		let e = this.modelSource;
		if (e) return J(e.archive, "resource_usage") ? this.execute(() => e.archive.resource_usage()) : void 0;
		let t = this.ooxml();
		return this.ooxmlHost.run(() => t.resource_usage());
	}
	toMarkdown() {
		let e = this.modelSource;
		if (e) {
			if (!J(e.archive, "to_markdown")) throw Y("Markdown conversion");
			return this.execute(() => e.archive.to_markdown());
		}
		let t = this.ooxml();
		return this.ooxmlHost.run(() => t.to_markdown());
	}
	closeModelSource() {
		this.pending = void 0;
		let e = this.modelSource;
		this.modelSource = void 0, e?.close();
	}
	ooxml() {
		let e = this.ooxmlHost.archive;
		if (!e) throw Error("Document not loaded");
		return e;
	}
};
//#endregion
export { re as WorkerDocumentSourceOwner };
