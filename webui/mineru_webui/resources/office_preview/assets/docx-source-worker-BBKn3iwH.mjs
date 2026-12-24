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
	if (!T(e)) throw TypeError("model source config must be a plain object");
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
	let d = await u(t, c.config, a, o, s === void 0 ? void 0 : b(s));
	if (typeof d != "object" || !d) throw TypeError("openModelSource() must return an object");
	let f = d, p = f.close;
	if (typeof p != "function") throw TypeError("an opened model source must provide close()");
	let m = !1, g = () => {
		m || (m = !0, p.call(d));
	};
	try {
		let e = n(f.archive), t = x(f.viewDefaults);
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
function b(e) {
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
function x(e) {
	if (e === void 0) return Object.freeze({});
	if (!T(e)) throw TypeError("model source viewDefaults must be a plain object");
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
function S(e, t, n) {
	if (typeof e != "object" && typeof e != "function" || e === null) throw TypeError(`${t} model source archive must be an object`);
	for (let r of n) if (typeof e[r] != "function") throw TypeError(`${t} model source archive must implement ${r}()`);
}
function C(e, t) {
	return (typeof e == "object" || typeof e == "function") && e !== null && typeof e[t] == "function";
}
function w(e) {
	return /* @__PURE__ */ Error(`${e} is unsupported for this source`);
}
function T(e) {
	if (typeof e != "object" || !e || Array.isArray(e)) return !1;
	let t = Object.getPrototypeOf(e);
	return t === Object.prototype || t === null;
}
//#endregion
//#region packages/core/src/errors/ooxml-error.ts
var E = class e extends Error {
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
}, D = "OOXML_RESOURCE_LIMIT:", O = 128, k = 256, A = 4096;
function j(e) {
	return typeof e == "number" && Number.isSafeInteger(e) && e >= 0;
}
function M(e) {
	if (!e || typeof e != "object" || Array.isArray(e)) return !1;
	let t = e;
	return j(t.archiveEntryCount) && j(t.declaredInflatedBytes) && (t.largestInflatedEntryBytes === void 0 || j(t.largestInflatedEntryBytes)) && j(t.distinctInflatedBytes) && j(t.operationInflatedBytes);
}
function N(e) {
	return e === "docx" || e === "xlsx" || e === "pptx";
}
function P(e) {
	return e === "container" || e === "decompression" || e === "parsing" || e === "serialization" || e === "layout" || e === "rendering" || e === "worker";
}
function F(e, t) {
	return typeof e == "string" && e.length > 0 && e.length <= t && !/[\u0000-\u001f\u007f]/u.test(e);
}
function I(e) {
	return F(e, O) && /^[a-z0-9][a-z0-9-]*$/u.test(e);
}
function L(e) {
	return !F(e, A) || e.startsWith("/") || e.startsWith("\\") || e.includes("\\") || e.includes("?") || e.includes("#") || e.includes("://") || /^[a-z]:/iu.test(e) ? !1 : e.split("/").every((e) => e !== "" && e !== "." && e !== "..");
}
var R = new Map([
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
]), z = new Set([...R.keys()].map((e) => e.slice(0, e.indexOf(":")))), B = new Set([...R.keys()].map((e) => e.slice(e.indexOf(":") + 1)));
function V(e) {
	if (!e || typeof e != "object" || Array.isArray(e)) return !1;
	let t = e;
	return !N(t.format) || !F(t.operation, k) || !I(t.resource) || !I(t.metric) || !j(t.limit) || !j(t.observed) || typeof t.configurable != "boolean" || typeof t.scalable != "boolean" || t.configurable && t.scalable || !M(t.usage) ? !1 : !("part" in t) || L(t.part);
}
function H(e) {
	if (!e || typeof e != "object" || Array.isArray(e)) return !1;
	let t = e;
	if (!P(t.stage) || !V(t.violation)) return !1;
	let n = t.violation, r = R.get(`${n.resource}:${n.metric}`);
	return r ? t.stage !== r.stage || r.configurable === !1 && n.configurable !== !1 || r.scalable !== void 0 && n.scalable !== r.scalable ? !1 : r.part === "required" ? n.part !== void 0 : r.part === "forbidden" ? n.part === void 0 : !0 : !(z.has(n.resource) && B.has(n.metric));
}
function U(e) {
	let t = e.violation;
	return `OOXML resource limit exceeded${t.part ? ` for ${t.part}` : ""} (${t.resource}, ${e.stage}): ${t.metric} ${t.observed} > ${t.limit}`;
}
function W(e) {
	let t = e instanceof Error ? e.message : String(e);
	if (!t.startsWith(D)) return;
	let n;
	try {
		n = JSON.parse(t.slice(21));
	} catch {
		return;
	}
	if (!n || typeof n != "object") return;
	let r = n;
	if (!(r.code !== "ooxml-resource-limit" || !H(r.details))) return new E(U(r.details), r.details);
}
function G(e) {
	try {
		return e();
	} catch (e) {
		throw e instanceof E || typeof e != "string" && !(e instanceof Error) ? e : W(e) ?? e;
	}
}
//#endregion
//#region packages/core/src/worker/wasm-guard.ts
function K(e) {
	let t = globalThis.WebAssembly?.RuntimeError;
	return t && e instanceof t || e instanceof RangeError ? !0 : e instanceof Error ? e.name === "RuntimeError" || e.name === "CompileError" || e.name === "LinkError" || e.name === "InternalError" || e.name === "OOMError" : !1;
}
//#endregion
//#region packages/core/src/source/worker-model-source.ts
function q(e, t) {
	return new Proxy(e, { get(e, n) {
		if (n === t) return (...n) => new Uint8Array(m(Reflect.apply(e[t], e, n)));
		let r = Reflect.get(e, n);
		return typeof r == "function" ? r.bind(e) : r;
	} });
}
function J(e, t) {
	try {
		return G(e);
	} catch (e) {
		if (K(e)) try {
			t();
		} catch {}
		throw e;
	}
}
//#endregion
//#region packages/docx/src/internal/worker-document-source.ts
var Y = [
	"open_document_cursor",
	"pull_document_chunk",
	"document_chunk_done",
	"acknowledge_document_chunk",
	"cancel_document_cursor",
	"close_document_session",
	"assert_healthy",
	"extract_image"
];
function X(e) {
	return S(e, "DOCX", Y), e;
}
function Z(e) {
	for (let t of Object.keys(e)) if (t !== "showTrackedChanges") throw TypeError(`unsupported DOCX model source view default: ${t}`);
	return e.showTrackedChanges === void 0 ? {} : { showTrackedChanges: e.showTrackedChanges };
}
var Q = (e, t, n, r) => _(e, t, X, void 0, n, r), $ = class {
	ooxmlHost;
	openSource;
	modelSource;
	pending;
	copyBytes(e) {
		return m(e);
	}
	extractImage(e) {
		return this.execute((t) => this.copyBytes(t.extract_image(e)));
	}
	constructor(e, t = Q) {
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
				if (o = Z(a.viewDefaults), this.pending !== i || this.ooxmlHost.archive) throw Error("Document source open was superseded");
			} catch (e) {
				try {
					a.close();
				} catch {}
				throw e;
			}
			let s = q(a.archive, "pull_document_chunk");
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
			if (!t) throw Error("Document not loaded");
			return this.ooxmlHost.run(() => e(t));
		}
		return J(() => e(t.transferArchive), () => {
			this.modelSource === t && this.closeModelSource();
		});
	}
	resourceUsage() {
		let e = this.modelSource;
		if (e) return C(e.archive, "resource_usage") ? this.execute(() => e.archive.resource_usage()) : void 0;
		let t = this.ooxml();
		return this.ooxmlHost.run(() => t.resource_usage());
	}
	toMarkdown() {
		let e = this.modelSource;
		if (e) {
			if (!C(e.archive, "to_markdown")) throw w("Markdown conversion");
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
export { $ as WorkerDocumentSourceOwner };
