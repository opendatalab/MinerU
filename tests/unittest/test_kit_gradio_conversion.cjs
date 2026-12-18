// 验证实际脚本处理乱序回执，不依赖 Gradio 私有实现。
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const crypto = require('node:crypto');
const window = {};
const listeners = new Set();
const logs = [];
const document = {
    addEventListener(type, fn, capture) { assert.equal(type, 'load'); assert.equal(capture, true); listeners.add(fn); },
    removeEventListener(type, fn, capture) { assert.equal(type, 'load'); assert.equal(capture, true); listeners.delete(fn); },
};
const script = fs.readFileSync(path.join(__dirname, '../../webui/mineru_webui/resources/gradio_conversion.js'), 'utf8');
const invoke = vm.runInNewContext(`(${script})`, {
    window, crypto, console: { info(...args) { logs.push(args); } }, document,
});
// 跨 VM 对象通过 JSON 比较，忽略执行上下文的原型差异。
const equal = (a, b) => assert.equal(JSON.stringify(a), JSON.stringify(b));
const skipped = (values) => values.every(value => JSON.stringify(value) === '{"__type__":"update"}');
const status = (id, sequence, terminal = false) => JSON.stringify({ run_id: id, sequence, terminal, html: `stage-${sequence}` });
const result = (id, sequence, final = 'Completed') => JSON.stringify({ run_id: id, sequence, outputs: Array(15).fill(final) });
for (let index = 0; index < 150; index++) {
    const [ticket, timer] = invoke('begin');
    const first = JSON.parse(ticket);
    assert.equal(timer.active, true);
    equal(invoke('status', status(first.run_id, 1)), ['stage-1', { __type__: 'update', active: true }]);
    assert.ok(skipped(invoke('status', status(first.run_id, 1))));
    assert.ok(skipped(invoke('status', status(first.run_id, 0))));
    const cancelled = invoke('cancel');
    assert.equal(cancelled[1], ticket);
    assert.equal(cancelled[2].active, false);
    assert.ok(skipped(invoke('result', result(first.run_id, 3))));
    const second = JSON.parse(invoke('begin')[0]);
    assert.ok(second.revision > first.revision && second.run_id !== first.run_id);
    assert.ok(skipped(invoke('status', status(first.run_id, 99, true))));
    assert.ok(skipped(invoke('result', result(first.run_id, 99))));
    assert.equal(invoke('status', status(second.run_id, 5, true))[1].active, false);
    assert.ok(skipped(invoke('status', status(second.run_id, 6))));
    // 终态快照先到时，同序号完整结果仍须被应用一次。
    const final = invoke('result', result(second.run_id, 5, index % 2 ? 'Failed' : 'Completed'));
    assert.equal(final.length, 16);
    assert.equal(final[15].active, false);
    assert.equal(listeners.size, 1);
    // 其他 iframe 的加载不能提前移除监听；真实预览加载只记录一次。
    for (const fn of listeners) fn({ target: { matches: () => false } });
    assert.equal(listeners.size, 1);
    for (const fn of listeners) fn({ target: { matches: () => true } });
    assert.equal(listeners.size, 0);
    assert.equal(JSON.parse(logs.at(-1)[1]).run_id, second.run_id);
    assert.ok(skipped(invoke('result', result(second.run_id, 5))));
    const third = JSON.parse(invoke('begin')[0]);
    assert.equal(invoke('result', result(third.run_id, 4))[15].active, false);
    assert.ok(skipped(invoke('status', status(third.run_id, 3))));
    assert.ok(skipped(invoke('status', status(third.run_id, 4, true))));
}
// 通用失败快照已停止轮询时，更高序号的具体错误回执仍必须应用。
const failedRun = JSON.parse(invoke('begin')[0]);
invoke('status', status(failedRun.run_id, 2, true));
const detailedFailure = 'Failed: page_range_invalid: requested page does not exist';
const corrected = invoke('result', result(failedRun.run_id, 3, detailedFailure));
assert.equal(corrected[0], detailedFailure);
assert.equal(corrected[15].active, false);
assert.ok(skipped(invoke('status', status(failedRun.run_id, 4, true))));
console.log('150 lifecycle iterations passed');
// 非安全上下文（纯 HTTP 局域网访问）没有 randomUUID，降级路径仍须产出服务端 uuid.UUID 可接受的票据。
const warns = [];
const insecureInvoke = vm.runInNewContext(`(${script})`, {
    window: {},
    crypto: { getRandomValues: crypto.webcrypto.getRandomValues.bind(crypto.webcrypto) },
    console: { info() {}, warn(...args) { warns.push(args); } },
    document,
});
const insecureRun = JSON.parse(insecureInvoke('begin')[0]);
assert.match(insecureRun.run_id, /^[0-9a-f]{32}$/);
assert.equal(insecureRun.run_id[12], '4');
assert.match(insecureRun.run_id[16], /^[89ab]$/);
assert.equal(warns.length, 1);
console.log('insecure-context fallback passed');

// 同一文件的重复 change 不应取消任务；换选择身份必须立即失效。
window.__mineruPdfPreview = { sourceId: "source-one", source: "/source.pdf" };
const activeSourceTicket = JSON.parse(invoke("begin")[0]);
assert.equal(activeSourceTicket.source_id, "source-one");
assert.ok(invoke("cancel_source", {path:"/source.pdf"}).every(value => value.__type__ === "update"));
window.__mineruPdfPreview.sourceId = "source-two";
assert.equal(invoke("cancel_source", {path:"/source.pdf"})[0], "");
