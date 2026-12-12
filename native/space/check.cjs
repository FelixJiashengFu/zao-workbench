// Exercise the shipped binary without network access or a Rust installation.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const file = process.argv[2] || path.join(__dirname,'../../app/static/space.wasm');
const mod = new WebAssembly.Module(fs.readFileSync(file));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const wasm = new WebAssembly.Instance(mod).exports;
assert.equal(wasm.reset(5),1);
[[0,1],[0,63],[1,63],[1,64],[2,128],[3,128],[4,2047]].forEach(([i,b])=>assert.equal(wasm.mark(i,b),1));
assert.equal(wasm.mark(0,2048),0);
assert.equal(wasm.similarity(0,1),1/3);
assert.equal(wasm.pick(0,5),4);
assert.deepEqual([0,1,2,3].map(wasm.selected),[0,2,4,1]);
assert.equal(wasm.reset(201),0);
