# Exav Office preview patches

Vite uses these modules with [Exav 0.0.4](https://github.com/sylvinus/exav/tree/dd9df445fc82dce48c912299a335c11d9a47b2b5).
The npm package supplies the original WASM bindings, relative imports,
[license and notices](../../../mineru_webui/resources/office_preview/licenses/@exav/viewer/).
The WebUI wheel contains only the bundled runtime assets. Normal WebUI builds need no Rust toolchain.

| Module | Change | Source |
| --- | --- | --- |
| slides | Preserve rotation after a single flip in legacy PPT and DPS | [#25](https://github.com/sylvinus/exav/pull/25) · [patch](ppt-flips.patch) |
| docs | Preserve DOC symbols and skip RTF author metadata | [#26](https://github.com/sylvinus/exav/pull/26), [#29](https://github.com/sylvinus/exav/pull/29) · [patch](docs-and-sheets.patch) |
| sheets | Read images split across XLS drawing records | [#27](https://github.com/sylvinus/exav/pull/27) · [patch](docs-and-sheets.patch) |
| renderer.js | Skip hidden sheet tabs and preserve source sheet indices | [#28](https://github.com/sylvinus/exav/pull/28) · [patch](hidden-sheets.patch) |

The [viewer entry point](../../viewer.jsx) opts into `hiddenSheetMode: "skip"`. This affects
navigation only. Hidden sheets remain in the uploaded file.

## Regenerate the vendored modules

Use a fresh checkout of the linked Exav revision, Rust 1.100.0 with the wasm32-unknown-unknown target,
wasm-bindgen-cli 0.2.129 and Binaryen 134 (version_134.a). Start at the MinerU root with the frontend
dependencies installed. Check that the generated bindings still match the npm package.

~~~bash
set -eu
vendor="$PWD/webui/frontend/vendor/exav-0.0.4"
bindings="$PWD/webui/frontend/node_modules/@exav/viewer/wasm"
cd /path/to/exav
git apply "$vendor"/*.patch
cd crates/exav-viewer
export RUSTFLAGS="$(../../scripts/build-flags.sh)"
for feat in docs sheets slides; do
  cargo rustc --locked --release --target wasm32-unknown-unknown --no-default-features \
    --features "$feat" --crate-type cdylib -- -C "link-arg=--max-memory=$(node scripts/wasm-modules.mjs cap "$feat")"
  name=exav_viewer_$feat
  wasm-bindgen target/wasm32-unknown-unknown/release/exav_viewer.wasm \
    --target web --out-dir target/office --out-name "$name"
  module=target/office/${name}_bg.wasm
  wasm-opt -Oz --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
    --enable-mutable-globals --enable-reference-types --enable-multivalue "$module" -o "$module"
  cmp "target/office/$name.js" "$bindings/$name.js"
done
node scripts/check-wasm-imports.mjs target/office
python3 -I ../../scripts/check-build-paths.py target/office
cp -R "$bindings" wasm
npm ci --ignore-scripts
node_modules/.bin/tsc -p tsconfig.build.json
node_modules/.bin/vitest run ts/office/renderer-raster.test.ts
cp target/office/*_bg.wasm dist/office/renderer.js "$vendor/"
~~~

Rebuild the [WebUI assets](../../../README.md#browser-assets) and check the affected files in the
browser. When upgrading Exav, remove the overrides and corresponding asset comparisons for changes
included upstream. Keep the offline MathJax integration and verify sheet selection across hidden tabs.
