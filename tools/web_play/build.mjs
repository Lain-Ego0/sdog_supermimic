// Copyright (c) 2026-2027 zh
/**
 * 内容：用 esbuild 把浏览器入口打包成 dist/bundle.js（ESM），不改动依赖的 wasm 资源路径。
 *
 * 用法：
 *     node build.mjs
 */

import { build } from "esbuild";

await build({
  entryPoints: ["src/main.js"],
  bundle: true,
  format: "esm",
  outfile: "dist/bundle.js",
  target: ["es2022"],
  platform: "browser",
  // Emscripten 胶水里 `if (ENVIRONMENT_IS_NODE) await import("module")` 只在 Node 分支执行。
  external: ["module"],
  sourcemap: true,
  logLevel: "info",
});
