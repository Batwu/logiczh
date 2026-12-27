// Exercise the actual Pi factories and worker without a model request.
import assert from "node:assert/strict";
import { remoteTool } from "./bridge.mjs";
import { createAllToolDefinitions } from "./pi-mono/packages/coding-agent/dist/core/tools/index.js";

const {read, grep} = createAllToolDefinitions("/corpus");
const doc = process.argv[2];
assert.match(doc, /^Q[1-9][0-9]*\.txt$/);
const [file, match] = await Promise.all([
    read.execute("read", {path: doc, limit: 1}),
    grep.execute("grep", {pattern: "^.", glob: doc, limit: 1}),
]);
assert.ok(file.content[0].text);
assert.ok(match.content[0].text.includes(doc + ":"));
const literal = await grep.execute("literal", {pattern: "--version", literal: true, path: doc});
assert.doesNotMatch(literal.content[0].text, /^ripgrep /);
for (const path of ["/run/query/stdout.log", "/proc/self/environ", "/var/run/docker.sock", "../etc/passwd", "/tmp"]) {
    await assert.rejects(read.execute("read", {path}), /Outside DCI corpus/);
    await assert.rejects(grep.execute("grep", {path, pattern: "."}), /Outside DCI corpus/);
}
for (const tool of ["bash", "write", "edit", "find", "ls"]) {
    await assert.rejects(remoteTool(tool)("blocked", {}), /Unknown DCI tool/);
}
