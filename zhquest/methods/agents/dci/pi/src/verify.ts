// Exercise the same registered Pi tools as live runs, without making a request.
import assert from "node:assert/strict";
import { constants, accessSync } from "node:fs";
import { VERSION } from "@mariozechner/pi-coding-agent";
import { createSession } from "./agent-session.js";
import { L3 } from "./context.js";

const doc = process.argv[2];
const cwd = process.cwd();
assert.match(doc, /^Q[1-9][0-9]*\.txt$/);
assert.throws(() => accessSync(cwd, constants.W_OK));
const session = await createSession(cwd, "/tmp/verify", "https://invalid.invalid", process.argv[3]);
const [read, grep] = session.agent.state.tools;
const file = await read.execute("read", { path: doc, limit: 1 });
const match = await grep.execute("grep", { pattern: "^.", glob: doc, limit: 1 });
assert.ok(file.content[0]?.type === "text" && file.content[0].text);
assert.ok(match.content[0]?.type === "text" && match.content[0].text.includes(doc + ":"));
const literal = await grep.execute("literal", { pattern: "--version", literal: true, path: doc });
assert.doesNotMatch(JSON.stringify(literal), /ripgrep [0-9]/);
for (const path of ["../qrels/test.parquet", "/proc/self/environ", "/tmp", "/etc/passwd"]) {
    for (const tool of [read, grep]) {
        await assert.rejects(async () => tool.execute("blocked", { path, pattern: "." }), /Outside DCI corpus/);
    }
}
const model = session.model!;
console.log(JSON.stringify({
    pi_version: VERSION, provider: model.provider, model: model.id, pi_thinking_level: session.thinkingLevel,
    tools: session.getActiveToolNames(), context: L3, context_window: model.contextWindow,
    model_max_tokens: model.maxTokens,
}));
session.dispose();
