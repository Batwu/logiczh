// Invoke the controller's actual patched tool definitions, without model calls.
import assert from "node:assert/strict";
import { createAllToolDefinitions } from "./pi-mono/packages/coding-agent/dist/core/tools/index.js";

const {read, bash} = createAllToolDefinitions("/corpus");
const run = command => bash.execute("verify", {command});
const doc = process.argv[2];
assert.match(doc, /^Q[1-9][0-9]*\.txt$/);
assert.ok((await read.execute("verify", {path: doc})).content[0].text);
for (const path of ["/run/query/stdout.log", "/opt/dci/prompt.py", "/var/run/docker.sock"]) {
    await assert.rejects(read.execute("verify", {path}), /ENOENT/);
}
await run(`set -eu
test "$(pwd)" = /corpus
test "$(id -u)" = 10001
test -z "\${OPENAI_API_KEY-}"
test ! -e /run/query
test ! -e /var/run/docker.sock
test ! -e /work/marker
test ! -e /tmp/marker
test ! -w /corpus
test ! -w /corpus/${doc}
test ! -w /opt/dci
test "$(ls /sys/class/net)" = lo
python - <<'PY'
from pathlib import Path
Path("/work/marker").write_text("检索")
PY
rg '检索' /work/marker > /tmp/marker &
p=$!
python3 -c "print(123)" > /var/tmp/number
wait "$p"
ln -s /run/query/stdout.log /work/hidden`);
await assert.rejects(read.execute("verify", {path: "/work/hidden"}), /ENOENT/);
assert.equal((await read.execute("verify", {path: "/tmp/marker"})).content[0].text.trim(), "检索");
await Promise.all([70000, 250000].map(async size => {
    const output = await run(`python -c 'print(chr(120)*${size})'`);
    const file = output.details.fullOutputPath;
    assert.match(file, /^\/tmp\/pi-bash-[0-9a-f]+\.log$/);
    await run(`test "$(wc -c < '${file}')" -eq ${size + 1}`);
}));
