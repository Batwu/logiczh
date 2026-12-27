// Adapt only the compiled copies in the two images, never the checkouts.
import { readFileSync, writeFileSync } from "node:fs";

function waitForOutput(path, code) {
    // Pi resolves a Bash call immediately after end(). Under load the next
    // call can see a missing or partial file. Keep the upstream truncation.
    const start = ".then(({ exitCode }) => {";
    const end = "tempFileStream.end();";
    const trim = "chunksBytes > maxChunksBytes && chunks.length > 1";
    if (code.split(start).length !== 2 || code.split(end).length !== 3 || code.split(trim).length !== 2) {
        throw new Error("Unexpected Pi output stream handling");
    }
    writeFileSync(path, 'import { finished } from "node:stream/promises";\n' + code
        .replace("createWriteStream(tempFilePath);", 'createWriteStream(tempFilePath).on("error", reject);')
        // Dropping an entire large pipe chunk can leave less than 50 KiB,
        // hiding the saved path even though the output was truncated.
        .replace(trim, trim + " && chunksBytes - chunks[0].length > DEFAULT_MAX_BYTES")
        .replace(start, ".then(async ({ exitCode }) => {")
        .replace(end, "{ tempFileStream.end(); await finished(tempFileStream); }"));
}

for (const name of ["read", "bash"]) {
    const path = new URL(`./pi-mono/packages/coding-agent/dist/core/tools/${name}.js`, import.meta.url);
    const code = readFileSync(path, "utf8");
    if (process.argv[2] === "tools") {
        if (name === "bash") waitForOutput(path, code);
        continue;
    }
    // Keep Pi's metadata. Route the factory and its default instances.
    const factory = name === "read" ? "createReadToolDefinition" : "createBashToolDefinition";
    const signature = `export function ${factory}(cwd, options) {`;
    if (code.split(signature).length !== 2) throw new Error(`Unexpected Pi factory: ${factory}`);
    writeFileSync(path, code.replace(signature, `
import { remoteTool } from "../../../../../../bridge.mjs";
${signature}
    return { ...localDefinition(cwd, options), execute: remoteTool("${name}") };
}
function localDefinition(cwd, options) {`));
}
