// Patch only the image copies of the pinned Pi build.
import { readFileSync, writeFileSync } from "node:fs";

const tools = new URL("./pi-mono/packages/coding-agent/dist/core/tools/", import.meta.url);
if (process.argv[2] === "tools") {
    // A pattern beginning with "-" must remain a pattern, never an rg option.
    const path = new URL("grep.js", tools);
    const code = readFileSync(path, "utf8");
    const args = "args.push(pattern, searchPath);";
    if (code.split(args).length !== 2) throw new Error("Unexpected Pi grep arguments");
    writeFileSync(path, code.replace(args, 'args.push("--", pattern, searchPath);'));
} else {
    // Preserve the official schemas and descriptions for both tool factories.
    for (const name of ["read", "grep"]) {
        const path = new URL(name + ".js", tools);
        const code = readFileSync(path, "utf8");
        const factory = name === "read" ? "createReadToolDefinition" : "createGrepToolDefinition";
        const signature = `export function ${factory}(cwd, options) {`;
        if (code.split(signature).length !== 2) throw new Error(`Unexpected Pi factory: ${factory}`);
        writeFileSync(path, code.replace(signature, `
import { remoteTool } from "../../../../../../bridge.mjs";
${signature}
    return { ...localDefinition(cwd, options), execute: remoteTool("${name}") };
}
function localDefinition(cwd, options) {`));
    }
}
