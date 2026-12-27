import { createReadToolDefinition } from "@mariozechner/pi-coding-agent";
import { corpusPath } from "./paths.js";

export function readTool(cwd: string): ReturnType<typeof createReadToolDefinition> {
    const read = createReadToolDefinition(cwd);
    return {
        ...read,
        execute(id, input, ...rest) {
            return read.execute(id, { ...input, path: corpusPath(cwd, input.path) }, ...rest);
        },
    };
}
