import { networkInterfaces } from "node:os";
import { accessSync, constants, existsSync } from "node:fs";
import { serve } from "./bridge.mjs";
import { readTool, grepTool } from "./pi-mono/packages/coding-agent/dist/core/tools/index.js";

// Fail closed if the worker was accidentally given controller privileges.
if (process.getuid() === 0 || process.env.OPENAI_API_KEY || existsSync("/run/query") ||
    existsSync("/var/run/docker.sock") || Object.keys(networkInterfaces()).some(name => name !== "lo")) {
    throw new Error("Invalid DCI worker isolation");
}
try {
    accessSync("/corpus", constants.W_OK);
    throw new Error("Writable DCI corpus");
} catch (error) {
    if (error.code !== "EROFS" && error.code !== "EACCES") throw error;
}
serve({read: readTool, grep: grepTool});
