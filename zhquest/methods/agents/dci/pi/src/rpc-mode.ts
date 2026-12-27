// Single-query subset of Pi rpc-mode.ts. Python owns deadlines, ranking and recording.
import { once } from "node:events";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentEvent } from "@mariozechner/pi-agent-core";
import { attachJsonlLineReader, serializeJsonLine } from "./jsonl.js";
import { createSession, type RequestSettings } from "./agent-session.js";

const agentDir = mkdtempSync(join(tmpdir(), "dci-"));
process.env.PI_CODING_AGENT_DIR = agentDir;
process.env.TMPDIR = agentDir;
process.once("SIGTERM", () => process.exit(143));
process.on("exit", () => rmSync(agentDir, { recursive: true, force: true }));
let requestSettings: RequestSettings | undefined;
const session = await createSession(process.cwd(), agentDir, process.env.OPENAI_BASE_URL!,
    process.argv[2], settings => { requestSettings = settings; });

async function output(value: object) {
    if (!process.stdout.write(serializeJsonLine(value))) await once(process.stdout, "drain");
}

// Send completed messages only. Keep backpressure for large tool results.
session.agent.subscribe(async (event: AgentEvent) => {
    switch (event.type) {
        case "agent_start":
            await output({ type: event.type, systemPrompt: session.systemPrompt });
            break;
        case "agent_end": case "turn_start":
            await output({ type: event.type });
            break;
        case "message_end":
            if (event.message.role === "assistant") {
                await output({ ...event, request_settings: requestSettings });
                requestSettings = undefined;
            } else {
                await output(event);
            }
            break;
        case "tool_execution_start":
            await output(event);
            break;
        case "tool_execution_end":
            await output({ type: event.type, toolCallId: event.toolCallId, toolName: event.toolName, isError: event.isError });
    }
});

let started = false;
async function command(line: string) {
    const { id, type, message } = JSON.parse(line);
    if (type === "abort") {
        await session.abort();
        return;
    }
    if (type !== "prompt" || started) throw new Error("Expected one RPC prompt");
    started = true;
    await output({ type: "response", id, command: type, success: true });
    await session.prompt(message, { source: "rpc" });
}

attachJsonlLineReader(process.stdin, line => {
    command(line).catch(error => {
        console.error(error);
        process.exit(1);
    });
});
process.stdin.on("end", async () => {
    await session.abort();
    session.dispose();
    process.exit(0);
});
