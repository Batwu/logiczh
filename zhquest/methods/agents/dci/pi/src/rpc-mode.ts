// Single-query subset of Pi rpc-mode.ts. Python owns deadlines, ranking and recording.
import { once } from "node:events";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentEvent } from "@mariozechner/pi-agent-core";
import { attachJsonlLineReader, serializeJsonLine } from "./jsonl.js";
import { createSession } from "./agent-session.js";

const agentDir = mkdtempSync(join(tmpdir(), "dci-"));
process.env.PI_CODING_AGENT_DIR = agentDir;
process.env.TMPDIR = agentDir;
process.once("SIGTERM", () => process.exit(143));
process.on("exit", () => rmSync(agentDir, { recursive: true, force: true }));
const session = await createSession(process.cwd(), agentDir, process.env.OPENAI_BASE_URL!,
    process.argv[2]);

async function output(value: object) {
    if (!process.stdout.write(serializeJsonLine(value))) await once(process.stdout, "drain");
}

// Await the underlying Pi agent listener so a slow reader cannot build a queue
// of full partial messages. message_end contains the actual tool response.
session.agent.subscribe(async (event: AgentEvent) => {
    switch (event.type) {
        case "message_update": {
            const delta = event.assistantMessageEvent;
            if (delta.type === "text_delta") {
                await output({ type: event.type, assistantMessageEvent: { type: delta.type, delta: delta.delta } });
            }
            break;
        }
        case "agent_start":
            await output({ type: event.type, systemPrompt: session.systemPrompt });
            break;
        case "agent_end": case "turn_start": case "turn_end":
            await output({ type: event.type });
            break;
        case "message_end": case "tool_execution_start":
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
