// DCI Pi level3 extracted from settings-manager.ts and agent-session.ts (upstream/LICENSE-PI).
import type { AgentMessage } from "@mariozechner/pi-agent-core";
import type { ToolResultEvent } from "@mariozechner/pi-coding-agent";
import { estimateToolResultChars, microCompact } from "./micro-compact.js";

export function level3(messages: AgentMessage[]) {
    return estimateToolResultChars(messages) > 240_000 ? microCompact(messages, 12) : messages;
}

export function truncateResult({ content, details, isError }: ToolResultEvent) {
    const size = content.reduce((sum, b) => sum + (b.type === "text" ? b.text.length : 0), 0);
    if (isError || size <= 20_000) return;
    const blocks: typeof content = [];
    let left = 20_000;
    for (const block of content) {
        if (block.type !== "text") blocks.push(block);
        else if (left > 0) {
            blocks.push(block.text.length <= left ? block : { type: "text", text: block.text.slice(0, left) });
            left -= block.text.length;
        }
    }
    blocks.push({ type: "text", text: `\n[...truncated, ${size - 20_000} chars omitted]` });
    return { content: blocks, details };
}
