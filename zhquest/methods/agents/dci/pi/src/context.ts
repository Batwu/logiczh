// DCI Pi level3 extracted from settings-manager.ts and agent-session.ts (upstream/LICENSE-PI).
import type { AgentMessage } from "@mariozechner/pi-agent-core";
import type { ToolResultEvent } from "@mariozechner/pi-coding-agent";
import { estimateToolResultChars, microCompact } from "./micro-compact.js";

export const L3 = { level: "level3", max_tool_chars: 20_000, compact_after_chars: 240_000, keep_turns: 12 } as const;

export function level3(messages: AgentMessage[]) {
    return estimateToolResultChars(messages) > L3.compact_after_chars ? microCompact(messages, L3.keep_turns) : messages;
}

export function truncateResult({ content, details, isError }: ToolResultEvent) {
    const size = content.reduce((sum, b) => sum + (b.type === "text" ? b.text.length : 0), 0);
    if (isError || size <= L3.max_tool_chars) return;
    const blocks: typeof content = [];
    let left: number = L3.max_tool_chars;
    for (const block of content) {
        if (block.type !== "text") blocks.push(block);
        else if (left > 0) {
            blocks.push(block.text.length <= left ? block : { type: "text", text: block.text.slice(0, left) });
            left -= block.text.length;
        }
    }
    blocks.push({ type: "text", text: `\n[...truncated, ${size - L3.max_tool_chars} chars omitted]` });
    return { content: blocks, details };
}
