// Pi's AgentSession owns the system prompt, parallel tool loop and streaming provider.
// Only the DCI level3 hooks and two C-SCIR tool definitions are registered.
import {
    AuthStorage, createAgentSession, DefaultResourceLoader, ModelRegistry,
    SessionManager, SettingsManager, type ExtensionFactory,
} from "@mariozechner/pi-coding-agent";
import type { Model } from "@mariozechner/pi-ai";
import { level3, truncateResult } from "./context.js";
import { grepTool } from "./tools/grep.js";
import { readTool } from "./tools/read.js";

export type RequestSettings = { model: string; max_tokens: number; thinking: string };

export async function createSession(cwd: string, agentDir: string, baseUrl: string, id: string,
                                    recordRequest?: (settings: RequestSettings) => void) {
    const dci: ExtensionFactory = (pi) => {
        pi.on("tool_result", truncateResult);
        pi.on("context", ({ messages }) => ({ messages: level3(messages) }));
        pi.on("before_provider_request", ({ payload }) => {
            // Observe the SDK's final token budget without overriding it or recording any messages.
            const request = { ...payload as { model: string; max_tokens: number }, thinking: { type: "disabled" } };
            recordRequest?.({ model: request.model, max_tokens: request.max_tokens, thinking: request.thinking.type });
            return request;
        });
    };
    const provider = "deepseek";
    const authStorage = AuthStorage.inMemory();
    authStorage.setRuntimeApiKey(provider, process.env.OPENAI_API_KEY || "");
    const modelRegistry = ModelRegistry.inMemory(authStorage);
    const model: Model<"openai-completions"> = {
        provider, api: "openai-completions", id, name: id, baseUrl,
        input: ["text"], reasoning: true, contextWindow: 1_000_000, maxTokens: 65_536,
        compat: { supportsDeveloperRole: false, supportsStore: false, maxTokensField: "max_tokens" },
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    };
    const settingsManager = SettingsManager.inMemory();
    const resourceLoader = new DefaultResourceLoader({
        cwd, agentDir, settingsManager, extensionFactories: [dci],
        noExtensions: true, noSkills: true, noPromptTemplates: true, noThemes: true,
        agentsFilesOverride: () => ({ agentsFiles: [] }),
    });
    await resourceLoader.reload();
    const tools = [readTool(cwd), grepTool(cwd)];
    const { session, extensionsResult } = await createAgentSession({
        cwd, agentDir, model, authStorage, modelRegistry, resourceLoader, settingsManager,
        thinkingLevel: "off", sessionManager: SessionManager.inMemory(cwd),
        tools: [], customTools: tools.map(({ renderCall, renderResult, ...tool }) => tool),
    });
    if (extensionsResult.errors.length || session.getActiveToolNames().join() !== tools.map(t => t.name).join()) {
        throw new Error("Unable to activate the DCI read/grep profile");
    }
    return session;
}
