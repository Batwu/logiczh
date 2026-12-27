import { serve } from "./bridge.mjs";
import { readTool, bashTool } from "./pi-mono/packages/coding-agent/dist/core/tools/index.js";

serve({read: readTool, bash: bashTool});
