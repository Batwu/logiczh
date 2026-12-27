// One connection per call. Only the offline worker imports the unmodified Pi
// tools. The controller never executes a model command or opens a model path.
import { connect, createServer } from "node:net";
import { chmodSync } from "node:fs";
import { createInterface } from "node:readline";
import { setTimeout as delay } from "node:timers/promises";

const socket = "/bridge/tools.sock";

export function remoteTool(name, path = socket) {
    return async (id, args, signal, onUpdate) => {
        // Docker starts the two processes independently. Retry only before
        // sending a request, never after a command might have executed.
        for (let attempt = 0; ; attempt++) {
            signal?.throwIfAborted();
            const client = connect({path, signal});
            try {
                const lines = createInterface({input: client, crlfDelay: Infinity});
                client.once("connect", () => client.write(JSON.stringify({name, id, args}) + "\n"));
                for await (const line of lines) {
                    const item = JSON.parse(line);
                    if (item.error !== undefined) throw new Error(item.error);
                    if (item.result) return item.result;
                    onUpdate?.(item.update);
                }
                throw new Error("DCI worker disconnected");
            } catch (error) {
                if (!["ENOENT", "ECONNREFUSED"].includes(error.code) || attempt >= 100) throw error;
                await delay(100, undefined, {signal});
            } finally {
                client.destroy();
            }
        }
    };
}

export function serve(tools, path = socket) {
    const server = createServer(client => {
        const abort = new AbortController();
        client.on("error", () => client.destroy());
        client.once("close", () => abort.abort());
        const lines = createInterface({input: client, crlfDelay: Infinity});
        lines.once("line", async line => {
            try {
                const {name, id, args} = JSON.parse(line);
                if (name !== "read" && name !== "bash") throw new Error("Unknown DCI tool");
                const update = value => client.write(JSON.stringify({update: value}) + "\n");
                const result = await tools[name].execute(id, args, abort.signal, update);
                client.end(JSON.stringify({result}) + "\n");
            } catch (error) {
                client.end(JSON.stringify({error: error.message}) + "\n");
            }
        });
    });
    return server.listen(path, () => chmodSync(path, 0o666));
}
