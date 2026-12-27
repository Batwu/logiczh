import { lstatSync } from "node:fs";
import { dirname, basename, resolve } from "node:path";

// Only the host's flat, checked, read-only export is mounted at cwd.
export function corpusPath(cwd: string, path: string, allowRoot = false) {
    const target = resolve(cwd, path.replace(/^@/, ""));
    if (allowRoot && target === cwd) return cwd;
    if (dirname(target) !== cwd || !/^Q[1-9][0-9]*\.txt$/.test(basename(target))
        || !lstatSync(target).isFile()) throw new Error("Outside DCI corpus");
    return target;
}
