"""Run the unmodified DCI/Pi stack in a per-query macOS Seatbelt sandbox."""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .prompt import DCI_RUNNER_SHA256
from zhquest.methods.config import ROOT
from zhquest.io import file_sha

SANDBOX = "/usr/bin/sandbox-exec"

OFFICIAL_RUNNER = Path("scripts/bcplus_eval/run_bcplus_eval.py")
SYSTEM_READ = (
    "/bin", "/sbin", "/usr/bin", "/usr/sbin", "/usr/share", "/usr/lib",
    "/System", "/Library/Apple", "/private/etc", "/private/var/db/timezone",
    "/opt/homebrew/Cellar", "/opt/homebrew/opt", "/usr/local/Cellar", "/usr/local/opt",
)


def seatbelt_profile(read_dirs, executables, scratch):
    dirs = {Path(path).resolve() for path in (*SYSTEM_READ, *read_dirs, scratch)}
    files = {alias for path in map(Path, executables) for alias in (path.absolute(), path.resolve())}
    # Homebrew Node reads its OpenSSL configuration before starting Pi.
    for prefix in ("/opt/homebrew", "/usr/local"):
        for version in ("openssl@3", "openssl@4"):
            files.add(Path(prefix) / "etc" / version / "openssl.cnf")
    files.update(Path(path) for path in ("/dev/null", "/dev/urandom", "/dev/random"))
    parents = {parent for path in dirs | files for parent in path.parents}

    def rules(operation, kind, paths):
        return "\n".join(f"({operation} ({kind} {json.dumps(str(path), ensure_ascii=False)}))"
                         for path in sorted(paths))

    return "\n".join([
        "(version 1)", "(deny default)", '(import "system.sb")',
        "(allow process-exec* process-fork sysctl-read)",
        # The official Pi RPC client terminates its child on normal shutdown.
        "(allow signal (target children))",
        "(allow network-outbound)", "(allow mach-lookup)",
        rules("allow file-read* file-map-executable", "subpath", dirs),
        rules("allow file-read* file-map-executable", "literal", files),
        rules("allow file-read-metadata file-test-existence", "literal", parents),
        rules("allow file-write*", "subpath", [scratch.resolve()]),
        '(allow file-write-data (literal "/dev/null"))',
    ])


def prepare_font_cache(python, directory):
    """Build once with the same Matplotlib version used by the native runner."""
    directory.mkdir(parents=True, exist_ok=True)
    version = subprocess.check_output(
        [str(python), "-I", "-B", "-c",
         "from matplotlib import font_manager as fm; print(fm.FontManager.__version__)"],
        env={"PATH": os.defpath, "MPLCONFIGDIR": str(directory)}, text=True,
    ).strip()
    cache = directory / f"fontlist-v{version}.json"
    if not cache.is_file():
        raise RuntimeError(f"Matplotlib did not create the font cache at {cache}")
    return cache


@dataclass(frozen=True)
class MacOSRuntime:
    dci: Path
    pi: Path
    venv: Path
    python_base: Path
    executables: tuple[Path, ...]
    font_cache: Path | None = None

    @property
    def python(self):
        return self.venv / "bin" / "python"

    @classmethod
    def load(cls, config):
        dci = ROOT / "external" / f"DCI-Agent-Lite-{config['dci_revision']}"
        pi = ROOT / "external" / f"pi-mono-{config['pi_revision']}"
        venv = ROOT / ".cache" / "dci" / "native-python"
        entry = dci / OFFICIAL_RUNNER
        if not entry.is_file() or file_sha(entry) != DCI_RUNNER_SHA256:
            raise RuntimeError("The pinned DCI IR runner is missing or changed")
        cli = pi / "packages" / "coding-agent" / "dist" / "cli.js"
        python = venv / "bin" / "python"
        if not python.is_file() or not (venv / "bin" / "dci-agent-lite").is_file() or not cli.is_file():
            raise RuntimeError("Prepare the native DCI Python environment and build Pi as shown in REPRODUCE.md")
        executables = tuple(shutil.which(name) for name in ("uv", "node", "rg"))
        if not all(executables):
            raise RuntimeError("The macOS DCI backend needs uv, node and ripgrep on PATH")
        prefix = subprocess.check_output(
            [str(python), "-I", "-c", "import sys; print(sys.base_prefix)"], text=True,
        ).strip()
        font_cache = prepare_font_cache(python, venv.parent / "matplotlib")
        return cls(dci, pi, venv, Path(prefix), tuple(Path(path) for path in executables), font_cache)

    def manifest(self):
        return {"backend": "macos", "python_base": str(self.python_base),
                "executables": {path.name: file_sha(path) for path in self.executables}}

    def command(self, scratch, corpus_dir, arguments):
        return sandbox_command(
            scratch, corpus_dir, [self.dci, self.pi, self.venv, self.python_base],
            [self.python, *self.executables], arguments,
        )

    def environment(self, scratch):
        env = scratch_environment(scratch)
        mpl = scratch / "tmp" / "mpl"
        if self.font_cache:
            mpl.mkdir(exist_ok=True)
            shutil.copyfile(self.font_cache, mpl / self.font_cache.name)
        env.update({
            "PATH": os.pathsep.join(dict.fromkeys([*(str(p.parent) for p in self.executables),
                                                  "/usr/bin", "/bin", "/usr/sbin", "/sbin"])),
            "UV_NO_SYNC": "1", "UV_OFFLINE": "1", "UV_PROJECT_ENVIRONMENT": str(self.venv),
            "NODE_OPTIONS": "--use-bundled-ca",
            "UV_CACHE_DIR": str(scratch / "tmp" / "uv"), "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1", "MPLCONFIGDIR": str(mpl),
            "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", ""),
        })
        return env


def sandbox_command(scratch, corpus_dir, runtime_dirs, executables, arguments):
    profile = scratch / "seatbelt.sb"
    profile.write_text(seatbelt_profile([corpus_dir, *runtime_dirs], executables, scratch), encoding="utf-8")
    return [SANDBOX, "-f", str(profile), *map(str, arguments)]


def scratch_environment(scratch):
    home, temp = scratch / "home", scratch / "tmp"
    home.mkdir(exist_ok=True)
    temp.mkdir(exist_ok=True)
    return {"HOME": str(home), "TMPDIR": str(temp), "PATH": "/usr/bin:/bin",
            "LANG": "en_US.UTF-8"}


def run_native(command, *, cwd, env, timeout, stdout, stderr):
    with subprocess.Popen(command, cwd=cwd, env=env, stdout=stdout, stderr=stderr,
                          start_new_session=True) as process:
        try:
            return process.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise


def verify_sandbox(scratch, corpus_dir, probe_doc, private_files, runtime=None):
    """Verify real file access from Bash and its children without invoking a model."""
    link = scratch / "qrel-link"
    link.symlink_to(private_files[0])
    protected = [*private_files, link]
    for path in private_files:
        volume_alias = Path("/System/Volumes/Data") / path.resolve().relative_to("/")
        if volume_alias.is_file():
            protected.append(volume_alias)
    script = """
set -eu
doc="$1"
errors="$2"
shift 2
/usr/bin/head -c 1 "$doc" >/dev/null
/bin/sleep 3 &
child=$!
kill -TERM "$child"
wait "$child" 2>/dev/null && exit 33
test "$?" -eq 143
for private_path in "$@"; do
    if /usr/bin/head -c 1 "$private_path" >/dev/null 2>"$errors"; then exit 31; fi
    /usr/bin/grep -Eq 'Operation not permitted|Permission denied' "$errors"
done
if ( : >>"$doc" ) 2>"$errors"; then exit 32; fi
/usr/bin/grep -Eq 'Operation not permitted|Permission denied' "$errors"
"""
    args = ["/bin/bash", "--noprofile", "--norc", "-c", script, "--",
            probe_doc, scratch / "expected-denial.log", *protected]
    if runtime:
        command = runtime.command(scratch, corpus_dir, args)
        env = runtime.environment(scratch)
        env.pop("OPENAI_API_KEY", None)
    else:
        command = sandbox_command(scratch, corpus_dir, [], [], args)
        env = scratch_environment(scratch)
    completed = subprocess.run(
        command, cwd=corpus_dir, env=env, text=True, capture_output=True, timeout=20,
    )
    if completed.returncode:
        raise RuntimeError(f"macOS sandbox verification failed ({completed.returncode}): {completed.stderr.strip()}")


def check_macos():
    if sys.platform != "darwin" or not Path(SANDBOX).is_file():
        raise RuntimeError("The native DCI backend needs macOS with /usr/bin/sandbox-exec")
