"""One offline Pi tool process and a separate model controller per DCI query."""
from contextlib import contextmanager
import json
import os
import shutil
import subprocess
import time
from uuid import uuid4

DOCKER_RUN = [
    "docker", "run", "--init", "--pull", "never", "--read-only",
    "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
]


def docker_images(config, controller, tools):
    if not shutil.which("docker"):
        raise RuntimeError("DCI requires Docker with Linux containers. See REPRODUCE.md.")
    images = {}
    for role, tag in (("controller", controller), ("tools", tools)):
        info, = json.loads(subprocess.check_output(["docker", "image", "inspect", tag]))
        labels = info["Config"]["Labels"] or {}
        if labels.get("org.zhquest.dci.role") != role or any(
            labels.get(f"org.zhquest.{source}.revision") != config[f"{source}_revision"]
            for source in ("dci", "pi")
        ):
            raise ValueError(f"Rebuild the {role} image {tag} from the pinned sources")
        images[role] = info["Id"]
    return images


@contextmanager
def volume(prefix):
    name = f"zhquest-{prefix}-{uuid4().hex}"
    # The socket directory must not double as unbounded writable disk space.
    options = (["--opt", "type=tmpfs", "--opt", "device=tmpfs",
                "--opt", "o=size=1m,uid=10001,gid=10001,mode=0755,nosuid,nodev"]
               if prefix == "ipc" else [])
    subprocess.run(["docker", "volume", "create", *options, name], check=True, stdout=subprocess.DEVNULL, timeout=30)
    try:
        yield name
    finally:
        subprocess.run(["docker", "volume", "rm", name], check=True, stdout=subprocess.DEVNULL, timeout=30)


@contextmanager
def corpus_volume(folder, tools_image, documents):
    # Cross the host/VM filesystem boundary just once per run. Do not expose
    # the export directory or any host path to model-generated commands.
    with volume("corpus") as name:
        subprocess.run([
            *DOCKER_RUN, "--rm", "-i", "--network", "none", "--user", "10001:10001",
            "--mount", f"type=bind,source={folder},target=/source,readonly",
            "--mount", f"type=volume,source={name},target=/corpus",
            tools_image, "python3", "-c",
            "from pathlib import Path\nimport re, shutil, sys\n"
            "for line in sys.stdin:\n"
            "    doc = Path('/source') / (line.strip() + '.txt')\n"
            "    if not re.fullmatch(r'Q[1-9][0-9]*', line.strip()) or doc.is_symlink() or not doc.is_file():\n"
            "        raise ValueError(f'Invalid corpus export: {doc}')\n"
            "    shutil.copyfile(doc, Path('/corpus') / doc.name)\n",
        ], input="".join(doc["id"] + "\n" for doc in documents), text=True, check=True)
        yield name


def execute(images, corpus, folder, command, config, *, verify=False):
    """Share only a private Unix socket. Never evaluate tool arguments on the host."""
    limits = config["tool_limits"]
    name = "zhquest-dci-" + uuid4().hex
    worker = name + "-tools"
    deadline = time.monotonic() + (90 if verify else config["timeout_seconds"])
    scratch = f"rw,nosuid,nodev,size={limits['scratch_mb']}m"
    with volume("ipc") as ipc, (folder / "stdout.log").open("wb") as out, (folder / "stderr.log").open("wb") as err:
        tool_command = [
            *DOCKER_RUN, "--detach", "--name", worker, "--network", "none", "--user", "10001:10001",
            "--cpus", str(limits["cpus"]), "--memory", f"{limits['memory_mb']}m",
            "--pids-limit", str(limits["pids"]), "--workdir", "/corpus",
            # Docker clients may otherwise inject authenticated proxy URLs.
            *[flag for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "FTP_PROXY", "NO_PROXY")
              for spelling in (key, key.lower()) for flag in ("--env", spelling + "=")],
            "--tmpfs", f"/tmp:{scratch},mode=1777",
            "--tmpfs", f"/work:{scratch},mode=0700,uid=10001,gid=10001",
            "--mount", f"type=volume,source={corpus},target=/corpus,readonly",
            "--mount", f"type=volume,source={ipc},target=/bridge",
            images["tools"],
        ]
        controller = [
            *DOCKER_RUN, "--name", name, "--user", f"{os.getuid()}:{os.getgid()}",
            "--tmpfs", "/tmp:rw,nosuid,nodev,mode=1777",
            "--mount", f"type=volume,source={ipc},target=/bridge,readonly",
            "--mount", f"type=bind,source={folder},target=/run/query",
            *(["--network", "none", "--env", "OPENAI_API_KEY=verification-only"] if verify
              else ["--env", "OPENAI_API_KEY"]),
            images["controller"], *command,
        ]
        try:
            for cmd in (tool_command, controller):
                result = subprocess.run(cmd, stdout=out, stderr=err, timeout=max(0, deadline - time.monotonic()))
                if result.returncode:
                    return result.returncode
            # Pi can finish after a tool error. A dead worker (e.g. OOM) is
            # an infrastructure failure, not a legitimate empty retrieval.
            state = subprocess.run(["docker", "inspect", "--format", "{{.State.Running}}", worker],
                                   stdout=subprocess.PIPE, stderr=err, timeout=30)
            if state.returncode or state.stdout.strip() != b"true":
                err.write(b"DCI tool container stopped before the controller finished\n")
                return 1
            return 0
        finally:
            # Also reap the detached worker on timeout or launch failure.
            subprocess.run(["docker", "rm", "-f", name, worker], stdout=subprocess.DEVNULL, stderr=err, timeout=30)


def verify_sandbox(images, corpus, folder, config, document):
    # Repeating the same test in a fresh pair detects cross-query scratch reuse.
    for _ in range(2):
        code = execute(images, corpus, folder, ["node", "verify.mjs", document], config, verify=True)
        if code:
            raise RuntimeError(f"DCI Docker isolation check failed: {(folder / 'stderr.log').read_text()[-3000:]}")
