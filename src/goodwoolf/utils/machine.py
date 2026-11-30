#!/usr/bin/env python3
"""Podman machine and container helpers."""

from pathlib import Path
import subprocess

DEFAULT_MACHINE_NAME = "goodwoolf-machine"
DEFAULT_CONNECTION_NAME = "goodwoolf-machine"
DEFAULT_CONTAINER_NAME = "goodwoolf"
DEFAULT_IMAGE = "localhost/goodwoolf:latest"  # tag given to the image built from the Dockerfile
DEFAULT_DOCKERFILE = "Dockerfile"
DEFAULT_CONTAINER_DIR = "/workspace"


def run_podman(*args, check=True, capture_output=False):
    command = ["podman", *[str(arg) for arg in args]]
    print(" ".join(command))
    return subprocess.run(command, check=check, capture_output=capture_output, text=True)


def machine_create(cpus=None, mem=None, disk=None, size=None):
    args = ["machine", "init"]
    if cpus is not None:
        args.extend(["--cpus", cpus])
    if mem is not None:
        args.extend(["--memory", mem * 1024])
    if size is not None:
        args.extend(["--swap", size * 1024])
    if disk is not None:
        args.extend(["--disk-size", disk])
    args.append(DEFAULT_MACHINE_NAME)
    run_podman(*args)


def machine_start():
    run_podman("machine", "start", DEFAULT_MACHINE_NAME)


def machine_stop():
    run_podman("machine", "stop", DEFAULT_MACHINE_NAME)


def machine_shell():
    run_podman("machine", "ssh", DEFAULT_MACHINE_NAME)


def machine_remove():
    run_podman("machine", "rm", "-f", DEFAULT_MACHINE_NAME)


def image_build(dockerfile=None, context=None, image=None, no_cache=False):
    """Build the image inside the podman machine from a Dockerfile.

    The build context (default: current directory) is uploaded to the VM,
    so keep it small with a .dockerignore.
    """
    if context is None:
        context = Path.cwd()
    context = Path(context)
    if dockerfile is None:
        dockerfile = context / DEFAULT_DOCKERFILE
    dockerfile = Path(dockerfile)
    if not dockerfile.is_file():
        raise FileNotFoundError(f"Dockerfile not found: {dockerfile}")
    if image is None:
        image = DEFAULT_IMAGE

    args = ["--connection", DEFAULT_CONNECTION_NAME, "build", "--tag", image, "--file", dockerfile]
    if no_cache:
        args.append("--no-cache")
    args.append(context)
    run_podman(*args)
    return image


def image_remove(image=None):
    if image is None:
        image = DEFAULT_IMAGE
    run_podman("--connection", DEFAULT_CONNECTION_NAME, "rmi", "-f", image)


def container_create(host_dir=None, container_dir=None, work_dir=None, image=None):
    """Create the container from an existing image (build it first with image_build)."""
    if host_dir is None:
        host_dir = Path.home() / ".goodwoolf"
    if container_dir is None:
        container_dir = DEFAULT_CONTAINER_DIR
    if work_dir is None:
        work_dir = DEFAULT_CONTAINER_DIR
    if image is None:
        image = DEFAULT_IMAGE
    host_dir = Path(host_dir).expanduser()
    host_dir.mkdir(parents=True, exist_ok=True)

    exists = run_podman(
        "--connection", DEFAULT_CONNECTION_NAME, "image", "exists", image, check=False
    )
    if exists.returncode != 0:
        raise RuntimeError(f"Image '{image}' not found. Build it first with image_build().")

    args = ["--connection", DEFAULT_CONNECTION_NAME, "create"]
    args.extend(
        [
            "--userns=keep-id",
            "--name",
            DEFAULT_CONTAINER_NAME,
            "--volume",
            f"{host_dir}:{container_dir}",
            "--workdir",
            work_dir,
        ]
    )
    args.extend(["--tty", "--interactive", image])
    run_podman(*args)


def container_start():
    run_podman("--connection", DEFAULT_CONNECTION_NAME, "start", DEFAULT_CONTAINER_NAME)


def container_stop():
    run_podman("--connection", DEFAULT_CONNECTION_NAME, "stop", DEFAULT_CONTAINER_NAME)


def container_shell(user=None):
    result = run_podman(
        "--connection",
        DEFAULT_CONNECTION_NAME,
        "inspect",
        "--format",
        "{{.State.Running}}",
        DEFAULT_CONTAINER_NAME,
        check=False,
        capture_output=True,
    )
    if result.stdout.strip() != "true":
        run_podman("--connection", DEFAULT_CONNECTION_NAME, "start", DEFAULT_CONTAINER_NAME)
    args = ["--connection", DEFAULT_CONNECTION_NAME, "exec"]
    if user is not None:
        args.extend(["--user", user])
    args.extend(["-it", DEFAULT_CONTAINER_NAME, "bash"])
    run_podman(*args)


def container_remove():
    run_podman("--connection", DEFAULT_CONNECTION_NAME, "rm", "-f", DEFAULT_CONTAINER_NAME)
