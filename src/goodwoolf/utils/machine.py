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

SWAP_SCRIPT = """\
set -euo pipefail
if swapon --show=NAME --noheadings | grep -q /var/swapfile; then
    echo "Swap already active on /var/swapfile"
    swapon --show
    exit 0
fi
FS_TYPE=$(df -T /var | awk 'NR==2 {print $2}')
echo "Detected /var filesystem: $FS_TYPE"
if [ ! -f /var/swapfile ]; then
    if [ "$FS_TYPE" = "btrfs" ]; then
        btrfs filesystem mkswapfile --size __SWAP_GIB__g /var/swapfile
    else
        fallocate -l __SWAP_GIB__G /var/swapfile
        chmod 600 /var/swapfile
        mkswap /var/swapfile
    fi
fi
swapon /var/swapfile
grep -q '/var/swapfile' /etc/fstab || echo '/var/swapfile none swap sw 0 0' >> /etc/fstab
swapon --show
"""


def run_podman(*args, check=True, capture_output=False, input=None):
    command = ["podman", *[str(arg) for arg in args]]
    print(" ".join(command))
    return subprocess.run(
        command, check=check, capture_output=capture_output, text=True, input=input
    )


def machine_create(cpus=None, mem=None, disk=None, swap=None):
    """Create the machine. mem, disk and swap are in GiB.

    swap is a real swap file on the VM disk, not zram, so the machine is
    started to create it after init.
    """
    if swap is not None and disk is not None:
        if disk <= swap:
            raise ValueError(f"disk ({disk} GiB) must be larger than swap ({swap} GiB)")
        if disk < swap + 20:
            print(f"Warning: only {disk - swap} GiB of disk left after the {swap} GiB swap file")

    args = ["machine", "init"]
    if cpus is not None:
        args.extend(["--cpus", cpus])
    if mem is not None:
        args.extend(["--memory", mem * 1024])
    if swap is not None:
        args.extend(["--swap", 0])
    if disk is not None:
        args.extend(["--disk-size", disk])
    args.append(DEFAULT_MACHINE_NAME)
    run_podman(*args)

    if swap is not None:
        machine_start()
        machine_swap(swap)


def machine_swap(swap):
    """Create and enable a swap file of swap GiB inside the running machine."""
    script = SWAP_SCRIPT.replace("__SWAP_GIB__", str(int(swap)))
    run_podman("machine", "ssh", DEFAULT_MACHINE_NAME, "sudo bash -s", input=script)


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
