# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: invoked by run.sh and trace.sh with absolute paths.
"""Own one Verilator process group and capture its output before sealing."""

import ctypes
import errno
import fcntl
import hashlib
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import FrameType
from typing import IO

SIMULATOR_SECONDS = 4 * 3600


def environment(scratch: Path | None = None) -> dict[str, str]:
    env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}
    if scratch is None:
        env["RCC_CAPTURE"] = "1"
        if os.environ.get("RCC_VCD_ZSTD") == "1":
            env["RCC_VCD_ZSTD"] = "1"
    else:
        env.update(TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch))
    return env


def build_paths(script: Path, dest: Path) -> tuple[Path, Path]:
    chip = dest / "chipyard"
    sim = chip / "sims/verilator/simulator-chipyard.harness-SocmGemminiCalib1GHzConfig"
    if script.name == "trace.sh":
        sim = sim.with_name(sim.name + "-debug")
    elif script.name != "run.sh":
        raise ValueError("unknown RTL launcher")
    return sim, chip / "generators/testchipip/src/main/resources/dramsim2_ini"


def simulator_args(script: Path, dest: Path, elf: Path, log: Path) -> list[str]:
    """One argument contract for the shell entry points and the batch supervisor."""
    sim, ini = build_paths(script, dest)
    args = ["+permissive", "+dramsim", f"+dramsim_ini_dir={ini}", "+max-cycles=200000000", "+verilator+seed+1"]
    if script.name == "trace.sh":
        args.extend([f"+vcdfile={log}.vcd", "+dump-start=0"])
    return [str(sim), *args, "+permissive-off", str(elf)]


def pinned(fd: int, inherited: list[int]) -> Path:
    if sys.platform == "darwin":
        # /dev/fd duplicates the seek position. FESVR can reopen the ELF.
        info = os.fstat(fd)
        return Path(f"/.vol/{info.st_dev}/{info.st_ino}")
    inherited.append(fd)
    return Path(f"/proc/self/fd/{fd}")


def directory(stack: ExitStack, name: str, parent: int | None = None) -> int:
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    _ = stack.callback(os.close, fd)
    return fd


def remove_job(parent: int, name: str, job: int) -> None:
    if not os.path.samestat(os.fstat(job), os.stat(name, dir_fd=parent, follow_symlinks=False)):
        raise OSError("changed RTL snapshot: job directory")
    shutil.rmtree(name, dir_fd=parent)


def readonly_image(source: Path, dest: int, mode: int, stack: ExitStack,
                   inherited: list[int]) -> tuple[IO[bytes], str]:
    """Keep the copy writer and every mapping of it off the execution inode."""
    if sys.platform == "linux":
        writer = os.memfd_create(source.name, os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
    else:
        writer = os.open(".copy", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode, dir_fd=dest)
    sha = hashlib.sha256()
    with os.fdopen(writer, "wb") as output:
        with source.open("rb") as original:
            while chunk := original.read(256 * 1024):
                sha.update(chunk)
                _ = output.write(chunk)
        output.flush()
        os.fsync(writer)
        created = os.fstat(writer)
        if sys.platform == "linux":
            os.fchmod(writer, mode)
            seals = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL
            _ = fcntl.fcntl(writer, fcntl.F_ADD_SEALS, seals)
            # Keep the anonymous inode alive across the writer close.
            fd = os.open(f"/proc/self/fd/{writer}", os.O_RDONLY)
            stream = stack.enter_context(os.fdopen(fd, "rb"))
            if not os.path.samestat(created, os.fstat(fd)) or fcntl.fcntl(fd, fcntl.F_GET_SEALS) != seals:
                raise OSError("unsealed RTL snapshot")
            os.symlink(pinned(fd, inherited), source.name, dir_fd=dest)
            return stream, sha.hexdigest()
    if sys.platform == "darwin":
        # An existing MAP_SHARED writer survives chmod and can evade endpoint
        # hashes. APFS clones have independent pages and inherit UF_IMMUTABLE
        # at creation, before another process can open the clone for writing.
        with os.fdopen(os.open(".copy", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dest), "rb") as staged:
            if not os.path.samestat(created, os.fstat(staged.fileno())):
                raise OSError("changed RTL snapshot: copy")
            original_path = pinned(staged.fileno(), [])
            os.chflags(original_path, stat.UF_IMMUTABLE)
            try:
                clone = ctypes.CDLL(None, use_errno=True).fclonefileat
                if clone(staged.fileno(), dest, os.fsencode(source.name), 0) != 0:
                    raise OSError(ctypes.get_errno(), "cannot clone immutable RTL snapshot")
            finally:
                os.chflags(original_path, 0)
        os.unlink(".copy", dir_fd=dest)
        fd = os.open(source.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dest)
        stream = stack.enter_context(os.fdopen(fd, "rb"))
        current = os.fstat(fd)
        if not current.st_flags & stat.UF_IMMUTABLE or os.path.samestat(created, current):
            raise OSError("unsealed RTL snapshot")

        def thaw() -> None:
            if os.fstat(fd).st_flags & stat.UF_IMMUTABLE:
                os.chflags(pinned(fd, []), 0)

        _ = stack.callback(thaw)
    else:
        raise OSError("no immutable RTL snapshot mechanism")
    return stream, sha.hexdigest()


def check_readers(handles: dict[str, IO[bytes]]) -> None:
    images = {(s.st_dev, s.st_ino) for s in (os.fstat(handle.fileno()) for handle in handles.values())}
    for name in os.listdir("/dev/fd"):
        fd = int(name)
        try:
            info = os.fstat(fd)
        except OSError as exc:
            if exc.errno == errno.EBADF:  # listdir's own descriptor has closed.
                continue
            raise
        if (info.st_dev, info.st_ino) in images and fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDONLY:
            raise OSError("writable RTL execution descriptor")


def snapshot(args: list[str], stack: ExitStack, inherited: list[int], job: int,
             dirs: dict[str, int]) -> tuple[dict[str, str], Callable[[], dict[str, str]]]:
    """Hash sources while copying, then verify only the sealed read handles."""
    hashes: dict[str, str] = {}
    handles: dict[str, IO[bytes]] = {}
    entries: dict[tuple[int, str], os.stat_result] = {}

    def copy(source: Path, group: str, key: str) -> int:
        dest = dirs[group]
        mode = 0o500 if group == "simulator_sha256" else 0o400
        handles[key], hashes[key] = readonly_image(source, dest, mode, stack, inherited)
        fd = handles[key].fileno()
        entries[dest, source.name] = os.fstat(fd)
        return fd

    program = Path(args[-1]).name
    for index, key in ((0, "simulator_sha256"), (-1, "elf_sha256")):
        args[index] = str(pinned(copy(Path(args[index]), key, key), inherited))
    prefix = "+dramsim_ini_dir="
    ini = dirs["ini"]
    for index, arg in enumerate(args):
        if arg.startswith(prefix):
            for file in Path(arg.removeprefix(prefix)).glob("*.ini"):
                _ = copy(file, "ini", file.name)
            args[index] = prefix + str(pinned(ini, inherited))
    for fd in (job, dirs["simulator_sha256"], dirs["elf_sha256"], ini):
        os.fchmod(fd, 0o500)
        _ = stack.callback(os.fchmod, fd, 0o700)
    for name, fd in dirs.items():
        if name not in ("cwd", "tmp"):
            entries[job, name] = os.fstat(fd)
    initial = os.fstat(job)
    settings = {key: value for key, value in hashes.items() if key.endswith(".ini")}

    def verify() -> dict[str, str]:
        check_readers(handles)
        if os.fstat(job).st_ctime_ns != initial.st_ctime_ns or set(os.listdir(ini)) != settings.keys():
            raise OSError("changed RTL snapshot: directory")
        for (parent, name), before in entries.items():
            after = os.stat(name, dir_fd=parent, follow_symlinks=sys.platform == "linux" and parent != job)
            if not os.path.samestat(before, after) or before.st_ctime_ns != after.st_ctime_ns:
                raise OSError(f"changed RTL snapshot: {name}")
        measured: dict[str, str] = {}
        for key, stream in handles.items():
            _ = stream.seek(0)
            digest = hashlib.sha256()
            while chunk := stream.read(256 * 1024):
                digest.update(chunk)
            measured[key] = digest.hexdigest()
            if measured[key] != hashes[key]:
                raise OSError(f"changed RTL snapshot bytes: {key}")
        # Derive identity from the measured handle, independently of the
        # source digest and the argument vector assembled during staging.
        image = str(pinned(handles["elf_sha256"].fileno(), []))
        if args[-1] != image:
            raise OSError("changed RTL snapshot: ELF feed")
        return {"name": program, "path": image, "sha256": measured["elf_sha256"]}

    inputs = {"simulator_sha256": hashes["simulator_sha256"], "elf_sha256": hashes["elf_sha256"],
              "ini_sha256": hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()}
    return inputs, verify


def send(group: int, sig: int) -> bool:
    """Return whether the group may still exist, not whether delivery succeeded."""
    try:
        os.killpg(group, sig)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Darwin can report EPERM while a dying group is being reaped.
        # Keep the lock and retry through the bounded TERM/KILL loop;
        # only ESRCH proves disappearance.
        return True
    return True


def terminate(child: subprocess.Popen[bytes]) -> bool:
    """A departed group leader says nothing about surviving grandchildren."""
    _ = child.poll()
    if not send(child.pid, signal.SIGTERM):
        return False
    for grace in (30, 5):
        until = time.monotonic() + grace
        while time.monotonic() < until:
            _ = child.poll()
            if not send(child.pid, 0):
                return True
            time.sleep(0.025)
        _ = send(child.pid, signal.SIGKILL)
    raise TimeoutError(f"RTL process group {child.pid} survived SIGKILL")


def capture_wave(pipe: IO[bytes], output: IO[bytes], compressed: bool) -> dict[str, tuple[int, str]]:
    """Hash the producer stream before any bytes reach the filesystem."""
    compressor = None
    if compressed:
        from compression import zstd
        compressor = zstd.ZstdCompressor(level=9)
    sha = hashlib.sha256()
    stored = hashlib.sha256()
    size = 0
    written = 0
    while True:
        data = os.read(pipe.fileno(), 256 * 1024)
        sha.update(data)
        size += len(data)
        if compressor is not None:
            chunk = compressor.compress(data) if data else compressor.flush()
            stored.update(chunk)
            written += len(chunk)
            _ = output.write(chunk)
        else:
            _ = output.write(data)
            output.flush()
        if not data:
            break
    output.flush()
    result = {"vcd": (size, sha.hexdigest())}
    if compressed:
        result["vcd.zst"] = (written, stored.hexdigest())
    return result


def launch(log: Path, args: list[str], stack: ExitStack) -> int:
    cancelled = False

    def cancel(_sig: int, _frame: FrameType | None) -> None:
        nonlocal cancelled
        cancelled = True

    # The collector signals this supervisor, never the simulator's session.
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        _ = signal.signal(sig, cancel)
    inherited: list[int] = []
    parent = directory(stack, str(log.parent))
    private = Path(tempfile.mkdtemp(dir=pinned(parent, []), prefix="rtl-job-")).name
    job = directory(stack, private, parent)
    _ = stack.callback(remove_job, parent, private, job)
    dirs: dict[str, int] = {}
    for name in ("cwd", "tmp", "simulator_sha256", "elf_sha256", "ini"):
        os.mkdir(name, 0o700, dir_fd=job)
        dirs[name] = directory(stack, name, job)
    cwd = pinned(dirs["cwd"], inherited)
    env = environment(pinned(dirs["tmp"], inherited))
    location = f"{log.parent / private / 'cwd'}\n".encode()
    requested = args.copy()
    paths = {suffix: Path(f"{log}{suffix}") for suffix in ("", ".stdout", ".stderr", ".cwd", ".streams.json")}
    outputs = {suffix: stack.enter_context(path.open("x+b")) for suffix, path in paths.items()}
    _ = outputs[".cwd"].write(location)
    outputs[".cwd"].flush()
    reader = writer = None
    compressed = os.environ.get("RCC_VCD_ZSTD") == "1" and os.environ.get("RCC_CAPTURE") == "1"
    suffix_wave = ".vcd.zst" if compressed else ".vcd"
    for index, arg in enumerate(args):
        if arg.startswith("+vcdfile="):
            target = Path(f"{log}{suffix_wave}")
            outputs[suffix_wave] = stack.enter_context(target.open("x+b"))
            rx, tx = os.pipe()
            reader = stack.enter_context(os.fdopen(rx, "rb"))
            writer = stack.enter_context(os.fdopen(tx, "wb"))
            inherited.append(tx)
            args[index] = f"+vcdfile=/dev/fd/{tx}"
    inputs, verify = snapshot(args, stack, inherited, job, dirs)
    if os.listdir(dirs["cwd"]) or os.listdir(dirs["tmp"]) or cancelled:
        return 2
    feed = verify()
    started = time.monotonic()
    with (ThreadPoolExecutor(max_workers=3) as readers,
          subprocess.Popen(args, cwd=cwd, env=env, start_new_session=True, stdin=subprocess.DEVNULL,
                           pass_fds=inherited, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child):
        try:
            waveform = None
            if writer is not None and reader is not None:
                writer.close()  # Only simulator processes may keep the pipe alive.
                waveform = readers.submit(capture_wave, reader, outputs[suffix_wave], compressed)
            assert child.stdout is not None and child.stderr is not None
            pipes: dict[str, IO[bytes]] = {"stdout": child.stdout, "stderr": child.stderr}
            captures = {key: readers.submit(pipe.read) for key, pipe in pipes.items()}
            while not cancelled and child.poll() is None:
                if waveform is not None and waveform.done():
                    _ = waveform.result()
                if time.monotonic() - started >= SIMULATOR_SECONDS:
                    cancelled = True
                    break
                try:
                    _ = child.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            leftover = terminate(child)
        status = 124 if cancelled else child.wait(timeout=1)
        if not status and leftover:
            status = 2
        raw = {key: result.result(timeout=10) for key, result in captures.items()}
        _ = verify()
        if not os.path.samestat(os.fstat(parent), log.parent.lstat()):
            raise OSError("changed RTL snapshot: parent")
        streams = {key: (len(data), hashlib.sha256(data).hexdigest()) for key, data in raw.items()}
        if waveform is not None:
            streams.update(waveform.result(timeout=10))
        body = b"".join(data + b"\n" if data and not data.endswith(b"\n") else data for data in raw.values())
        elapsed = int(time.monotonic() - started)
        full = body + f"RTL_EXIT={status} wall={elapsed}s seed=1\n".encode()
    summary = (json.dumps({"inputs": inputs, "elf_feed": feed, "argv": requested, "exec_argv": args,
                           "env": env, **streams}, sort_keys=True) + "\n").encode()
    console = {"": full, ".stdout": raw["stdout"], ".stderr": raw["stderr"], ".streams.json": summary}
    for suffix, stream in outputs.items():
        if suffix in console:
            _ = stream.write(console[suffix])
            stream.flush()
        os.fsync(stream.fileno())
        if not os.path.samestat(os.fstat(stream.fileno()), Path(f"{log}{suffix}").lstat()):
            raise OSError(f"changed RTL output: {log}{suffix}")
    if os.environ.get("RCC_CAPTURE") == "1" and status == 0:
        # Only pipe observations and the producer's waveform digest cross this pipe.
        console[".cwd"] = location
        print(json.dumps({f"rtl.log{suffix}": data.hex() for suffix, data in console.items()}), flush=True)
    return status


if __name__ == "__main__":
    script, dest, elf, target = map(Path, sys.argv[-4:])
    command = simulator_args(script, dest, elf, target)
    if not os.access(command[0], os.X_OK):
        sys.exit(2)
    with ExitStack() as opened:
        sys.exit(launch(target, command, opened))
