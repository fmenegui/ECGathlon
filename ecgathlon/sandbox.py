"""Disposable Linux x86-64 backend for Vision + Coding. No host execution fallback."""

import ctypes as ct
import errno
import os
import platform
import re
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

# Default deny, including socket creation, clone, namespace changes and ptrace.
_ALLOWED = """
read write close stat lstat fstat newfstatat statx lseek pread64 readv writev
mmap mprotect munmap mremap madvise brk arch_prctl set_tid_address
set_robust_list rseq rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack
futex clock_gettime clock_nanosleep nanosleep gettimeofday time
getpid getppid gettid getuid geteuid getgid getegid getrandom uname
getcwd getdents64 openat access faccessat faccessat2 readlink readlinkat
fcntl dup dup2 dup3 ioctl sched_getaffinity sched_yield getrusage
prlimit64 sysinfo wait4 waitid execve exit exit_group
""".split()


def _filter(file):
    lib = ct.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ct.c_void_p
    ctx = ct.c_void_p(lib.seccomp_init(0x00050000 | errno.EPERM))
    if not ctx:
        raise RuntimeError("Cannot create seccomp policy")
    try:
        for name in _ALLOWED:
            number = lib.seccomp_syscall_resolve_name(name.encode())
            if number < 0 or lib.seccomp_rule_add(ctx, 0x7fff0000, number, 0):
                raise RuntimeError("Cannot permit " + name)
        if lib.seccomp_export_bpf(ctx, file.fileno()):
            raise RuntimeError("Cannot export seccomp policy")
        file.seek(0)
    finally:
        lib.seccomp_release(ctx)


def _command(fd, folder):
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeError("Requires Linux x86-64")
    cmd = [
        "/usr/bin/prlimit", "--cpu=5:5", "--as=1610612736:1610612736",
        "--fsize=16384:16384", "--core=0:0", "--nofile=64:64", "--",
        "/usr/bin/bwrap", "--die-with-parent", "--new-session", "--unshare-user",
        "--disable-userns", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
        "--cap-drop", "ALL", "--seccomp", str(fd), "--clearenv",
        "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "OMP_NUM_THREADS", "1",
        "--setenv", "HOME", "/nonexistent", "--setenv", "LANG", "C.UTF-8",
    ]

    def bind(path, target):
        cmd.extend(["--ro-bind", str(path), target])

    bind("/lib/x86_64-linux-gnu", "/lib/x86_64-linux-gnu")
    bind("/lib64/ld-linux-x86-64.so.2", "/lib64/ld-linux-x86-64.so.2")
    bind(Path(sys.executable).resolve(), "/runtime/bin/python")
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    std = "/runtime/lib/" + version
    bind(sysconfig.get_path("stdlib"), std)
    cmd.extend(["--tmpfs", std + "/site-packages", "--remount-ro", std + "/site-packages"])
    base = Path(sysconfig.get_path("platlib"))
    for name in ("numpy", "numpy.libs", "scipy", "scipy.libs", "cv2",
                 "opencv_python_headless.libs", "opencv_python.libs"):
        if (base / name).is_dir():
            bind(base / name, "/packages/" + name)
    bind(folder, "/input")
    cmd.extend(["--remount-ro", "/", "--chdir", "/input", "--",
                "/runtime/bin/python", "-ISB", "-c",
                "import sys,runpy; sys.path.insert(0,'/packages'); "
                "runpy.run_path('/input/program.py',run_name='__main__')"])
    return cmd


def sandbox(png, source):
    """Run one snippet on /input/ecg.png and return at most 16 KiB of text."""
    if not isinstance(png, bytes) or not png.startswith(b"\x89PNG\r\n\x1a\n") or len(png) > 16 << 20:
        raise ValueError("Invalid PNG input")
    if not isinstance(source, str) or len(source.encode()) > 65536:
        raise ValueError("Invalid program")
    with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryFile() as policy, \
            tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        Path(folder, "ecg.png").write_bytes(png)
        Path(folder, "program.py").write_text(source, encoding="utf-8")
        _filter(policy)
        try:
            result = subprocess.run(
                _command(policy.fileno(), folder), env={}, stdin=subprocess.DEVNULL,
                stdout=out, stderr=err, pass_fds=(policy.fileno(),), timeout=10,
            )
        except subprocess.TimeoutExpired:
            raise TimeoutError("Sandbox timeout") from None
        err.seek(0)
        error = err.read(16384)
        if result.returncode and error.startswith((b"bwrap:", b"prlimit:")):
            raise RuntimeError("Sandbox setup failed")
        if result.returncode or os.fstat(out.fileno()).st_size >= 16384 or len(error) >= 16384:
            # Return only a bounded diagnostic, never the whole stderr stream.
            lines = error.decode("utf-8", "replace").splitlines()
            diagnostic = lines[-1] if lines else ""
            if not re.match(r"^[A-Za-z.]+(?:Error|Exception):", diagnostic):
                diagnostic = "Program failed or exceeded a resource limit"
            where = re.findall(r'File "/input/program.py", line ([0-9]+)', str(error))
            prefix = "Line " + where[-1] + ": " if where else ""
            raise ValueError(prefix + "".join(c for c in diagnostic if c.isprintable())[:240])
        out.seek(0)
        return out.read(16384).decode("utf-8").strip()
