"""Linux ARM64 host build using the target's existing FastRPC runtime.

No target program is run by this module. Android remains the default build path.
"""

from __future__ import annotations

import re
import shutil
import struct
import subprocess
from pathlib import Path


def _check(argv, *, cwd, env, verbose):
    p = subprocess.run(argv, cwd=cwd, env=env, text=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=180)
    if verbose or p.returncode:
        print("[linux-host]", " ".join(map(str, argv)))
        print(p.stdout[-4000:])
        print(p.stderr[-4000:])
    if p.returncode:
        raise RuntimeError(f"Linux host build failed: {argv[0]} ({p.returncode})")
    return p.stdout


def _bsp_project(root, name, sdk, env, verbose):
    """Generate the project's FastRPC stub. Returns the output directory, the
    BSP's libraries, the C compiler, and the include flags."""
    out = root / "linux_aarch64"
    out.mkdir(exist_ok=True)
    sdk_root = Path(sdk.sdk_root)
    runtime_dir = env.get("TILELANG_HEXAGON_LINUX_RPC_LIB_DIR")
    if not runtime_dir:
        raise RuntimeError("Set TILELANG_HEXAGON_LINUX_RPC_LIB_DIR to the target BSP's captured runtime libraries")
    runtime = Path(runtime_dir).resolve()
    rpc = runtime / "libcdsprpc.so"
    if not rpc.is_file():
        raise RuntimeError(f"Target FastRPC library missing: {rpc}")
    cc = shutil.which(env.get("TILELANG_HEXAGON_LINUX_CC", "aarch64-linux-gnu-gcc"), path=env["PATH"])
    if not cc:
        raise RuntimeError("Linux ARM64 compiler not found")
    includes = [out, sdk_root / "incs", sdk_root / "incs/stddef", sdk_root / "utils/examples", sdk_root / "ipc/fastrpc/incs"]
    inc_flags = ["-I" + str(p) for p in includes]
    _check([sdk.qaic, "-mdll", "-o", str(out), *inc_flags, str(root / (name + ".idl"))], cwd=root, env=env, verbose=verbose)
    return out, runtime, cc, inc_flags


_COMPILE_FLAGS = ("-O2", "-fPIC", "-ffunction-sections", "-fdata-sections", "-DVERIFY_PRINT_ERROR")


def _link_flags(runtime):
    return ["-Wl,--gc-sections", "-L" + str(runtime), "-Wl,-rpath-link," + str(runtime), "-l:libcdsprpc.so", "-ldl", "-lpthread"]


def build_linux_host(project_dir, name, sdk, env, verbose=False):
    """Build the project's POSIX agent or one-shot driver against BSP libraries."""
    root = Path(project_dir).resolve()
    out, runtime, cc, inc_flags = _bsp_project(root, name, sdk, env, verbose)
    agent = (root / (name + "_agent.c")).is_file()
    exe = out / (name + ("_agent" if agent else "_test"))
    source = root / (name + ("_agent.c" if agent else "_host.c"))
    sources = [out / (name + "_stub.c"), Path(sdk.sdk_root) / "utils/examples/dsp_capabilities_utils.c", source]
    command = [
        cc,
        "-std=gnu11",
        *_COMPILE_FLAGS,
        *inc_flags,
        *map(str, sources),
        *_link_flags(runtime),
        "-o",
        str(exe),
    ]
    _check(command, cwd=root, env=env, verbose=verbose)
    check_linux_executable(exe, runtime, env)
    return str(exe)


def build_linux_client(project_dir, name, sources, include_dirs, sdk, env, verbose=False):
    """Build a package's program (client.py): the project's embedded agent and
    ``sources``. A make rule beside each object lists what it was built from."""
    root = Path(project_dir).resolve()
    out, runtime, cc, inc_flags = _bsp_project(root, name, sdk, env, verbose)
    cxx = env.get("TILELANG_HEXAGON_LINUX_CXX", "aarch64-linux-gnu-g++")
    compile_c = [cc, "-std=gnu11"]
    # The generated and SDK sources do not see the program's own headers.
    units = [
        ([*compile_c, *inc_flags], out / (name + "_stub.c")),
        ([*compile_c, *inc_flags], Path(sdk.sdk_root) / "utils/examples/dsp_capabilities_utils.c"),
        ([*compile_c, *inc_flags, "-DTL_AGENT_EMBEDDED"], root / (name + "_agent.c")),
    ]
    own_flags = ["-Wall", *("-I" + str(path) for path in include_dirs)]
    linker = [cc]
    for source in map(Path, sources):
        if source.suffix == ".c":
            units.append(([*compile_c, *own_flags], source))
            continue
        if len(linker) == 1:
            if not (cxx := shutil.which(cxx, path=env["PATH"])):
                raise RuntimeError("Linux ARM64 C++ compiler not found. Set TILELANG_HEXAGON_LINUX_CXX")
            # The BSP may have an older C++ runtime, or none.
            linker = [cxx, "-static-libstdc++", "-static-libgcc"]
        units.append(([cxx, "-std=gnu++17", *own_flags], source))
    objects = []
    for i, (compiler, source) in enumerate(units):
        objects.append(str(out / f"{i}.o"))
        _check([*compiler, *_COMPILE_FLAGS, "-MD", "-c", str(source), "-o", objects[-1]], cwd=root, env=env, verbose=verbose)
    exe = out / (name + "_client")
    _check([*linker, *objects, *_link_flags(runtime), "-lm", "-o", str(exe)], cwd=root, env=env, verbose=verbose)
    check_linux_executable(exe, runtime, env)
    return str(exe)


def check_linux_executable(exe, runtime, env):
    """Check a program's ABI against the supplied BSP libraries before deployment."""
    root = exe.parent
    readelf = shutil.which("aarch64-linux-gnu-readelf", path=env["PATH"])
    if not readelf:
        raise RuntimeError("aarch64-linux-gnu-readelf not found")

    def inspect(path, *flags):
        return _check([readelf, *flags, str(path)], cwd=root, env=env, verbose=False)

    header = inspect(exe, "-h")
    program = inspect(exe, "-l")
    if "AArch64" not in header or "/lib/ld-linux-aarch64.so.1" not in program:
        raise RuntimeError("Expected an ARM64 Linux host executable")
    checked = set()
    queue = [exe]
    while queue:
        binary = queue.pop()
        if binary.name in checked:
            continue
        checked.add(binary.name)
        if "AArch64" not in inspect(binary, "-h"):
            raise RuntimeError(f"Wrong architecture: {binary}")
        for needed in re.findall(r"\(NEEDED\).*\[(.*?)\]", inspect(binary, "-d")):
            lib = runtime / needed
            if not lib.exists():
                raise RuntimeError(f"Target runtime dependency not captured: {needed}")
            queue.append(lib)
        current = None
        for line in inspect(binary, "--version-info").splitlines():
            m = re.search(r"File: (\S+)", line)
            if m:
                current = runtime / m.group(1)
            m = re.search(r"Name: (\S+)\s+Flags:.*Version:", line)
            if current and m:
                info = inspect(current, "--version-info")
                definitions = info.split("Version definition section", 1)
                definitions = definitions[1].split("Version needs section", 1)[0] if len(definitions) == 2 else ""
                available = set(re.findall(r"Name: (\S+)", definitions))
                if m.group(1) not in available:
                    raise RuntimeError(f"ABI requirement unavailable: {current.name} {m.group(1)}")
    exports = set()
    required = set()
    for binary in [exe, *(runtime / name for name in checked if name != exe.name)]:
        for line in inspect(binary, "--dyn-syms", "--wide").splitlines():
            columns = line.split()
            if len(columns) >= 8 and columns[0].endswith(":"):
                symbol = columns[7].replace("@@", "@")
                if columns[6] != "UND" and columns[4] in {"GLOBAL", "WEAK"}:
                    exports.add(symbol)
                    exports.add(symbol.split("@")[0])
                elif columns[6] == "UND" and columns[4] == "GLOBAL":
                    required.add(symbol)
    missing = required - exports
    if missing:
        raise RuntimeError(f"Target runtime lacks required dynamic symbols: {sorted(missing)}")


def validate_dsp_artifact(path, arch):
    """Reject an incorrectly targeted DSP library before any deployment."""
    header = Path(path).read_bytes()[:64]
    if header[:4] != b"\x7fELF" or len(header) < 52:
        raise RuntimeError("DSP artifact is not ELF")
    endian = "<" if header[5] == 1 else ">"
    machine = struct.unpack_from(endian + "H", header, 18)[0]
    flags = struct.unpack_from(endian + "I", header, 36 if header[4] == 1 else 48)[0]
    if machine != 164 or (flags & 255) != int(arch.removeprefix("v"), 16):
        raise RuntimeError(f"DSP artifact architecture mismatch: machine={machine}, flags={flags:#x}, expected={arch}")
