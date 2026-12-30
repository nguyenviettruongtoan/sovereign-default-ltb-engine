"""Cross-platform builder for the native C++17 sovereign default kernel.

Compiles src/sovereign_debt/cpp/sovereign_core.cpp into a shared library
placed next to _cpp_bridge.py:
  - Windows: sovereign_core.dll (MSVC cl.exe via vcvars64.bat, or g++)
  - Linux:   libsovereign_core.so (g++ / clang++ -std=c++17 -O3 -Wall -Wextra -Werror)
  - macOS:   libsovereign_core.dylib (clang++ / g++ -std=c++17 -O3)
"""

from __future__ import annotations

import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
SRC_CPP = ROOT / "src" / "sovereign_debt" / "cpp" / "sovereign_core.cpp"
OUT_DIR = ROOT / "src" / "sovereign_debt"


def target_library_path() -> Path:
    system = platform.system().lower()
    if system == "windows":
        return OUT_DIR / "sovereign_core.dll"
    if system == "darwin":
        return OUT_DIR / "libsovereign_core.dylib"
    return OUT_DIR / "libsovereign_core.so"


def _find_vcvars64() -> Path | None:
    roots = [
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft Visual Studio",
    ]
    for root in roots:
        if not root.exists():
            continue
        matches = sorted(root.glob("**/VC/Auxiliary/Build/vcvars64.bat"), reverse=True)
        if matches:
            return matches[0]
    return None


def build() -> Path:
    if not SRC_CPP.exists():
        raise FileNotFoundError(f"C++17 source not found: {SRC_CPP}")

    out_path = target_library_path()
    system = platform.system().lower()

    if system == "windows":
        gxx = shutil.which("g++") or shutil.which("clang++")
        if gxx:
            cmd = [
                gxx,
                "-std=c++17",
                "-O3",
                "-shared",
                "-Wall",
                "-Wextra",
                str(SRC_CPP),
                "-o",
                str(out_path),
            ]
            print(f"[build_cpp] Running: {' '.join(cmd)}")
            subprocess.check_call(cmd)
            return out_path

        vcvars = _find_vcvars64()
        if vcvars is None and shutil.which("cl") is None:
            raise RuntimeError("No C++17 compiler found (g++, clang++, or MSVC vcvars64.bat).")

        build_dir = ROOT / "build" / "cpp_tmp"
        build_dir.mkdir(parents=True, exist_ok=True)
        obj_file = build_dir / "sovereign_core.obj"
        bat_file = build_dir / "compile_msvc.bat"
        bat_lines = [
            "@echo off",
            f'call "{vcvars}" >nul',
            "if errorlevel 1 exit /b 1",
            (
                f'cl /nologo /std:c++17 /O2 /EHsc /W4 /LD '
                f'/DSOVEREIGN_BUILD_DLL '
                f'"{SRC_CPP}" /Fo"{obj_file}" /Fe"{out_path}"'
            ),
            "if errorlevel 1 exit /b 1",
        ]
        bat_file.write_text("\r\n".join(bat_lines) + "\r\n", encoding="utf-8")
        print(f"[build_cpp] Compiling with MSVC via {vcvars}")
        subprocess.check_call(["cmd.exe", "/c", str(bat_file)])
        return out_path

    # POSIX (Linux / macOS)
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise RuntimeError("No C++17 compiler found (install g++ or clang++).")

    shared_flag = "-dynamiclib" if system == "darwin" else "-shared"
    cmd = [
        compiler,
        "-std=c++17",
        "-O3",
        "-DNDEBUG",
        "-fPIC",
        shared_flag,
        "-Wall",
        "-Wextra",
        "-Werror",
        str(SRC_CPP),
        "-o",
        str(out_path),
    ]
    print(f"[build_cpp] Running: {' '.join(cmd)}")
    subprocess.check_call(cmd)
    return out_path


if __name__ == "__main__":
    lib = build()
    print(f"[build_cpp] Built successfully: {lib} ({lib.stat().st_size:,} bytes)")
    sys.exit(0)
