from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .codegen import generate_python
from .lexer import tokenize
from .parser import parse
from .precheck import run_precheck
from .runtime import ZapError


def _read_source(filepath: str) -> tuple[Path, str]:
    path = Path(filepath)
    if not path.exists():
        raise ZapError(f"File not found: '{filepath}'")
    if not path.is_file():
        raise ZapError(f"Path is not a file: '{filepath}'")
    return path, path.read_text(encoding="utf-8")


def _compile_source(source: str) -> str:
    tokens = tokenize(source)
    ast = parse(tokens)
    return generate_python(ast)


def _cmd_run(args: argparse.Namespace) -> int:
    path, source = _read_source(args.file)
    if not args.skip_precheck:
        run_precheck(source, auto_yes=args.yes)
    py_code = _compile_source(source)
    if args.emit_py:
        print(py_code)
    exec_globals = {
        "__name__": "__main__",
        "__file__": str(path.resolve()),
    }
    compiled = compile(py_code, str(path.resolve()), "exec")
    exec(compiled, exec_globals)
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    path, source = _read_source(args.file)
    _compile_source(source)
    print(f"[Zap] OK: '{path}' passed syntax and compilation checks.")
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    path, source = _read_source(args.file)
    py_code = _compile_source(source)
    out_path = Path(args.output) if args.output else path.with_suffix(".py")
    out_path.write_text(py_code, encoding="utf-8")
    print(f"[Zap] Compiled '{path}' -> '{out_path}'")
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    path, source = _read_source(args.file)
    py_code = _compile_source(source)

    pyinstaller_bin = shutil.which("pyinstaller")
    if pyinstaller_bin:
        base_cmd = [pyinstaller_bin]
    else:
        base_cmd = [sys.executable, "-m", "PyInstaller"]

    out_name = args.name or path.stem
    dist_dir = Path(args.dist).resolve()
    dist_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="zap_build_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        entry_py = tmp_path / f"{out_name}.py"
        entry_py.write_text(py_code, encoding="utf-8")

        cmd = [
            *base_cmd,
            "--onefile",
            "--name",
            out_name,
            "--distpath",
            str(dist_dir),
            "--workpath",
            str(tmp_path / "work"),
            "--specpath",
            str(tmp_path),
            "--hidden-import",
            "zap.runtime",
            "--hidden-import",
            "zap.server_ui",
            str(entry_py),
        ]

        try:
            subprocess.run(cmd, check=True)
        except FileNotFoundError as exc:
            raise ZapError(
                "PyInstaller not found. Install it with: pip install pyinstaller"
            ) from exc
        except subprocess.CalledProcessError as exc:
            raise ZapError(f"Build failed with exit code {exc.returncode}.") from exc

    print(f"[Zap] Built executable in '{dist_dir}'")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="zap")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("file")
    p_run.add_argument("-y", "--yes", action="store_true")
    p_run.add_argument("--skip-precheck", action="store_true")
    p_run.add_argument("--emit-py", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_check = sub.add_parser("check")
    p_check.add_argument("file")
    p_check.set_defaults(func=_cmd_check)

    p_compile = sub.add_parser("compile")
    p_compile.add_argument("file")
    p_compile.add_argument("-o", "--output", default=None)
    p_compile.set_defaults(func=_cmd_compile)

    p_build = sub.add_parser("build")
    p_build.add_argument("file")
    p_build.add_argument("-n", "--name", default=None)
    p_build.add_argument("--dist", default="dist")
    p_build.set_defaults(func=_cmd_build)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ZapError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[Zap] Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
