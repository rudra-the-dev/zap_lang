from __future__ import annotations

import re
import textwrap

from .parser import (
    AskExpr,
    AssignStmt,
    AttrExpr,
    BinaryExpr,
    BoolLit,
    CacheExpr,
    CallExpr,
    DictLit,
    EmbedPythonStmt,
    EveryStmt,
    ExprStmt,
    FetchExpr,
    FnStmt,
    ForStmt,
    HtmlLit,
    IdentExpr,
    IfStmt,
    IndexExpr,
    LetStmt,
    ListLit,
    LoadExpr,
    ModelSetStmt,
    Node,
    NullLit,
    NumberLit,
    ParallelExpr,
    PipeExpr,
    Program,
    ReturnStmt,
    RouteDef,
    SaveStmt,
    SayStmt,
    ScrapeExpr,
    ServeStmt,
    ShowTableStmt,
    StringLit,
    UIButtonDef,
    UIInputDef,
    UIStmt,
    UnaryExpr,
    WhenFileStmt,
    WhenKeyStmt,
    WhileStmt,
)
from .runtime import ZapError

TYPE_MAP: dict[str, str] = {
    "int": "int",
    "num": "float",
    "float": "float",
    "text": "str",
    "str": "str",
    "bool": "bool",
    "list": "ZapList",
    "dict": "ZapDict",
    "any": "object",
}

TIME_UNIT_SECONDS: dict[str, int] = {
    "s": 1,
    "sec": 1,
    "secs": 1,
    "second": 1,
    "seconds": 1,
    "m": 60,
    "min": 60,
    "mins": 60,
    "minute": 60,
    "minutes": 60,
    "h": 3600,
    "hr": 3600,
    "hrs": 3600,
    "hour": 3600,
    "hours": 3600,
    "d": 86400,
    "day": 86400,
    "days": 86400,
}

INTERP_RE = re.compile(r"\{[^{}]+\}")


class CodeGenerator:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.indent_level = 0
        self.counter = 0

    def _fresh(self, prefix: str) -> str:
        self.counter += 1
        return f"__zap_{prefix}_{self.counter}"

    def _emit(self, line: str = "") -> None:
        if line:
            self.lines.append("    " * self.indent_level + line)
        else:
            self.lines.append("")

    def generate(self, program: Program) -> str:
        self.lines = [
            "from zap.runtime import (",
            "    ZapDict,",
            "    ZapError,",
            "    ZapList,",
            "    store,",
            "    unwrap,",
            "    wrap,",
            "    zap_ask,",
            "    zap_cache,",
            "    zap_fetch,",
            "    zap_len,",
            "    zap_load,",
            "    zap_parallel,",
            "    zap_pipe,",
            "    zap_save,",
            "    zap_say,",
            "    zap_scrape,",
            "    zap_set_model,",
            "    zap_show_table,",
            ")",
            "from zap.server_ui import (",
            "    zap_every,",
            "    zap_render_html,",
            "    zap_serve,",
            "    zap_ui,",
            "    zap_when_file,",
            "    zap_when_key,",
            ")",
            "",
        ]
        for stmt in program.statements:
            self._gen_stmt(stmt)
        return "\n".join(self.lines) + "\n"

    def _gen_block(self, stmts: list[Node]) -> None:
        self.indent_level += 1
        if not stmts:
            self._emit("pass")
        else:
            for stmt in stmts:
                self._gen_stmt(stmt)
        self.indent_level -= 1

    def _gen_stmt(self, node: Node) -> None:
        if isinstance(node, ModelSetStmt):
            self._emit(f"zap_set_model({node.model_name!r})")
            return

        if isinstance(node, LetStmt):
            val_code = self._gen_expr(node.value)
            if node.is_destructured:
                targets = ", ".join(node.targets)
                self._emit(f"{targets} = {val_code}")
            else:
                name = node.targets[0]
                if node.type_hint:
                    py_type = TYPE_MAP.get(node.type_hint, node.type_hint)
                    self._emit(f"{name}: {py_type} = wrap({val_code})")
                else:
                    self._emit(f"{name} = wrap({val_code})")
            return

        if isinstance(node, AssignStmt):
            target = self._gen_expr(node.target)
            value = self._gen_expr(node.value)
            if node.op == "=":
                self._emit(f"{target} = wrap({value})")
            else:
                self._emit(f"{target} {node.op} {value}")
            return

        if isinstance(node, FnStmt):
            params_code: list[str] = []
            for p in node.params:
                chunk = p.name
                if p.type_hint:
                    chunk += f": {TYPE_MAP.get(p.type_hint, p.type_hint)}"
                if p.default is not None:
                    chunk += f" = {self._gen_expr(p.default)}"
                params_code.append(chunk)
            ret = f" -> {TYPE_MAP.get(node.return_type, node.return_type)}" if node.return_type else ""
            self._emit(f"def {node.name}({', '.join(params_code)}){ret}:")
            self._gen_block(node.body)
            self._emit()
            return

        if isinstance(node, ReturnStmt):
            if node.value is None:
                self._emit("return None")
            else:
                self._emit(f"return {self._gen_expr(node.value)}")
            return

        if isinstance(node, IfStmt):
            self._emit(f"if {self._gen_expr(node.condition)}:")
            self._gen_block(node.then_body)
            if node.else_body is not None:
                if len(node.else_body) == 1 and isinstance(node.else_body[0], IfStmt):
                    self._gen_elif(node.else_body[0])
                else:
                    self._emit("else:")
                    self._gen_block(node.else_body)
            return

        if isinstance(node, ForStmt):
            self._emit(f"for {node.var_name} in {self._gen_expr(node.iterable)}:")
            self._gen_block(node.body)
            return

        if isinstance(node, WhileStmt):
            self._emit(f"while {self._gen_expr(node.condition)}:")
            self._gen_block(node.body)
            return

        if isinstance(node, SayStmt):
            self._emit(f"zap_say({self._gen_expr(node.value)})")
            return

        if isinstance(node, SaveStmt):
            self._emit(f"zap_save({self._gen_expr(node.data)}, {self._gen_expr(node.filepath)})")
            return

        if isinstance(node, ShowTableStmt):
            self._emit(f"zap_show_table({self._gen_expr(node.data)})")
            return

        if isinstance(node, EmbedPythonStmt):
            dedented = textwrap.dedent(node.code).strip("\n")
            for raw_line in dedented.splitlines():
                self._emit(raw_line)
            return

        if isinstance(node, ServeStmt):
            self._gen_serve(node)
            return

        if isinstance(node, UIStmt):
            self._gen_ui(node)
            return

        if isinstance(node, EveryStmt):
            self._gen_every(node)
            return

        if isinstance(node, WhenFileStmt):
            fn_name = self._fresh("on_file")
            self._emit(f"def {fn_name}(file):")
            self._gen_block(node.body)
            self._emit(f"zap_when_file({self._gen_expr(node.folder)}, {fn_name})")
            return

        if isinstance(node, WhenKeyStmt):
            fn_name = self._fresh("on_key")
            self._emit(f"def {fn_name}():")
            self._gen_block(node.body)
            self._emit(f"zap_when_key({self._gen_expr(node.hotkey)}, {fn_name})")
            return

        if isinstance(node, ExprStmt):
            self._emit(self._gen_expr(node.expr))
            return

        raise ZapError(f"Unsupported statement node: {type(node).__name__}", node.line)

    def _gen_elif(self, node: IfStmt) -> None:
        self._emit(f"elif {self._gen_expr(node.condition)}:")
        self._gen_block(node.then_body)
        if node.else_body is not None:
            if len(node.else_body) == 1 and isinstance(node.else_body[0], IfStmt):
                self._gen_elif(node.else_body[0])
            else:
                self._emit("else:")
                self._gen_block(node.else_body)

    def _gen_serve(self, node: ServeStmt) -> None:
        route_entries: list[str] = []
        for route in node.routes:
            fn_name = self._fresh("route")
            path_code = self._gen_expr(route.path)
            self._emit(f"def {fn_name}(**__params):")
            self.indent_level += 1
            self._emit("locals().update(__params)")
            if isinstance(route.handler, list):
                for st in route.handler:
                    self._gen_stmt(st)
            else:
                self._emit(f"return {self._gen_expr(route.handler)}")
            self.indent_level -= 1
            route_entries.append(f"({path_code}, {fn_name})")

        routes_list = "[" + ", ".join(route_entries) + "]"
        self._emit(
            f"zap_serve({self._gen_expr(node.port)}, {routes_list}, is_public={node.is_public!r})"
        )

    def _gen_ui(self, node: UIStmt) -> None:
        inputs_spec: list[str] = []
        buttons_spec: list[str] = []
        input_names: list[str] = []

        for elem in node.elements:
            if isinstance(elem, UIInputDef):
                input_names.append(elem.name)
                inputs_spec.append(f"({elem.name!r}, {self._gen_expr(elem.label)})")

        for elem in node.elements:
            if isinstance(elem, UIButtonDef):
                fn_name = self._fresh("ui_action")
                self._emit(f"def {fn_name}(__inputs):")
                self.indent_level += 1
                for iname in input_names:
                    self._emit(f"{iname} = __inputs.get({iname!r}, '')")
                if isinstance(elem.action, list):
                    for st in elem.action:
                        self._gen_stmt(st)
                else:
                    self._emit(self._gen_expr(elem.action))
                self.indent_level -= 1
                buttons_spec.append(f"({self._gen_expr(elem.label)}, {fn_name})")

        self._emit(
            f"zap_ui({self._gen_expr(node.title)}, [{', '.join(inputs_spec)}], [{', '.join(buttons_spec)}])"
        )

    def _gen_every(self, node: EveryStmt) -> None:
        mult = TIME_UNIT_SECONDS.get(node.unit.lower())
        if mult is None:
            raise ZapError(f"Unknown time unit '{node.unit}'.", node.line)
        fn_name = self._fresh("every")
        self._emit(f"def {fn_name}():")
        self._gen_block(node.body)
        self._emit(f"zap_every(({self._gen_expr(node.interval)}) * {mult}, {fn_name})")

    def _gen_expr(self, node: Node) -> str:
        if isinstance(node, NumberLit):
            return repr(node.value)

        if isinstance(node, StringLit):
            if INTERP_RE.search(node.value):
                escaped = node.value.replace("\\", "\\\\").replace('"', '\\"')
                return f'f"{escaped}"'
            return repr(node.value)

        if isinstance(node, BoolLit):
            return "True" if node.value else "False"

        if isinstance(node, NullLit):
            return "None"

        if isinstance(node, IdentExpr):
            return node.name

        if isinstance(node, ListLit):
            items = ", ".join(self._gen_expr(el) for el in node.elements)
            return f"ZapList([{items}])"

        if isinstance(node, DictLit):
            pairs = ", ".join(f"{k!r}: {self._gen_expr(v)}" for k, v in node.pairs)
            return f"ZapDict({{{pairs}}})"

        if isinstance(node, HtmlLit):
            return f"zap_render_html({node.template!r}, {{**globals(), **locals()}})"

        if isinstance(node, UnaryExpr):
            operand = self._gen_expr(node.operand)
            if node.op == "#":
                return f"zap_len({operand})"
            if node.op == "not":
                return f"(not {operand})"
            return f"({node.op}{operand})"

        if isinstance(node, BinaryExpr):
            left = self._gen_expr(node.left)
            right = self._gen_expr(node.right)
            return f"({left} {node.op} {right})"

        if isinstance(node, PipeExpr):
            left = self._gen_expr(node.left)
            if isinstance(node.right, IdentExpr) and node.right.name == "say":
                return f"zap_say({left})"
            if isinstance(node.right, CallExpr):
                callee = self._gen_expr(node.right.callee)
                args = [self._gen_expr(a) for a in node.right.args]
                kwargs = [f"{k}={self._gen_expr(v)}" for k, v in node.right.kwargs]
                all_args = ", ".join([left, callee, *args, *kwargs])
                return f"zap_pipe({all_args})"
            right = self._gen_expr(node.right)
            return f"zap_pipe({left}, {right})"

        if isinstance(node, CallExpr):
            callee = self._gen_expr(node.callee)
            args = [self._gen_expr(a) for a in node.args]
            kwargs = [f"{k}={self._gen_expr(v)}" for k, v in node.kwargs]
            return f"{callee}({', '.join(args + kwargs)})"

        if isinstance(node, IndexExpr):
            return f"{self._gen_expr(node.target)}[{self._gen_expr(node.index)}]"

        if isinstance(node, AttrExpr):
            return f"{self._gen_expr(node.target)}.{node.attr}"

        if isinstance(node, FetchExpr):
            return f"zap_fetch({self._gen_expr(node.url)})"

        if isinstance(node, ScrapeExpr):
            url = self._gen_expr(node.url)
            sel = self._gen_expr(node.selector)
            if node.fallback_prompt is not None:
                fb = self._gen_expr(node.fallback_prompt)
                return f"zap_scrape({url}, {sel}, fallback_prompt={fb})"
            return f"zap_scrape({url}, {sel})"

        if isinstance(node, AskExpr):
            prompt = self._gen_expr(node.prompt)
            if node.schema is not None:
                return f"zap_ask({prompt}, schema={node.schema!r})"
            return f"zap_ask({prompt})"

        if isinstance(node, LoadExpr):
            return f"zap_load({self._gen_expr(node.filepath)})"

        if isinstance(node, CacheExpr):
            mult = TIME_UNIT_SECONDS.get(node.unit.lower())
            if mult is None:
                raise ZapError(f"Unknown cache time unit '{node.unit}'.", node.line)
            dur = self._gen_expr(node.duration)
            inner = self._gen_expr(node.expr)
            cache_key = f"{node.line}:{inner}"
            return f"zap_cache(({dur}) * {mult}, {cache_key!r}, lambda: {inner})"

        if isinstance(node, ParallelExpr):
            lambdas = ", ".join(f"lambda: {self._gen_expr(t)}" for t in node.tasks)
            return f"zap_parallel([{lambdas}])"

        raise ZapError(f"Unsupported expression node: {type(node).__name__}", node.line)


def generate_python(program: Program) -> str:
    return CodeGenerator().generate(program)
