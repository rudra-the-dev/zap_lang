from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .lexer import Token, TokenType
from .runtime import ZapError


@dataclass
class Node:
    line: int


@dataclass
class Program(Node):
    statements: list[Node] = field(default_factory=list)


@dataclass
class ModelSetStmt(Node):
    model_name: str


@dataclass
class LetStmt(Node):
    targets: list[str]
    value: Node
    type_hint: str | None = None
    is_destructured: bool = False


@dataclass
class AssignStmt(Node):
    target: Node
    op: str
    value: Node


@dataclass
class Param:
    name: str
    type_hint: str | None = None
    default: Node | None = None


@dataclass
class FnStmt(Node):
    name: str
    params: list[Param]
    body: list[Node]
    return_type: str | None = None


@dataclass
class ReturnStmt(Node):
    value: Node | None


@dataclass
class IfStmt(Node):
    condition: Node
    then_body: list[Node]
    else_body: list[Node] | None = None


@dataclass
class ForStmt(Node):
    var_name: str
    iterable: Node
    body: list[Node]


@dataclass
class WhileStmt(Node):
    condition: Node
    body: list[Node]


@dataclass
class SayStmt(Node):
    value: Node


@dataclass
class SaveStmt(Node):
    data: Node
    filepath: Node


@dataclass
class ShowTableStmt(Node):
    data: Node


@dataclass
class EmbedPythonStmt(Node):
    code: str


@dataclass
class RouteDef:
    path: Node
    handler: Node | list[Node]
    line: int


@dataclass
class ServeStmt(Node):
    port: Node
    routes: list[RouteDef]
    is_public: bool = False


@dataclass
class UIInputDef:
    name: str
    label: Node
    line: int


@dataclass
class UIButtonDef:
    label: Node
    action: Node | list[Node]
    line: int


@dataclass
class UIStmt(Node):
    title: Node
    elements: list[UIInputDef | UIButtonDef]


@dataclass
class EveryStmt(Node):
    interval: Node
    unit: str
    body: list[Node]


@dataclass
class WhenFileStmt(Node):
    folder: Node
    body: list[Node]


@dataclass
class WhenKeyStmt(Node):
    hotkey: Node
    body: list[Node]


@dataclass
class ExprStmt(Node):
    expr: Node


@dataclass
class NumberLit(Node):
    value: int | float


@dataclass
class StringLit(Node):
    value: str


@dataclass
class BoolLit(Node):
    value: bool


@dataclass
class NullLit(Node):
    pass


@dataclass
class IdentExpr(Node):
    name: str


@dataclass
class ListLit(Node):
    elements: list[Node]


@dataclass
class DictLit(Node):
    pairs: list[tuple[str, Node]]


@dataclass
class HtmlLit(Node):
    template: str


@dataclass
class UnaryExpr(Node):
    op: str
    operand: Node


@dataclass
class BinaryExpr(Node):
    left: Node
    op: str
    right: Node


@dataclass
class PipeExpr(Node):
    left: Node
    right: Node


@dataclass
class CallExpr(Node):
    callee: Node
    args: list[Node]
    kwargs: list[tuple[str, Node]] = field(default_factory=list)


@dataclass
class IndexExpr(Node):
    target: Node
    index: Node


@dataclass
class AttrExpr(Node):
    target: Node
    attr: str


@dataclass
class FetchExpr(Node):
    url: Node


@dataclass
class ScrapeExpr(Node):
    url: Node
    selector: Node
    fallback_prompt: Node | None = None


@dataclass
class AskExpr(Node):
    prompt: Node
    schema: dict[str, str] | None = None


@dataclass
class LoadExpr(Node):
    filepath: Node


@dataclass
class CacheExpr(Node):
    duration: Node
    unit: str
    expr: Node


@dataclass
class ParallelExpr(Node):
    tasks: list[Node]


ASSIGN_OPS = {
    TokenType.EQ: "=",
    TokenType.PLUSEQ: "+=",
    TokenType.MINUSEQ: "-=",
    TokenType.STAREQ: "*=",
    TokenType.SLASHEQ: "/=",
}


class Parser:
    def __init__(self, tokens: list[Token]):
        self.tokens = tokens
        self.pos = 0

    def _peek(self, offset: int = 0) -> Token:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def _advance(self) -> Token:
        tok = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def _check(self, *types: TokenType) -> bool:
        return self._peek().type in types

    def _match(self, *types: TokenType) -> Token | None:
        if self._peek().type in types:
            return self._advance()
        return None

    def _expect(self, tok_type: TokenType, message: str | None = None) -> Token:
        tok = self._peek()
        if tok.type != tok_type:
            msg = message or f"Expected {tok_type.name}, got '{tok.value or tok.type.name}'."
            raise ZapError(msg, tok.line, tok.col)
        return self._advance()

    def _skip_newlines(self) -> None:
        while self._check(TokenType.NEWLINE, TokenType.SEMICOLON):
            self._advance()

    def parse(self) -> Program:
        stmts: list[Node] = []
        self._skip_newlines()
        while not self._check(TokenType.EOF):
            stmts.append(self._parse_statement())
            self._skip_newlines()
        return Program(line=1, statements=stmts)

    def _parse_block(self) -> list[Node]:
        self._expect(TokenType.LBRACE, "Expected '{' to start block.")
        stmts: list[Node] = []
        self._skip_newlines()
        while not self._check(TokenType.RBRACE, TokenType.EOF):
            stmts.append(self._parse_statement())
            self._skip_newlines()
        self._expect(TokenType.RBRACE, "Expected '}' to close block.")
        return stmts

    def _parse_statement(self) -> Node:
        tok = self._peek()

        if tok.type == TokenType.ASK and self._peek(1).type == TokenType.MODEL:
            return self._parse_model_set()
        if tok.type == TokenType.LET:
            return self._parse_let()
        if tok.type == TokenType.FN:
            return self._parse_fn()
        if tok.type == TokenType.RETURN:
            return self._parse_return()
        if tok.type == TokenType.IF:
            return self._parse_if()
        if tok.type == TokenType.FOR:
            return self._parse_for()
        if tok.type == TokenType.WHILE:
            return self._parse_while()
        if tok.type == TokenType.SAY:
            return self._parse_say()
        if tok.type == TokenType.SAVE:
            return self._parse_save()
        if tok.type == TokenType.SHOW:
            return self._parse_show_table()
        if tok.type == TokenType.EMBED:
            return self._parse_embed_python()
        if tok.type == TokenType.SERVE:
            return self._parse_serve()
        if tok.type == TokenType.UI:
            return self._parse_ui()
        if tok.type == TokenType.EVERY:
            return self._parse_every()
        if tok.type == TokenType.WHEN:
            return self._parse_when()

        expr = self._parse_expression()
        if self._peek().type in ASSIGN_OPS:
            op_tok = self._advance()
            value = self._parse_expression()
            return AssignStmt(line=tok.line, target=expr, op=ASSIGN_OPS[op_tok.type], value=value)
        return ExprStmt(line=tok.line, expr=expr)

    def _parse_model_set(self) -> ModelSetStmt:
        start = self._expect(TokenType.ASK)
        self._expect(TokenType.MODEL)
        self._expect(TokenType.SET)
        parts: list[str] = []
        while not self._check(TokenType.NEWLINE, TokenType.SEMICOLON, TokenType.EOF):
            parts.append(self._advance().value)
        model_name = "".join(parts).strip()
        if not model_name:
            raise ZapError("Expected model name after 'ask model set'.", start.line, start.col)
        return ModelSetStmt(line=start.line, model_name=model_name)

    def _parse_let(self) -> LetStmt:
        start = self._expect(TokenType.LET)
        if self._match(TokenType.LBRACKET):
            targets: list[str] = []
            while not self._check(TokenType.RBRACKET, TokenType.EOF):
                targets.append(self._expect(TokenType.IDENT, "Expected variable name.").value)
                if not self._match(TokenType.COMMA):
                    break
            self._expect(TokenType.RBRACKET, "Expected ']' in destructuring assignment.")
            self._expect(TokenType.EQ, "Expected '=' after destructuring targets.")
            value = self._parse_expression()
            return LetStmt(line=start.line, targets=targets, value=value, is_destructured=True)

        name = self._expect(TokenType.IDENT, "Expected variable name after 'let'.").value
        type_hint: str | None = None
        if self._match(TokenType.COLON):
            type_hint = self._expect(TokenType.IDENT, "Expected type name after ':'.").value
        self._expect(TokenType.EQ, "Expected '=' in variable declaration.")
        value = self._parse_expression()
        return LetStmt(line=start.line, targets=[name], value=value, type_hint=type_hint)

    def _parse_fn(self) -> FnStmt:
        start = self._expect(TokenType.FN)
        name = self._expect(TokenType.IDENT, "Expected function name.").value
        self._expect(TokenType.LPAREN, "Expected '(' after function name.")
        params: list[Param] = []
        while not self._check(TokenType.RPAREN, TokenType.EOF):
            p_name = self._expect(TokenType.IDENT, "Expected parameter name.").value
            p_type: str | None = None
            p_default: Node | None = None
            if self._match(TokenType.COLON):
                p_type = self._expect(TokenType.IDENT, "Expected parameter type.").value
            if self._match(TokenType.EQ):
                p_default = self._parse_expression()
            params.append(Param(name=p_name, type_hint=p_type, default=p_default))
            if not self._match(TokenType.COMMA):
                break
        self._expect(TokenType.RPAREN, "Expected ')' after parameters.")
        return_type: str | None = None
        if self._match(TokenType.ARROW):
            return_type = self._expect(TokenType.IDENT, "Expected return type after '->'.").value
        body = self._parse_block()
        return FnStmt(line=start.line, name=name, params=params, body=body, return_type=return_type)

    def _parse_return(self) -> ReturnStmt:
        start = self._expect(TokenType.RETURN)
        if self._check(TokenType.NEWLINE, TokenType.SEMICOLON, TokenType.RBRACE, TokenType.EOF):
            return ReturnStmt(line=start.line, value=None)
        return ReturnStmt(line=start.line, value=self._parse_expression())

    def _parse_if(self) -> IfStmt:
        start = self._expect(TokenType.IF)
        condition = self._parse_expression()
        if self._match(TokenType.ARROW):
            then_body = [self._parse_statement()]
        else:
            then_body = self._parse_block()

        else_body: list[Node] | None = None
        if self._match(TokenType.ELSE):
            if self._check(TokenType.IF):
                else_body = [self._parse_if()]
            elif self._match(TokenType.ARROW):
                else_body = [self._parse_statement()]
            else:
                else_body = self._parse_block()
        return IfStmt(line=start.line, condition=condition, then_body=then_body, else_body=else_body)

    def _parse_for(self) -> ForStmt:
        start = self._expect(TokenType.FOR)
        var_name = self._expect(TokenType.IDENT, "Expected loop variable name.").value
        self._expect(TokenType.IN, "Expected 'in' in for loop.")
        iterable = self._parse_expression()
        body = self._parse_block()
        return ForStmt(line=start.line, var_name=var_name, iterable=iterable, body=body)

    def _parse_while(self) -> WhileStmt:
        start = self._expect(TokenType.WHILE)
        condition = self._parse_expression()
        body = self._parse_block()
        return WhileStmt(line=start.line, condition=condition, body=body)

    def _parse_say(self) -> SayStmt:
        start = self._expect(TokenType.SAY)
        return SayStmt(line=start.line, value=self._parse_expression())

    def _parse_save(self) -> SaveStmt:
        start = self._expect(TokenType.SAVE)
        data = self._parse_expression()
        self._expect(TokenType.TO, "Expected 'to' after data in save statement.")
        filepath = self._parse_expression()
        return SaveStmt(line=start.line, data=data, filepath=filepath)

    def _parse_show_table(self) -> ShowTableStmt:
        start = self._expect(TokenType.SHOW)
        self._expect(TokenType.TABLE, "Expected 'table' after 'show'.")
        data = self._parse_expression()
        return ShowTableStmt(line=start.line, data=data)

    def _parse_embed_python(self) -> EmbedPythonStmt:
        start = self._expect(TokenType.EMBED)
        self._expect(TokenType.PYTHON, "Expected 'python' after 'embed'.")
        raw = self._expect(TokenType.RAW_BLOCK, "Expected '{ ... }' block after 'embed python'.")
        return EmbedPythonStmt(line=start.line, code=raw.value)

    def _parse_serve(self) -> ServeStmt:
        start = self._expect(TokenType.SERVE)
        is_public = bool(self._match(TokenType.PUBLIC))
        self._expect(TokenType.ON, "Expected 'on <port>' in serve statement.")
        port = self._parse_expression()
        self._expect(TokenType.LBRACE, "Expected '{' to open serve block.")
        routes: list[RouteDef] = []
        self._skip_newlines()
        while not self._check(TokenType.RBRACE, TokenType.EOF):
            r_tok = self._expect(TokenType.ROUTE, "Expected 'route' inside serve block.")
            path = self._parse_expression()
            self._expect(TokenType.ARROW, "Expected '->' after route path.")
            if self._check(TokenType.LBRACE):
                handler: Node | list[Node] = self._parse_block()
            elif self._check(TokenType.RETURN):
                handler = [self._parse_return()]
            else:
                handler = self._parse_expression()
            routes.append(RouteDef(path=path, handler=handler, line=r_tok.line))
            self._skip_newlines()
        self._expect(TokenType.RBRACE, "Expected '}' to close serve block.")
        return ServeStmt(line=start.line, port=port, routes=routes, is_public=is_public)

    def _parse_ui(self) -> UIStmt:
        start = self._expect(TokenType.UI)
        title = self._parse_expression()
        self._expect(TokenType.LBRACE, "Expected '{' to open ui block.")
        elements: list[UIInputDef | UIButtonDef] = []
        self._skip_newlines()
        while not self._check(TokenType.RBRACE, TokenType.EOF):
            if self._check(TokenType.INPUT):
                i_tok = self._advance()
                name = self._expect(TokenType.IDENT, "Expected input field name.").value
                label = self._parse_expression()
                elements.append(UIInputDef(name=name, label=label, line=i_tok.line))
            elif self._check(TokenType.BUTTON):
                b_tok = self._advance()
                label = self._parse_expression()
                self._expect(TokenType.ARROW, "Expected '->' after button label.")
                if self._check(TokenType.LBRACE):
                    action: Node | list[Node] = self._parse_block()
                else:
                    action = [self._parse_statement()]
                elements.append(UIButtonDef(label=label, action=action, line=b_tok.line))
            else:
                bad = self._peek()
                raise ZapError(
                    f"Unexpected '{bad.value}' inside ui block. Expected 'input' or 'button'.",
                    bad.line,
                    bad.col,
                )
            self._skip_newlines()
        self._expect(TokenType.RBRACE, "Expected '}' to close ui block.")
        return UIStmt(line=start.line, title=title, elements=elements)

    def _parse_every(self) -> EveryStmt:
        start = self._expect(TokenType.EVERY)
        interval = self._parse_expression()
        unit = self._expect(TokenType.IDENT, "Expected time unit (seconds, minutes, hours).").value
        body = self._parse_block()
        return EveryStmt(line=start.line, interval=interval, unit=unit, body=body)

    def _parse_when(self) -> Node:
        start = self._expect(TokenType.WHEN)
        if self._match(TokenType.FILE):
            self._expect(TokenType.ADDED, "Expected 'added' after 'when file'.")
            self._expect(TokenType.TO, "Expected 'to' after 'when file added'.")
            folder = self._parse_expression()
            body = self._parse_block()
            return WhenFileStmt(line=start.line, folder=folder, body=body)
        if self._match(TokenType.KEY):
            hotkey = self._parse_expression()
            self._expect(TokenType.PRESSED, "Expected 'pressed' after hotkey.")
            body = self._parse_block()
            return WhenKeyStmt(line=start.line, hotkey=hotkey, body=body)
        bad = self._peek()
        raise ZapError("Expected 'file' or 'key' after 'when'.", bad.line, bad.col)

    def _parse_expression(self) -> Node:
        return self._parse_pipe()

    def _parse_pipe(self) -> Node:
        expr = self._parse_or()
        while self._match(TokenType.PIPE):
            right = self._parse_or()
            expr = PipeExpr(line=expr.line, left=expr, right=right)
        return expr

    def _parse_or(self) -> Node:
        expr = self._parse_and()
        while self._match(TokenType.OR):
            right = self._parse_and()
            expr = BinaryExpr(line=expr.line, left=expr, op="or", right=right)
        return expr

    def _parse_and(self) -> Node:
        expr = self._parse_equality()
        while self._match(TokenType.AND):
            right = self._parse_equality()
            expr = BinaryExpr(line=expr.line, left=expr, op="and", right=right)
        return expr

    def _parse_equality(self) -> Node:
        expr = self._parse_comparison()
        while self._check(TokenType.EQEQ, TokenType.NEQ):
            op = self._advance().value
            right = self._parse_comparison()
            expr = BinaryExpr(line=expr.line, left=expr, op=op, right=right)
        return expr

    def _parse_comparison(self) -> Node:
        expr = self._parse_additive()
        while self._check(TokenType.LT, TokenType.LTE, TokenType.GT, TokenType.GTE, TokenType.IN):
            op = self._advance().value
            right = self._parse_additive()
            expr = BinaryExpr(line=expr.line, left=expr, op=op, right=right)
        return expr

    def _parse_additive(self) -> Node:
        expr = self._parse_multiplicative()
        while self._check(TokenType.PLUS, TokenType.MINUS):
            op = self._advance().value
            right = self._parse_multiplicative()
            expr = BinaryExpr(line=expr.line, left=expr, op=op, right=right)
        return expr

    def _parse_multiplicative(self) -> Node:
        expr = self._parse_unary()
        while self._check(TokenType.STAR, TokenType.SLASH, TokenType.PERCENT):
            op = self._advance().value
            right = self._parse_unary()
            expr = BinaryExpr(line=expr.line, left=expr, op=op, right=right)
        return expr

    def _parse_unary(self) -> Node:
        if self._check(TokenType.MINUS, TokenType.NOT, TokenType.HASH):
            tok = self._advance()
            operand = self._parse_unary()
            return UnaryExpr(line=tok.line, op=tok.value, operand=operand)
        return self._parse_special_expr()

    def _parse_special_expr(self) -> Node:
        tok = self._peek()

        if tok.type == TokenType.FETCH:
            self._advance()
            return FetchExpr(line=tok.line, url=self._parse_unary())

        if tok.type == TokenType.SCRAPE:
            self._advance()
            url = self._parse_unary()
            self._expect(TokenType.ARROW, "Expected '->' after scrape URL.")
            selector = self._parse_unary()
            fallback: Node | None = None
            if self._check(TokenType.OR) and self._peek(1).type == TokenType.ASK:
                self._advance()
                self._advance()
                fallback = self._parse_unary()
            return ScrapeExpr(line=tok.line, url=url, selector=selector, fallback_prompt=fallback)

        if tok.type == TokenType.ASK:
            self._advance()
            prompt = self._parse_additive()
            schema: dict[str, str] | None = None
            if self._match(TokenType.AS):
                schema = self._parse_schema_block()
            return AskExpr(line=tok.line, prompt=prompt, schema=schema)

        if tok.type == TokenType.LOAD:
            self._advance()
            return LoadExpr(line=tok.line, filepath=self._parse_unary())

        if tok.type == TokenType.CACHE:
            self._advance()
            duration = self._parse_primary()
            unit = self._expect(TokenType.IDENT, "Expected time unit after cache duration.").value
            target_expr = self._parse_special_expr()
            return CacheExpr(line=tok.line, duration=duration, unit=unit, expr=target_expr)

        if tok.type == TokenType.PARALLEL:
            self._advance()
            self._expect(TokenType.LBRACKET, "Expected '[' after 'parallel'.")
            tasks: list[Node] = []
            self._skip_newlines()
            while not self._check(TokenType.RBRACKET, TokenType.EOF):
                tasks.append(self._parse_expression())
                self._skip_newlines()
                if not self._match(TokenType.COMMA):
                    break
                self._skip_newlines()
            self._expect(TokenType.RBRACKET, "Expected ']' after parallel tasks.")
            return ParallelExpr(line=tok.line, tasks=tasks)

        if tok.type == TokenType.HTML:
            self._advance()
            raw = self._expect(TokenType.RAW_BLOCK, "Expected '{ ... }' after 'html'.")
            return HtmlLit(line=tok.line, template=raw.value)

        return self._parse_postfix()

    def _parse_schema_block(self) -> dict[str, str]:
        self._expect(TokenType.LBRACE, "Expected '{' for structured AI schema.")
        schema: dict[str, str] = {}
        self._skip_newlines()
        while not self._check(TokenType.RBRACE, TokenType.EOF):
            key = self._expect(TokenType.IDENT, "Expected field name in schema.").value
            self._expect(TokenType.COLON, "Expected ':' after schema field name.")
            val_type = self._expect(TokenType.IDENT, "Expected field type in schema.").value
            schema[key] = val_type
            self._skip_newlines()
            if not self._match(TokenType.COMMA):
                break
            self._skip_newlines()
        self._expect(TokenType.RBRACE, "Expected '}' to close schema.")
        return schema

    def _parse_postfix(self) -> Node:
        expr = self._parse_primary()
        while True:
            if self._match(TokenType.LPAREN):
                args: list[Node] = []
                kwargs: list[tuple[str, Node]] = []
                self._skip_newlines()
                while not self._check(TokenType.RPAREN, TokenType.EOF):
                    if self._check(TokenType.IDENT) and self._peek(1).type == TokenType.EQ:
                        k_name = self._advance().value
                        self._advance()
                        kwargs.append((k_name, self._parse_expression()))
                    else:
                        args.append(self._parse_expression())
                    self._skip_newlines()
                    if not self._match(TokenType.COMMA):
                        break
                    self._skip_newlines()
                self._expect(TokenType.RPAREN, "Expected ')' after arguments.")
                expr = CallExpr(line=expr.line, callee=expr, args=args, kwargs=kwargs)
            elif self._match(TokenType.LBRACKET):
                idx = self._parse_expression()
                self._expect(TokenType.RBRACKET, "Expected ']' after index.")
                expr = IndexExpr(line=expr.line, target=expr, index=idx)
            elif self._match(TokenType.DOT):
                attr = self._advance()
                if attr.type not in (TokenType.IDENT, TokenType.SET, TokenType.IN, TokenType.TABLE):
                    if not attr.value.isidentifier():
                        raise ZapError(f"Expected attribute name after '.'.", attr.line, attr.col)
                expr = AttrExpr(line=expr.line, target=expr, attr=attr.value)
            else:
                break
        return expr

    def _parse_primary(self) -> Node:
        tok = self._peek()

        if tok.type == TokenType.NUMBER:
            self._advance()
            val: int | float = float(tok.value) if "." in tok.value else int(tok.value)
            return NumberLit(line=tok.line, value=val)

        if tok.type == TokenType.STRING:
            self._advance()
            return StringLit(line=tok.line, value=tok.value)

        if tok.type == TokenType.TRUE:
            self._advance()
            return BoolLit(line=tok.line, value=True)

        if tok.type == TokenType.FALSE:
            self._advance()
            return BoolLit(line=tok.line, value=False)

        if tok.type == TokenType.NULL:
            self._advance()
            return NullLit(line=tok.line)

        if tok.type == TokenType.IDENT:
            self._advance()
            return IdentExpr(line=tok.line, name=tok.value)

        if tok.type == TokenType.LPAREN:
            self._advance()
            expr = self._parse_expression()
            self._expect(TokenType.RPAREN, "Expected ')' after expression.")
            return expr

        if tok.type == TokenType.LBRACKET:
            self._advance()
            elements: list[Node] = []
            self._skip_newlines()
            while not self._check(TokenType.RBRACKET, TokenType.EOF):
                elements.append(self._parse_expression())
                self._skip_newlines()
                if not self._match(TokenType.COMMA):
                    break
                self._skip_newlines()
            self._expect(TokenType.RBRACKET, "Expected ']' to close list.")
            return ListLit(line=tok.line, elements=elements)

        if tok.type == TokenType.LBRACE:
            self._advance()
            pairs: list[tuple[str, Node]] = []
            self._skip_newlines()
            while not self._check(TokenType.RBRACE, TokenType.EOF):
                key_tok = self._advance()
                if key_tok.type not in (TokenType.IDENT, TokenType.STRING):
                    raise ZapError("Expected key name in object literal.", key_tok.line, key_tok.col)
                self._expect(TokenType.COLON, "Expected ':' after object key.")
                val_expr = self._parse_expression()
                pairs.append((key_tok.value, val_expr))
                self._skip_newlines()
                if not self._match(TokenType.COMMA):
                    break
                self._skip_newlines()
            self._expect(TokenType.RBRACE, "Expected '}' to close object literal.")
            return DictLit(line=tok.line, pairs=pairs)

        raise ZapError(f"Unexpected token '{tok.value or tok.type.name}'.", tok.line, tok.col)


def parse(tokens: list[Token]) -> Program:
    return Parser(tokens).parse()
