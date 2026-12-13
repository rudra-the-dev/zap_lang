from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

from .runtime import ZapError


class TokenType(Enum):
    NUMBER = auto()
    STRING = auto()
    IDENT = auto()
    RAW_BLOCK = auto()

    LET = auto()
    FN = auto()
    RETURN = auto()
    IF = auto()
    ELSE = auto()
    FOR = auto()
    IN = auto()
    WHILE = auto()
    SAY = auto()
    FETCH = auto()
    SCRAPE = auto()
    ASK = auto()
    MODEL = auto()
    SET = auto()
    AS = auto()
    HTML = auto()
    SERVE = auto()
    ON = auto()
    PUBLIC = auto()
    ROUTE = auto()
    UI = auto()
    INPUT = auto()
    BUTTON = auto()
    LOAD = auto()
    SAVE = auto()
    TO = auto()
    PARALLEL = auto()
    EVERY = auto()
    WHEN = auto()
    FILE = auto()
    ADDED = auto()
    KEY = auto()
    PRESSED = auto()
    CACHE = auto()
    SHOW = auto()
    TABLE = auto()
    EMBED = auto()
    PYTHON = auto()
    TRUE = auto()
    FALSE = auto()
    NULL = auto()
    AND = auto()
    OR = auto()
    NOT = auto()

    PLUS = auto()
    MINUS = auto()
    STAR = auto()
    SLASH = auto()
    PERCENT = auto()
    HASH = auto()

    EQ = auto()
    EQEQ = auto()
    NEQ = auto()
    LT = auto()
    LTE = auto()
    GT = auto()
    GTE = auto()
    PLUSEQ = auto()
    MINUSEQ = auto()
    STAREQ = auto()
    SLASHEQ = auto()

    PIPE = auto()
    ARROW = auto()

    LPAREN = auto()
    RPAREN = auto()
    LBRACE = auto()
    RBRACE = auto()
    LBRACKET = auto()
    RBRACKET = auto()
    COMMA = auto()
    COLON = auto()
    DOT = auto()
    SEMICOLON = auto()

    NEWLINE = auto()
    EOF = auto()


KEYWORDS: dict[str, TokenType] = {
    "let": TokenType.LET,
    "fn": TokenType.FN,
    "return": TokenType.RETURN,
    "if": TokenType.IF,
    "else": TokenType.ELSE,
    "for": TokenType.FOR,
    "in": TokenType.IN,
    "while": TokenType.WHILE,
    "say": TokenType.SAY,
    "fetch": TokenType.FETCH,
    "scrape": TokenType.SCRAPE,
    "ask": TokenType.ASK,
    "model": TokenType.MODEL,
    "set": TokenType.SET,
    "as": TokenType.AS,
    "html": TokenType.HTML,
    "serve": TokenType.SERVE,
    "on": TokenType.ON,
    "public": TokenType.PUBLIC,
    "route": TokenType.ROUTE,
    "ui": TokenType.UI,
    "input": TokenType.INPUT,
    "button": TokenType.BUTTON,
    "load": TokenType.LOAD,
    "save": TokenType.SAVE,
    "to": TokenType.TO,
    "parallel": TokenType.PARALLEL,
    "every": TokenType.EVERY,
    "when": TokenType.WHEN,
    "file": TokenType.FILE,
    "added": TokenType.ADDED,
    "key": TokenType.KEY,
    "pressed": TokenType.PRESSED,
    "cache": TokenType.CACHE,
    "show": TokenType.SHOW,
    "table": TokenType.TABLE,
    "embed": TokenType.EMBED,
    "python": TokenType.PYTHON,
    "true": TokenType.TRUE,
    "false": TokenType.FALSE,
    "null": TokenType.NULL,
    "and": TokenType.AND,
    "or": TokenType.OR,
    "not": TokenType.NOT,
}

TWO_CHAR_OPS: dict[str, TokenType] = {
    "|>": TokenType.PIPE,
    "->": TokenType.ARROW,
    "==": TokenType.EQEQ,
    "!=": TokenType.NEQ,
    "<=": TokenType.LTE,
    ">=": TokenType.GTE,
    "+=": TokenType.PLUSEQ,
    "-=": TokenType.MINUSEQ,
    "*=": TokenType.STAREQ,
    "/=": TokenType.SLASHEQ,
}

ONE_CHAR_TOKENS: dict[str, TokenType] = {
    "+": TokenType.PLUS,
    "-": TokenType.MINUS,
    "*": TokenType.STAR,
    "/": TokenType.SLASH,
    "%": TokenType.PERCENT,
    "=": TokenType.EQ,
    "<": TokenType.LT,
    ">": TokenType.GT,
    "(": TokenType.LPAREN,
    ")": TokenType.RPAREN,
    "{": TokenType.LBRACE,
    "}": TokenType.RBRACE,
    "[": TokenType.LBRACKET,
    "]": TokenType.RBRACKET,
    ",": TokenType.COMMA,
    ":": TokenType.COLON,
    ".": TokenType.DOT,
    ";": TokenType.SEMICOLON,
}

ESCAPE_MAP: dict[str, str] = {
    "n": "\n",
    "t": "\t",
    "r": "\r",
    "\\": "\\",
    '"': '"',
    "'": "'",
}


@dataclass(frozen=True)
class Token:
    type: TokenType
    value: str
    line: int
    col: int


class Lexer:
    def __init__(self, source: str):
        self.source = source
        self.length = len(source)
        self.pos = 0
        self.line = 1
        self.col = 1
        self.tokens: list[Token] = []

    def _peek(self, offset: int = 0) -> str:
        idx = self.pos + offset
        if idx >= self.length:
            return "\0"
        return self.source[idx]

    def _advance(self) -> str:
        ch = self.source[self.pos]
        self.pos += 1
        if ch == "\n":
            self.line += 1
            self.col = 1
        else:
            self.col += 1
        return ch

    def _skip_line_comment(self) -> None:
        while self.pos < self.length and self._peek() != "\n":
            self._advance()

    def _skip_horizontal_whitespace(self) -> None:
        while self.pos < self.length and self._peek() in (" ", "\t", "\r"):
            self._advance()

    def _read_string(self) -> Token:
        start_line, start_col = self.line, self.col
        quote = self._advance()
        chars: list[str] = []

        while self.pos < self.length:
            ch = self._peek()
            if ch == quote:
                self._advance()
                return Token(TokenType.STRING, "".join(chars), start_line, start_col)
            if ch == "\n":
                raise ZapError("Unterminated string literal.", start_line, start_col)
            if ch == "\\":
                self._advance()
                if self.pos >= self.length:
                    raise ZapError("Unterminated escape sequence.", self.line, self.col)
                esc = self._advance()
                chars.append(ESCAPE_MAP.get(esc, "\\" + esc))
            else:
                chars.append(self._advance())

        raise ZapError("Unterminated string literal.", start_line, start_col)

    def _read_number(self) -> Token:
        start_line, start_col = self.line, self.col
        chars: list[str] = []
        has_dot = False

        while self.pos < self.length:
            ch = self._peek()
            if ch.isdigit():
                chars.append(self._advance())
            elif ch == "." and not has_dot and self._peek(1).isdigit():
                has_dot = True
                chars.append(self._advance())
            else:
                break

        return Token(TokenType.NUMBER, "".join(chars), start_line, start_col)

    def _read_ident_or_keyword(self) -> Token:
        start_line, start_col = self.line, self.col
        chars: list[str] = []

        while self.pos < self.length and (self._peek().isalnum() or self._peek() == "_"):
            chars.append(self._advance())

        text = "".join(chars)
        tok_type = KEYWORDS.get(text, TokenType.IDENT)
        return Token(tok_type, text, start_line, start_col)

    def _read_raw_block(self, respect_quotes: bool) -> Token:
        start_line, start_col = self.line, self.col
        if self._peek() != "{":
            raise ZapError("Expected '{' to start raw block.", start_line, start_col)
        self._advance()

        depth = 1
        chars: list[str] = []
        in_quote: str | None = None

        while self.pos < self.length and depth > 0:
            ch = self._advance()

            if respect_quotes:
                if in_quote:
                    chars.append(ch)
                    if ch == "\\" and self.pos < self.length:
                        chars.append(self._advance())
                    elif ch == in_quote:
                        in_quote = None
                    continue
                if ch in ('"', "'"):
                    in_quote = ch
                    chars.append(ch)
                    continue

            if ch == "{":
                depth += 1
                chars.append(ch)
            elif ch == "}":
                depth -= 1
                if depth > 0:
                    chars.append(ch)
            else:
                chars.append(ch)

        if depth != 0:
            raise ZapError("Unterminated '{' raw block.", start_line, start_col)

        return Token(TokenType.RAW_BLOCK, "".join(chars), start_line, start_col)

    def _maybe_capture_raw_block(self, last_token: Token) -> None:
        is_html = last_token.type == TokenType.HTML
        is_embed_python = (
            last_token.type == TokenType.PYTHON
            and len(self.tokens) >= 2
            and self.tokens[-2].type == TokenType.EMBED
        )
        if not (is_html or is_embed_python):
            return

        saved_pos, saved_line, saved_col = self.pos, self.line, self.col
        while self.pos < self.length and self._peek() in (" ", "\t", "\r", "\n"):
            self._advance()

        if self._peek() == "{":
            self.tokens.append(self._read_raw_block(respect_quotes=is_embed_python))
        else:
            self.pos, self.line, self.col = saved_pos, saved_line, saved_col

    def tokenize(self) -> list[Token]:
        while self.pos < self.length:
            self._skip_horizontal_whitespace()
            if self.pos >= self.length:
                break

            ch = self._peek()

            if ch == "\n":
                line, col = self.line, self.col
                self._advance()
                if self.tokens and self.tokens[-1].type != TokenType.NEWLINE:
                    self.tokens.append(Token(TokenType.NEWLINE, "\n", line, col))
                continue

            if ch == "/" and self._peek(1) == "/":
                self._skip_line_comment()
                continue

            if ch == "#":
                nxt = self._peek(1)
                if nxt.isalpha() or nxt in ("_", "("):
                    line, col = self.line, self.col
                    self._advance()
                    self.tokens.append(Token(TokenType.HASH, "#", line, col))
                else:
                    self._skip_line_comment()
                continue

            if ch in ('"', "'"):
                self.tokens.append(self._read_string())
                continue

            if ch.isdigit():
                self.tokens.append(self._read_number())
                continue

            if ch.isalpha() or ch == "_":
                tok = self._read_ident_or_keyword()
                self.tokens.append(tok)
                self._maybe_capture_raw_block(tok)
                continue

            two = ch + self._peek(1)
            if two in TWO_CHAR_OPS:
                line, col = self.line, self.col
                self._advance()
                self._advance()
                self.tokens.append(Token(TWO_CHAR_OPS[two], two, line, col))
                continue

            if ch in ONE_CHAR_TOKENS:
                line, col = self.line, self.col
                self._advance()
                self.tokens.append(Token(ONE_CHAR_TOKENS[ch], ch, line, col))
                continue

            raise ZapError(f"Unexpected character '{ch}'.", self.line, self.col)

        self.tokens.append(Token(TokenType.EOF, "", self.line, self.col))
        return self.tokens


def tokenize(source: str) -> list[Token]:
    return Lexer(source).tokenize()
