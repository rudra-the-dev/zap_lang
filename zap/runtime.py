from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import json
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable


class ZapError(Exception):
    def __init__(self, message: str, line: int | None = None, col: int | None = None):
        self.raw_message = message
        self.line = line
        self.col = col
        location = ""
        if line is not None:
            location = f"Line {line}" + (f", Col {col}" if col is not None else "") + ": "
        super().__init__(f"[ZapError] {location}{message}")


class ZapList(list):
    def _translate_index(self, idx: int, allow_end: bool = False) -> int:
        if idx == 0:
            raise ZapError("Index 0 is invalid — Zap lists start at index 1.")
        if idx > 0:
            py_idx = idx - 1
            limit = len(self) if allow_end else len(self) - 1
            if py_idx > limit:
                raise ZapError(f"List index {idx} out of range (length is {len(self)}).")
            return py_idx
        py_idx = len(self) + idx
        if py_idx < 0:
            raise ZapError(f"List index {idx} out of range (length is {len(self)}).")
        return py_idx

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            start = None if index.start is None else (index.start - 1 if index.start > 0 else index.start)
            stop = index.stop
            return ZapList(super().__getitem__(slice(start, stop, index.step)))
        return super().__getitem__(self._translate_index(index))

    def __setitem__(self, index: int, value: Any) -> None:
        super().__setitem__(self._translate_index(index), wrap(value))

    def __delitem__(self, index: int) -> None:
        super().__delitem__(self._translate_index(index))

    def push(self, value: Any) -> "ZapList":
        self.append(wrap(value))
        return self

    @property
    def first(self) -> Any:
        return self[1]

    @property
    def last(self) -> Any:
        return self[-1]


class ZapDict(dict):
    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise ZapError(f"Object has no field '{key}'.") from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = wrap(value)

    def __delattr__(self, key: str) -> None:
        try:
            del self[key]
        except KeyError as exc:
            raise ZapError(f"Cannot delete missing field '{key}'.") from exc


def wrap(obj: Any) -> Any:
    if isinstance(obj, ZapList):
        return obj
    if isinstance(obj, list):
        return ZapList(wrap(item) for item in obj)
    if isinstance(obj, ZapDict):
        return obj
    if isinstance(obj, dict):
        return ZapDict({k: wrap(v) for k, v in obj.items()})
    return obj


def unwrap(obj: Any) -> Any:
    if isinstance(obj, list):
        return [unwrap(item) for item in obj]
    if isinstance(obj, dict):
        return {k: unwrap(v) for k, v in obj.items()}
    return obj


def zap_say(*args: Any) -> None:
    print(*args)


def zap_len(obj: Any) -> int:
    return len(obj)


def zap_pipe(value: Any, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    return wrap(func(value, *args, **kwargs))


def zap_fetch(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: Any = None,
    retries: int = 3,
    timeout: int = 15,
) -> Any:
    req_headers = {"User-Agent": "ZapLang/1.0"}
    if headers:
        req_headers.update(headers)

    data_bytes = None
    if body is not None:
        if isinstance(body, (dict, list)):
            data_bytes = json.dumps(unwrap(body)).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        else:
            data_bytes = str(body).encode("utf-8")

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url, data=data_bytes, headers=req_headers, method=method.upper()
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_text = resp.read().decode("utf-8", errors="replace")
                content_type = resp.headers.get("Content-Type", "")
                if "application/json" in content_type or raw_text.lstrip().startswith(("{", "[")):
                    try:
                        return wrap(json.loads(raw_text))
                    except json.JSONDecodeError:
                        return raw_text
                return raw_text
        except (urllib.error.URLError, TimeoutError) as err:
            last_err = err
            if attempt < retries:
                time.sleep(0.5 * attempt)

    raise ZapError(f"fetch failed for '{url}' after {retries} attempts: {last_err}")


def zap_scrape(
    url: str,
    selector: str,
    fallback_prompt: str | None = None,
    active_model: str | None = None,
) -> ZapList:
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:
        raise ZapError(
            "Web scraping requires 'beautifulsoup4'. Install it with: pip install beautifulsoup4"
        ) from exc

    html_text = zap_fetch(url)
    if not isinstance(html_text, str):
        html_text = json.dumps(unwrap(html_text))

    soup = BeautifulSoup(html_text, "html.parser")
    elements = soup.select(selector)

    if elements:
        results = [
            ZapDict({
                "text": el.get_text(strip=True),
                "href": el.get("href", ""),
                "src": el.get("src", ""),
                "html": str(el),
            })
            for el in elements
        ]
        return ZapList(results)

    if fallback_prompt:
        page_text = soup.get_text(" ", strip=True)[:6000]
        ai_prompt = (
            f"The CSS selector '{selector}' returned no results on {url}.\n"
            f"Task: {fallback_prompt}\n"
            f"Return a JSON array of objects, each with a 'text' field (and optional 'href').\n"
            f"Page text:\n{page_text}"
        )
        recovered = zap_ask(ai_prompt, model=active_model, expect_json=True)
        if isinstance(recovered, list):
            return wrap(recovered)
        return ZapList([ZapDict({"text": str(recovered), "href": ""})])

    return ZapList()


_ACTIVE_MODEL: str | None = None


def zap_set_model(model_name: str) -> None:
    global _ACTIVE_MODEL
    _ACTIVE_MODEL = model_name


def zap_ask(
    prompt: str,
    model: str | None = None,
    schema: dict[str, str] | None = None,
    expect_json: bool = False,
    endpoint: str = "http://localhost:11434/api/generate",
) -> Any:
    chosen_model = model or _ACTIVE_MODEL
    if not chosen_model:
        raise ZapError("No AI model set. Add 'ask model set <model_name>' at the top of your file.")

    final_prompt = prompt
    use_json = expect_json or (schema is not None)

    if schema:
        schema_desc = ", ".join(f'"{k}": <{v}>' for k, v in schema.items())
        final_prompt = (
            f"{prompt}\n\n"
            f"Respond ONLY with valid JSON matching this exact object shape: {{{schema_desc}}}"
        )

    payload: dict[str, Any] = {
        "model": chosen_model,
        "prompt": final_prompt,
        "stream": False,
    }
    if use_json:
        payload["format"] = "json"

    try:
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = data.get("response", "").strip()
    except urllib.error.URLError as exc:
        raise ZapError(
            f"Could not reach local Ollama server at {endpoint}. "
            f"Make sure Ollama is running ('ollama serve'). Details: {exc}"
        ) from exc

    if use_json:
        try:
            return wrap(json.loads(text))
        except json.JSONDecodeError as exc:
            raise ZapError(f"AI did not return valid JSON. Raw output: {text}") from exc

    return text


class ZapStore:
    def __init__(self, db_path: str = ".zap_store.db"):
        self.db_path = db_path
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )

    def set(self, key: str, value: Any) -> None:
        encoded = json.dumps(unwrap(value))
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO kv (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(key), encoded),
            )

    def get(self, key: str, default: Any = None) -> Any:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT value FROM kv WHERE key = ?", (str(key),)).fetchone()
        if row is None:
            return wrap(default)
        return wrap(json.loads(row[0]))

    def delete(self, key: str) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM kv WHERE key = ?", (str(key),))

    def keys(self) -> ZapList:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("SELECT key FROM kv").fetchall()
        return ZapList(r[0] for r in rows)


store = ZapStore()


def zap_load(filepath: str) -> Any:
    path = Path(filepath)
    if not path.exists():
        raise ZapError(f"File not found: '{filepath}'")

    ext = path.suffix.lower()
    if ext == ".json":
        return wrap(json.loads(path.read_text(encoding="utf-8")))
    if ext == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            return wrap(list(csv.DictReader(f)))
    return path.read_text(encoding="utf-8")


def zap_save(data: Any, filepath: str) -> None:
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    plain = unwrap(data)

    if ext == ".json":
        path.write_text(json.dumps(plain, indent=2, ensure_ascii=False), encoding="utf-8")
    elif ext == ".csv":
        if not isinstance(plain, list) or not plain or not isinstance(plain[0], dict):
            raise ZapError("Saving to .csv requires a non-empty list of objects.")
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(plain[0].keys()))
            writer.writeheader()
            writer.writerows(plain)
    else:
        path.write_text(str(plain), encoding="utf-8")


def zap_cache(ttl_seconds: float, cache_key: str, compute_fn: Callable[[], Any]) -> Any:
    cache_dir = Path(".zap_cache")
    cache_dir.mkdir(exist_ok=True)
    hashed = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
    cache_file = cache_dir / f"{hashed}.json"

    if cache_file.exists():
        try:
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            if time.time() - payload["ts"] < ttl_seconds:
                return wrap(payload["data"])
        except (json.JSONDecodeError, KeyError):
            pass

    result = compute_fn()
    cache_file.write_text(
        json.dumps({"ts": time.time(), "data": unwrap(result)}, ensure_ascii=False),
        encoding="utf-8",
    )
    return result


def zap_parallel(tasks: Iterable[Callable[[], Any]]) -> ZapList:
    task_list = list(tasks)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(task_list))) as pool:
        futures = [pool.submit(fn) for fn in task_list]
        return ZapList(wrap(f.result()) for f in futures)


def zap_show_table(data: Any) -> None:
    plain = unwrap(data)
    if not isinstance(plain, list) or not plain:
        print("(empty table)")
        return

    if not isinstance(plain[0], dict):
        plain = [{"#": i + 1, "Value": v} for i, v in enumerate(plain)]

    headers = list(plain[0].keys())
    rows = [[str(row.get(h, "")) for h in headers] for row in plain]
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]

    border = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"

    print(border)
    print(header_line)
    print(border)
    for row in rows:
        print("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |")
    print(border)
