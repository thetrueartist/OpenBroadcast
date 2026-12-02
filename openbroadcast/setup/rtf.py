"""Plain text from an RTF document, for showing NVIDIA's licence as NVIDIA's installer shows it.

Handles what licence documents use: paragraphs, tabs, \\'hh and \\uN characters, ignorable and
table groups (fonts, colours, styles, document information) and Word's automatic list numbering
(\\lsN with \\ilvlN against the document's list table), so section numbers such as "8.5" read as in
NVIDIA's PDF. It only reads: nothing in the document is interpreted beyond text and numbering.
"""
from __future__ import annotations

import re

_SKIP = {"fonttbl", "colortbl", "stylesheet", "info", "pict", "header", "footer", "headerl", "headerr",
         "footerl", "footerr", "listtable", "listoverridetable", "rsidtbl", "generator", "xmlnstbl",
         "themedata", "colorschememapping", "latentstyles", "datastore", "filetbl", "revtbl", "pgdsctbl",
         "listtext", "pntext"}
_TOKEN = re.compile(rb"\\([a-zA-Z]+)(-?\d+)? ?|\\'([0-9a-fA-F]{2})|\\([^a-zA-Z])|([{}])|([^\\{}\r\n]+)|[\r\n]+")
_CHARS = {"emdash": "\u2014", "endash": "\u2013", "bullet": "\u2022", "lquote": "\u2018", "rquote": "\u2019",
          "ldblquote": "\u201c", "rdblquote": "\u201d"}


def _group_end(rtf: bytes, i: int) -> int:
    """Index just past the group that starts with the '{' at i."""
    depth, n = 0, len(rtf)
    while i < n:
        c = rtf[i]
        if c == 0x5C:                       # backslash: skip the escaped character
            i += 2
            continue
        if c == 0x7B:
            depth += 1
        elif c == 0x7D:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def _subgroups(rtf: bytes, start: int, end: int, word: bytes):
    pat = re.compile(rb"\{(?:\\\*)?\\" + word + rb"(?![a-zA-Z])")
    i = start + 1
    while True:
        m = pat.search(rtf, i, end)
        if not m:
            return
        e = _group_end(rtf, m.start())
        yield m.start(), e
        i = e


def _roman(n: int) -> str:
    out = ""
    for v, s in ((1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
                 (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        while n >= v:
            out, n = out + s, n - v
    return out


def _fmt(n: int, nfc: int) -> str:
    if nfc == 1:
        return _roman(n).upper()
    if nfc == 2:
        return _roman(n)
    if nfc in (3, 4):
        s = chr(ord("A") + (n - 1) % 26)
        return s if nfc == 3 else s.lower()
    return str(n)


def _lists(rtf: bytes) -> dict:
    """{ls number: [(nfc, startat, template), ... per level]} where template mixes str and level indexes."""
    m = re.search(rb"\\listtable(?![a-zA-Z])", rtf)
    if not m:
        return {}
    start = rtf.rfind(b"{", 0, m.start())
    end = _group_end(rtf, start)
    by_id = {}
    for s, e in _subgroups(rtf, start, end, b"list"):
        body = rtf[s:e]
        levels = []
        for ls_, le in _subgroups(body, 0, len(body), b"listlevel"):
            lv = body[ls_:le]
            nfc = int((re.search(rb"\\levelnfc(\d+)", lv) or [0, b"0"])[1])
            start_at = int((re.search(rb"\\levelstartat(\d+)", lv) or [0, b"1"])[1])
            tmpl = []
            t = re.search(rb"\\leveltext[^{};]*?((?:\\'[0-9a-fA-F]{2}|[^;{}\\])*);", lv)
            if t:
                raw = re.findall(rb"\\'([0-9a-fA-F]{2})|([^\\])", t.group(1))
                chars = [int(h, 16) if h else lit[0] for h, lit in raw]
                for c in chars[1:1 + (chars[0] if chars else 0)]:
                    tmpl.append(c if c < 9 else chr(c))
            levels.append((nfc, start_at, tmpl))
        # the list's id follows its level groups
        lid = re.search(rb"\\listid(-?\d+)", body[body.rfind(b"\\listid"):]) if b"\\listid" in body else None
        if lid:
            by_id[int(lid.group(1))] = levels
    out = {}
    m = re.search(rb"\\listoverridetable(?![a-zA-Z])", rtf)
    if m:
        start = rtf.rfind(b"{", 0, m.start())
        end = _group_end(rtf, start)
        for s, e in _subgroups(rtf, start, end, b"listoverride"):
            g = rtf[s:e]
            lid = re.search(rb"\\listid(-?\d+)", g)
            ls = re.search(rb"\\ls(\d+)", g)
            if lid and ls and int(lid.group(1)) in by_id:
                out[int(ls.group(1))] = by_id[int(lid.group(1))]
    return out


def rtf_to_text(rtf: bytes, codepage: str = "cp1252") -> str:
    lists = _lists(rtf)
    counters: dict = {}
    out, stack, skip, uc, pending_skip = [], [], False, 1, 0
    para = {"ls": None, "ilvl": 0, "numbered": False}

    def number():
        if para["numbered"] or para["ls"] not in lists:
            return
        para["numbered"] = True
        levels = lists[para["ls"]]
        lv = min(para["ilvl"], len(levels) - 1)
        nfc, start_at, tmpl = levels[lv]
        if nfc in (23, 255):                    # bullet / no number
            out.append("\u2022 " if nfc == 23 else "")
            return
        c = counters.setdefault(para["ls"], [0] * 9)
        c[lv] = c[lv] + 1 if c[lv] else start_at
        for d in range(lv + 1, 9):
            c[d] = 0
        label = "".join(_fmt(c[x] or levels[x][1], levels[x][0]) if isinstance(x, int) and x < len(levels) else
                        (x if isinstance(x, str) else "") for x in tmpl)
        out.append(label + " ")

    for m in _TOKEN.finditer(rtf):
        word, arg, hexc, sym, brace, text = m.groups()
        if brace == b"{":
            stack.append((skip, uc))
            continue
        if brace == b"}":
            skip, uc = stack.pop() if stack else (False, 1)
            continue
        if sym is not None:
            if sym == b"*":
                skip = True
            elif not skip and sym in (b"\\", b"{", b"}"):
                number(); out.append(sym.decode())
            elif not skip and sym == b"~":
                out.append("\u00a0")
            elif not skip and sym == b"_":
                out.append("-")
            continue
        if word is not None:
            w = word.decode()
            if w in _SKIP:
                skip = True
            elif skip:
                pass
            elif w == "pard":
                para = {"ls": None, "ilvl": 0, "numbered": False}
            elif w == "ls":
                para["ls"] = int(arg or 0)
            elif w == "ilvl":
                para["ilvl"] = int(arg or 0)
            elif w in ("par", "sect", "page"):
                out.append("\n")
                para["numbered"] = False
            elif w == "line":
                out.append("\n")
            elif w == "tab":
                out.append("\t")
            elif w == "uc":
                uc = int(arg or 1)
            elif w == "u":
                number()
                n = int(arg or 0)
                out.append(chr(n + 65536 if n < 0 else n))
                pending_skip = uc
            elif w in _CHARS:
                number(); out.append(_CHARS[w])
            continue
        if hexc is not None:
            if pending_skip:
                pending_skip -= 1
            elif not skip:
                number(); out.append(bytes([int(hexc, 16)]).decode(codepage, "replace"))
            continue
        if text is not None and not skip:
            t = text.decode(codepage, "replace")
            if pending_skip:
                drop = min(pending_skip, len(t)); t = t[drop:]; pending_skip -= drop
            if t.strip():
                number()
            out.append(t)
    s = "".join(out)
    s = re.sub(r"[ \t\u00a0]+\n", "\n", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()
