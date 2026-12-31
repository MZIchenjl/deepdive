"""Real-Time Interaction Language (RIL) streaming parser, tolerant normalizer, validator, and action translator.

Adapted from FlashCUA (Pranjal2041/FlashCUA `live/ril.py` & `live/session.py`), Apache-2.0,
tailored for DeepDive's CDP browser control protocol and normalized/pixel coordinate profiles.
"""

from __future__ import annotations

import math
import re
from typing import Any, Optional

OPEN_BRACKETS = "「『《〈"
CLOSE_BRACKETS = "」』》〉"

EVENTS = (
    "click",
    "right",
    "middle",
    "double",
    "triple",
    "move",
    "drag",
    "scroll",
    "key",
    "keydown",
    "keyup",
    "mousedown",
    "mouseup",
    "type",
    "answer",
    "pause",
    "noop",
    "done",
    "fail",
    "point",
    "note",
    "mark",
    "arrow",
    "clear",
    "goto",
    "back",
)

DRAW_EVENTS = frozenset(("point", "note", "mark", "arrow", "clear"))
LOOK_EVENTS = ("noop", "pause", "wait")

MODIFIERS = {
    "ctrl": "Control",
    "control": "Control",
    "control_l": "Control",
    "shift": "Shift",
    "shift_l": "Shift",
    "alt": "Alt",
    "alt_l": "Alt",
    "option": "Alt",
    "cmd": "Meta",
    "command": "Meta",
    "super": "Meta",
    "super_l": "Meta",
    "win": "Meta",
    "meta": "Meta",
}

PLAYWRIGHT_KEYS = {
    "return": "Enter",
    "enter": "Enter",
    "kp_enter": "Enter",
    "tab": "Tab",
    "space": "Space",
    "backspace": "Backspace",
    "delete": "Delete",
    "forwarddelete": "Delete",
    "escape": "Escape",
    "esc": "Escape",
    "left": "ArrowLeft",
    "right": "ArrowRight",
    "down": "ArrowDown",
    "up": "ArrowUp",
    "home": "Home",
    "end": "End",
    "page_up": "PageUp",
    "pageup": "PageUp",
    "page_down": "PageDown",
    "pagedown": "PageDown",
    "insert": "Insert",
    **{f"f{i}": f"F{i}" for i in range(1, 20)},
}

KEY_CHAR_NAMES = {
    "minus": "-",
    "hyphen": "-",
    "plus": "+",
    "equal": "=",
    "equals": "=",
    "underscore": "_",
    "period": ".",
    "dot": ".",
    "comma": ",",
    "slash": "/",
    "backslash": "\\",
    "semicolon": ";",
    "colon": ":",
    "apostrophe": "'",
    "quote": "'",
    "quotedbl": '"',
    "grave": "`",
    "backtick": "`",
    "asciitilde": "~",
    "tilde": "~",
    "bracketleft": "[",
    "bracketright": "]",
    "braceleft": "{",
    "braceright": "}",
    "parenleft": "(",
    "parenright": ")",
    "asterisk": "*",
    "ampersand": "&",
    "percent": "%",
    "dollar": "$",
    "numbersign": "#",
    "at": "@",
    "exclam": "!",
    "question": "?",
    "less": "<",
    "greater": ">",
    "bar": "|",
    "pipe": "|",
    "asciicircum": "^",
}

NO_PROGRAM_ERROR = (
    'Your last answer had no program in « », so nothing was carried out. '
    'If you have finished: «done!"what you did or found"».'
)


def key_to_character(key: str) -> Optional[str]:
    """Return single character for a key name, or None."""
    s = KEY_CHAR_NAMES.get(key.lower(), key)
    return s if len(s) == 1 else None


def is_valid_key(key: str) -> bool:
    low = key.lower()
    return low in MODIFIERS or low in PLAYWRIGHT_KEYS or key_to_character(key) is not None


def to_playwright_key(key: str) -> str:
    """Convert a RIL key token (e.g. 'return', 'cmd', 'a') to a Playwright key name."""
    low = key.lower()
    if low in MODIFIERS:
        return MODIFIERS[low]
    if low in PLAYWRIGHT_KEYS:
        return PLAYWRIGHT_KEYS[low]
    ch = key_to_character(key)
    return ch if ch is not None else key


def closing_kind(answer: str) -> str:
    """Classify an answer without « »: 'done', 'sentence' (prose only), or ''."""
    if "«" in answer or not answer.strip():
        return ""
    if re.search(r"\bdone!\W*$", answer):
        return "done"
    if re.search(r"[A-Za-z_]{2,}![\w\"'(+-]|\b(" + "|".join(EVENTS + LOOK_EVENTS) + r")!", answer):
        return ""
    return "sentence"


def normalize_ril_program(answer: str, finished: bool, one: bool = True) -> tuple[str, bool]:
    """Incrementally normalize model text into canonical «...» RIL syntax.

    Returns ``(normalized_text, program_complete)``.
    Safe to call repeatedly as tokens stream in: previously emitted characters are stable,
    ambiguous trailing prefixes are held back until disambiguated or ``finished=True``.
    Recovers from alternative brackets (「『《〈), unbracketed event lines, missing quotes,
    and stray escapes; terminates at wait/noop/pause or after the first event if ``one=True``.
    """

    def _starts_event(rest: str) -> Optional[bool]:
        m = re.match(r"[ \t]*([a-z_]*)(!?)", rest)
        assert m is not None
        name = m.group(1)
        if m.group(2):
            return name in EVENTS or name in LOOK_EVENTS
        if not finished and m.end() == len(rest) and any(
            e.startswith(name) for e in (EVENTS + LOOK_EVENTS)
        ):
            return None
        return False

    out: list[str] = []
    inside = ""
    quoted = False
    line_start = True
    k = 0
    forgot_quote = False
    slashed = False
    marks = 0
    begins = False
    first = False
    last_invalid = False

    while k < len(answer):
        ch = answer[k]
        if inside and not quoted and begins:
            m = re.match(r"\s*([A-Za-z_]*)(!?)", answer[k:])
            assert m is not None
            whole = bool(m.group(2)) or (k + m.end() < len(answer))
            if not whole and not finished:
                break
            begins = False
            name = m.group(1)
            if inside == "<" and not first and not (m.group(2) and name in (EVENTS + LOOK_EVENTS)):
                out.append("»")
                return "".join(out), True
            if name in LOOK_EVENTS and whole:
                out.append("noop!»" if first else "»")
                return "".join(out), True
            if not first:
                out.append(">")
            first = False
            last_invalid = bool(name) and whole and not (m.group(2) and name in EVENTS)
            out.append(answer[k : k + m.end()])
            k += m.end()
            continue

        if not inside:
            if ch == "«":
                inside = "«"
                begins = True
                first = True
            elif ch in OPEN_BRACKETS or (line_start and not ch.isspace()):
                if line_start:
                    mark_m = re.match(r"(?:[^\w\s\"«]{1,3}[ \t]*)?", answer[k:])
                    mark = mark_m.group(0) if mark_m else ""
                else:
                    mark = ch
                ev = _starts_event(answer[k + len(mark) :])
                if ev is None:
                    break
                if ev:
                    inside = "«" if ch in OPEN_BRACKETS else ("<" if mark else "-")
                    begins = True
                    first = True
                    out.append("«")
                    k += len(mark)
                    continue
            line_start = ch == "\n" or (line_start and ch.isspace())
        elif quoted:
            if ch == "\\":
                if k + 1 == len(answer) and not finished:
                    break
                if slashed and answer[k + 1 : k + 2] == '"':
                    out.append('"')
                    quoted = False
                    slashed = False
                    k += 2
                    continue
                if answer[k + 1 : k + 2] == "\n":
                    out.append("\\n")
                    k += 2
                    continue
                out.append(answer[k : k + 2])
                k += 2
                continue
            if ch == "«":
                marks += 1
                out.append("\\u00ab")
                k += 1
                continue
            if ch == "»":
                if k + 1 == len(answer) and not finished:
                    break
                nxt = answer[k + 1 : k + 2]
                if marks > 0 and nxt not in ("", ">", "\n", "«", "<"):
                    marks = max(0, marks - 1)
                    out.append("\\u00bb")
                    k += 1
                    continue
                out.append('"»')
                return "".join(out), True
            if ch == ">":
                ev = _starts_event(answer[k + 1 :])
                if ev is None:
                    break
                if ev:
                    out.append('"')
                    quoted = False
                    forgot_quote = True
                    continue
            quoted = ch != '"'
        elif ch == "\\" and (k + 1 == len(answer) or answer[k + 1] == '"'):
            if k + 1 == len(answer):
                if not finished:
                    break
                k += 1
                continue
            quoted = True
            slashed = True
            out.append('"')
            k += 2
            continue
        elif ch == '"':
            quoted = True
            slashed = False
        elif ch == ">":
            if inside == "<" and not forgot_quote and k + 1 == len(answer) and not finished:
                break
            if one or last_invalid:
                out.append("»")
                return "".join(out), True
            begins = True
            forgot_quote = False
            k += 1
            continue
        elif (
            ch == "»"
            or ch in CLOSE_BRACKETS
            or (inside == "-" and ch == "\n")
            or (ch == "\n" and not finished and False)
        ):
            out.append("»")
            return "".join(out), True

        out.append(ch)
        k += 1

    if inside and finished:
        if quoted:
            out.append('"')
        out.append("»")
        return "".join(out), True

    return "".join(out), False


class RILReader:
    """Streaming character-by-character RIL parser emitting events and incremental typed text.

    Outputs a list of steps:
      - ``("event", name, args, held_keys)`` once an event ends at ``>`` or ``»``
      - ``("text", chunk)`` immediately as characters arrive inside ``type!"..."``
      - ``("bad", raw)`` on malformed syntax
    """

    def __init__(self) -> None:
        self.at = "outside"
        self.name = ""
        self.args: list[str] = []
        self.word = ""
        self.keys: list[str] = []
        self.in_keys = False
        self.escape = ""
        self.out: list[tuple[Any, ...]] = []
        self.run = ""

    def feed(self, s: str) -> list[tuple[Any, ...]]:
        self.out = []
        for ch in s:
            self._take(ch)
        if self.run:
            self.out.append(("text", self.run))
            self.run = ""
        return self.out

    def _end_word(self) -> None:
        w = self.word.strip(" \t")
        self.word = ""
        if w:
            (self.keys if self.in_keys else self.args).append(w)

    def _end_event(self) -> None:
        self._end_word()
        n = self.name.strip()
        if self.at != "after" and n:
            self.out.append(("event", n, self.args, self.keys))
        self.name = ""
        self.args = []
        self.keys = []
        self.in_keys = False

    def _in_string(self, ch: str) -> tuple[Optional[str], bool]:
        if not self.escape:
            if ch == "\\":
                self.escape = "\\"
                return None, False
            return (None, True) if ch == '"' else (ch, False)
        self.escape += ch
        if len(self.escape) == 2:
            if ch in "ntr":
                self.escape = ""
                return {"n": "\n", "t": "\t", "r": "\r"}[ch], False
            if ch == "u":
                return None, False
            self.escape = ""
            return ch, False
        if len(self.escape) == 6:
            try:
                v = chr(int(self.escape[2:], 16))
            except ValueError:
                v = ""
            self.escape = ""
            return v, False
        return None, False

    def _fail(self, ch: str) -> None:
        self.out.append(("bad", self.name + ch))
        self.name = ""
        self.args = []
        self.keys = []
        self.word = ""
        self.in_keys = False
        self.at = "outside" if ch == "»" else "broken"

    def _take(self, ch: str) -> None:
        at = self.at
        if at == "outside":
            if ch == "«":
                self.at = "name"
        elif at == "name":
            if ch == "!":
                self.at = "args"
                self.name = self.name.strip()
            elif ch == "«":
                # Recover cleanly if stray prose preceded a real «event!...»
                self.name = ""
            elif ch == "»":
                if self.name.strip():
                    self.out.append(("bad", self.name))
                self.name = ""
                self.at = "outside"
            elif ch.isalpha() or ch == "_" or ch.isspace():
                self.name += ch
            else:
                self._fail(ch)
        elif at == "args":
            if ch == '"':
                if self.name == "type":
                    self.at = "typed"
                else:
                    self.at = "quoted"
                    self.word = ""
            elif ch == ",":
                self._end_word()
            elif ch == "(":
                self._end_word()
                self.in_keys = True
            elif ch == ")":
                self._end_word()
                self.in_keys = False
            elif ch == ">":
                self._end_event()
                self.at = "name"
            elif ch == "»":
                self._end_event()
                self.at = "outside"
            else:
                self.word += ch
        elif at == "quoted":
            s, done = self._in_string(ch)
            if s:
                self.word += s
            if done:
                (self.keys if self.in_keys else self.args).append(self.word)
                self.word = ""
                self.at = "args"
        elif at == "typed":
            s, done = self._in_string(ch)
            if s:
                self.run += s
            if done:
                if self.run:
                    self.out.append(("text", self.run))
                    self.run = ""
                self.at = "after"
        elif at == "after":
            if ch == ">":
                self._end_event()
                self.at = "name"
            elif ch == "»":
                self._end_event()
                self.at = "outside"
            elif not ch.isspace():
                self._fail(ch)
        elif at == "broken":
            if ch == "«":
                self.at = "name"
            elif ch == "»":
                self.at = "outside"


def _parse_finite(val: str) -> Optional[float]:
    try:
        v = float(val)
        return v if math.isfinite(v) and abs(v) < 1e5 else None
    except ValueError:
        return None


def validate_ril_step(step: tuple[Any, ...]) -> Optional[str]:
    """Return a concise model-readable error if ``step`` is invalid, else None."""
    if step[0] == "bad":
        return f"{step[1]} is not a RIL event"
    if step[0] != "event":
        return None
    _, name, args, held = step

    for k in held:
        if not is_valid_key(k):
            return f"unknown modifier key {k!r}"

    def _nums(lo: int, hi: int, label: str) -> Optional[str]:
        if lo <= len(args) <= hi and all(_parse_finite(x) is not None for x in args):
            return None
        return f"{name}! expects {label}"

    if name in ("click", "right", "middle", "double", "triple", "mousedown", "mouseup"):
        if len(args) == 0:
            return None
        return _nums(2, 2, "X,Y or no arguments")
    if name in ("move", "point"):
        return _nums(2, 2, "X,Y")
    if name in ("drag", "mark", "arrow"):
        return _nums(4, 4, "X1,Y1,X2,Y2")
    if name == "scroll":
        if len(args) in (1, 3) and all(_parse_finite(x) is not None for x in args):
            return None
        return "scroll! expects N or N,X,Y"
    if name == "key":
        if not args:
            return "key! expects at least one key name"
        bad = [k for k in args if not is_valid_key(k)]
        return f"unknown key(s): {', '.join(bad)}" if bad else None
    if name == "keydown":
        if not args:
            return "keydown! expects at least one key name"
        bad = [k for k in args if not is_valid_key(k)]
        return f"unknown key(s): {', '.join(bad)}" if bad else None
    if name == "keyup":
        bad = [k for k in args if not is_valid_key(k)]
        return f"unknown key(s): {', '.join(bad)}" if bad else None
    if name in ("done", "fail", "answer", "goto"):
        return None
    if name in ("noop", "pause", "clear", "back"):
        return None
    if name == "note":
        if len(args) >= 2 and _parse_finite(args[0]) is not None and _parse_finite(args[1]) is not None:
            return None
        return 'note! expects X,Y,"text"'
    return f"unknown RIL event {name}!"


def _to_norm1000(x: float, y: float, coord_units: tuple[int, int]) -> tuple[float, float]:
    """Map model coordinates (either pixel space or 0..999 grid) to DeepDive [0..1000]."""
    ux = max(1.0, float(coord_units[0]))
    uy = max(1.0, float(coord_units[1]))
    nx = max(0.0, min(1000.0, (x / ux) * 1000.0))
    ny = max(0.0, min(1000.0, (y / uy) * 1000.0))
    return round(nx, 2), round(ny, 2)


def ril_step_to_action(
    step: tuple[Any, ...],
    *,
    coord_units: tuple[int, int] = (1279, 799),
    scroll_step_px: float = 120.0,
) -> Optional[tuple[str, dict[str, Any]]]:
    """Translate a validated RIL step into a DeepDive browser action ``(action, params)``."""
    kind = step[0]
    if kind == "text":
        return ("type_stream", {"text": str(step[1])})
    if kind != "event":
        return None

    _, name, args, held = step
    modifiers = [to_playwright_key(k) for k in held]

    if name in ("click", "double", "right", "middle", "move", "mousedown", "mouseup"):
        op_map = {
            "click": "click",
            "double": "double_click",
            "right": "right_click",
            "middle": "middle_click",
            "move": "hover",
            "mousedown": "mousedown",
            "mouseup": "mouseup",
        }
        params: dict[str, Any] = {}
        if len(args) >= 2:
            nx, ny = _to_norm1000(float(args[0]), float(args[1]), coord_units)
            params["x"] = nx
            params["y"] = ny
        if modifiers:
            params["modifiers"] = modifiers
        return (op_map[name], params)

    if name == "drag":
        nx1, ny1 = _to_norm1000(float(args[0]), float(args[1]), coord_units)
        nx2, ny2 = _to_norm1000(float(args[2]), float(args[3]), coord_units)
        return ("drag", {"from": [nx1, ny1], "to": [nx2, ny2]})

    if name == "scroll":
        # FlashCUA RIL convention: negative N = scroll down, positive N = scroll up.
        # CDP mouseWheel convention: positive deltaY = scroll down, negative deltaY = scroll up.
        steps = float(args[0])
        dy = round(-steps * scroll_step_px, 1)
        params = {"delta_y": dy, "delta_x": 0.0}
        if len(args) >= 3:
            nx, ny = _to_norm1000(float(args[1]), float(args[2]), coord_units)
            params["x"] = nx
            params["y"] = ny
        return ("scroll", params)

    if name == "key":
        chord = "+".join(to_playwright_key(k) for k in args)
        return ("key", {"key": chord})

    if name == "keydown":
        return ("keydown", {"keys": [to_playwright_key(k) for k in args]})

    if name == "keyup":
        return ("keyup", {"keys": [to_playwright_key(k) for k in args]})

    if name == "noop":
        return ("noop", {})

    if name == "pause":
        ms = int(float(args[0]) * 1000) if args and _parse_finite(args[0]) is not None else 250
        return ("wait", {"ms": max(50, min(1500, ms))})

    if name == "done":
        return ("done", {"summary": args[0] if args else "completed"})

    if name == "fail":
        return ("fail", {"reason": args[0] if args else "failed"})

    if name == "answer":
        return ("done", {"summary": args[0] if args else ""})

    if name == "goto":
        return ("goto", {"url": args[0] if args else ""})

    if name == "back":
        return ("back", {})

    if name == "point":
        nx, ny = _to_norm1000(float(args[0]), float(args[1]), coord_units)
        return ("point", {"x": nx, "y": ny})

    if name in ("mark", "arrow"):
        nx1, ny1 = _to_norm1000(float(args[0]), float(args[1]), coord_units)
        nx2, ny2 = _to_norm1000(float(args[2]), float(args[3]), coord_units)
        return (name, {"bbox": [nx1, ny1, nx2, ny2]})

    if name == "note":
        nx, ny = _to_norm1000(float(args[0]), float(args[1]), coord_units)
        return ("note", {"x": nx, "y": ny, "text": args[2] if len(args) >= 3 else ""})

    if name == "clear":
        return ("clear", {})

    return None
