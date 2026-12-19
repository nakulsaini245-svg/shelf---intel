"""Minimal stand-ins for streamlit / fastapi, used ONLY when the real packages are not installed, so the app and API entry points still
execute in CI-less sandboxes. Real-framework tests in test_app.py run automatically when the packages are present."""
from __future__ import annotations

import sys
import types
from collections import defaultdict


class _Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class SS(dict):
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


class StubSt:
    def __init__(self, chat_question: str | None = None, pressed: set | None = None, as_of: int | None = None, choose: dict | None = None) -> None:
        self.calls: dict[str, list] = defaultdict(list)
        self.session_state = SS()
        self.secrets: dict = {}
        self.chat_question, self.pressed, self.as_of = chat_question, pressed or set(), as_of
        self.choose = choose or {}                          # selectbox label (stripped) -> forced value

    @property
    def sidebar(self):
        return self

    # ---- widgets with return values
    def selectbox(self, label, options, index=0, **k):
        self.calls["selectbox"].append(label)
        return self.choose.get(label.strip(), list(options)[index])

    def slider(self, label, lo, hi, value=None, **k):
        self.calls["slider"].append(label)
        if label.startswith("As-of") and self.as_of is not None:
            return self.as_of
        return lo if value is None else value

    def button(self, label, **k):
        self.calls["button"].append(label)
        return label in self.pressed

    def chat_input(self, *a, **k):
        self.calls["chat_input"].append(a)
        q, self.chat_question = self.chat_question, None
        return q

    def columns(self, spec, **k):
        n = len(spec) if isinstance(spec, (list, tuple)) else int(spec)
        return [_Col(self) for _ in range(n)]

    def tabs(self, names):
        self.calls["tabs"].append(list(names))
        return [_Ctx() for _ in names]

    def expander(self, *a, **k):
        self.calls["expander"].append(a)
        return _Ctx()

    def chat_message(self, *a, **k):
        self.calls["chat_message"].append(a)
        return _Ctx()

    def spinner(self, *a, **k):
        return _Ctx()

    def cache_resource(self, *a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)

    cache_data = cache_resource

    def __getattr__(self, name):                       # any other st.* call is recorded and returns None
        if name.startswith("__"):
            raise AttributeError(name)

        def rec(*a, **k):
            self.calls[name].append((a, k))
        return rec

    def texts(self, kind="markdown") -> str:
        return "\n".join(str(c[0][0]) for c in self.calls[kind] if c and c[0])


class _Col(_Ctx):
    def __init__(self, parent):
        self._p = parent

    def __getattr__(self, name):
        return getattr(self._p, name)


def install_streamlit(stub: StubSt) -> None:
    mod = types.ModuleType("streamlit")
    mod.__dict__["__getattr__"] = lambda n: getattr(stub, n)
    sys.modules["streamlit"] = mod


def install_fastapi_stub() -> None:
    mod = types.ModuleType("fastapi")

    class HTTPException(Exception):
        def __init__(self, status_code: int, detail: str = ""):
            super().__init__(detail)
            self.status_code, self.detail = status_code, detail

    class FastAPI:
        def __init__(self, *a, **k):
            self.routes: dict = {}

        def _reg(self, method):
            def deco(path, **k):
                def wrap(fn):
                    self.routes[(method, path)] = fn
                    return fn
                return wrap
            return deco

        def __getattr__(self, name):
            if name in ("get", "post"):
                return self._reg(name.upper())
            raise AttributeError(name)

    mod.FastAPI, mod.HTTPException = FastAPI, HTTPException
    sys.modules["fastapi"] = mod
