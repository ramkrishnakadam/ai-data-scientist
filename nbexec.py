"""Tiny notebook executor: runs code cells in-process as they are added and stores their outputs
(stdout, last expression, matplotlib figures, display() calls) in the .ipynb, so the generated
notebook ships "filled", like a notebook that was run top to bottom in Jupyter."""
from __future__ import annotations
import ast, base64, contextlib, io, json, traceback, uuid
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _lines(s: str) -> list[str]:
    return s.strip("\n").splitlines(True)


class Notebook:
    def __init__(self, ns: dict | None = None):
        self.cells, self.errors, self.count = [], [], 0
        self.ns = ns if ns is not None else {}
        self.ns["display"] = self._display
        self.ns["__name__"] = "__main__"
        self._cur: list = []

    # ---- authoring ----
    def md(self, text: str):
        self.cells.append({"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {}, "source": _lines(text)})

    def code(self, src: str, run: bool = True):
        src = src.strip("\n")
        self.count += 1
        self._cur = []
        if run:
            self._exec(src)
        self.cells.append({"cell_type": "code", "id": uuid.uuid4().hex[:8], "metadata": {}, "execution_count": self.count if run else None,
                           "outputs": self._cur, "source": _lines(src)})

    # ---- execution ----
    def _display(self, obj=None, *a):
        for o in (obj, *a):
            if hasattr(o, "_repr_html_"):
                self._cur.append({"output_type": "display_data", "metadata": {}, "data": {"text/html": o._repr_html_(), "text/plain": repr(o)}})
            else:
                self._cur.append({"output_type": "display_data", "metadata": {}, "data": {"text/plain": repr(o)}})

    def _exec(self, src: str):
        buf = io.StringIO(); last = None
        try:
            tree = ast.parse(src)
            body, tail = tree.body, None
            if body and isinstance(body[-1], ast.Expr):
                tail = ast.Expression(body.pop().value)
            with contextlib.redirect_stdout(buf):
                exec(compile(ast.Module(body, []), "<cell>", "exec"), self.ns)
                if tail is not None:
                    last = eval(compile(tail, "<cell>", "eval"), self.ns)
        except Exception as e:
            self.errors.append(f"cell {self.count}: {type(e).__name__}: {e}")
            tb = traceback.format_exc().splitlines()
            self._flush(buf)
            self._cur.append({"output_type": "error", "ename": type(e).__name__, "evalue": str(e), "traceback": tb})
            plt.close("all"); return
        self._flush(buf)
        if last is not None:
            data = {"text/plain": repr(last)}
            if hasattr(last, "_repr_html_"): data["text/html"] = last._repr_html_()
            self._cur.append({"output_type": "execute_result", "execution_count": self.count, "metadata": {}, "data": data})
        for n in plt.get_fignums():
            b = io.BytesIO(); plt.figure(n).savefig(b, format="png", bbox_inches="tight", dpi=80)
            self._cur.append({"output_type": "display_data", "metadata": {}, "data": {"image/png": base64.b64encode(b.getvalue()).decode(), "text/plain": "<Figure>"}})
        plt.close("all")

    def _flush(self, buf):
        txt = buf.getvalue()
        if txt:
            self._cur.insert(0, {"output_type": "stream", "name": "stdout", "text": txt.splitlines(True)})

    def save(self, path, kernel="python3"):
        nb = {"cells": self.cells, "nbformat": 4, "nbformat_minor": 5,
              "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": kernel}, "language_info": {"name": "python"}}}
        path.write_text(json.dumps(nb, indent=1))
