"""Explore a cloned lucidrains/vit-pytorch repo and write a map of every file.

Usage (Kaggle):
    !git clone --depth 1 https://github.com/lucidrains/vit-pytorch /kaggle/working/vit-pytorch
    !python tools/inspect_repo.py /kaggle/working/vit-pytorch /kaggle/working/repo_map.md

For every .py file: module docstring, classes (+bases, __init__ signature), top-level functions, and imports.
It also reports which files define a `Transformer` / `Attention` / `FeedForward`, so you can confirm the exact
building blocks that visual_vit.models re-uses, and flags README sections -> modules.
"""
import ast
import os
import sys


def sig(fn):
    a = fn.args
    names = [x.arg for x in a.posonlyargs + a.args]
    defaults = [None] * (len(names) - len(a.defaults)) + list(a.defaults)
    out = []
    for n, d in zip(names, defaults):
        out.append(n if d is None else f"{n}={ast.unparse(d)}")
    if a.vararg: out.append("*" + a.vararg.arg)
    for k, d in zip(a.kwonlyargs, a.kw_defaults):
        out.append(k.arg if d is None else f"{k.arg}={ast.unparse(d)}")
    if a.kwarg: out.append("**" + a.kwarg.arg)
    return ", ".join(out)


def summarize_file(path):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    info = dict(doc=ast.get_docstring(tree), classes=[], funcs=[], imports=set(), loc=src.count("\n") + 1)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            info["imports"].update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            info["imports"].add(("." * node.level) + node.module.split(".")[0] if node.level else node.module.split(".")[0])
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            init = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
            info["classes"].append((node.name, [ast.unparse(b) for b in node.bases], sig(init) if init else ""))
        elif isinstance(node, ast.FunctionDef):
            info["funcs"].append((node.name, sig(node)))
    return info


def main(repo, out):
    pkg = os.path.join(repo, "vit_pytorch")
    files = sorted(f for f in os.listdir(pkg) if f.endswith(".py"))
    lines = [f"# vit-pytorch repo map ({len(files)} modules in vit_pytorch/)\n"]
    building = {"Transformer": [], "Attention": [], "FeedForward": []}
    for f in files:
        try:
            i = summarize_file(os.path.join(pkg, f))
        except SyntaxError as e:
            lines.append(f"## {f}\n  (syntax error: {e})\n"); continue
        lines.append(f"## vit_pytorch/{f}  ({i['loc']} lines)")
        if i["doc"]: lines.append(f"> {i['doc'].splitlines()[0]}")
        for name, bases, s in i["classes"]:
            lines.append(f"- class `{name}({', '.join(bases)})`  __init__({s})")
            if name in building: building[name].append(f)
        for name, s in i["funcs"]:
            lines.append(f"- def `{name}({s})`")
        lines.append(f"- imports: {', '.join(sorted(i['imports']))}\n")
    lines.append("## Re-usable building blocks (defined in several files)")
    for k, v in building.items():
        lines.append(f"- `{k}`: {', '.join(v)}")
    for extra in ("examples", "tests", "train_vit_decorr.py", "pyproject.toml"):
        p = os.path.join(repo, extra)
        if os.path.exists(p):
            lines.append(f"\n## {extra}\n" + ("\n".join(f"- {x}" for x in sorted(os.listdir(p))) if os.path.isdir(p) else "(file present)"))
    open(out, "w").write("\n".join(lines))
    print("\n".join(lines[:60])); print(f"\n... full map written to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/kaggle/working/vit-pytorch",
         sys.argv[2] if len(sys.argv) > 2 else "repo_map.md")
