#!/usr/bin/env python
"""code_fingerprint.py: prove that the released code computes exactly what the training code did.

The released copy of the paper model's code (ANCHOR_improved/src, ANCHOR_improved/scripts) has
extra docstrings and comments for readers. Comments and docstrings do not change what Python
executes, so each file is fingerprinted twice:

  bytes_sha256  SHA-256 of the file as it is on disk (changes with any edit, comments included)
  code_sha256   SHA-256 of the file's abstract syntax tree with every docstring removed
                (comments never reach the AST). Two files with the same code_sha256 run the
                same statements in the same order.

ANCHOR_improved/PROVENANCE.json stores both fingerprints for every file as it was when the
paper's checkpoints and numbers were produced (workspace commit 3c7fedd, branch paper-v1), and
for the released file. tests/test_paper_release.py recomputes the released fingerprints and
checks that code_sha256 equals the original for every file except the two listed under
"functional_changes": src/anchor_improved/paths.py (repository-relative paths) and
src/anchor_improved/models/senseiver.py (falls back to the byte-identical copy of the official
Senseiver code in third_party/senseiver_none/code/senseiver when the workspace copy is absent).

The AST text format can differ between Python minor versions, so code_sha256 values are only
comparable under the version recorded in PROVENANCE.json ("python"); the test skips otherwise.

    python ANCHOR_improved/tools/code_fingerprint.py <file.py> [...]
"""
from __future__ import annotations

import ast
import hashlib
import sys
from pathlib import Path

_DOC_OWNERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, _DOC_OWNERS) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) \
                    and isinstance(first.value.value, str):
                # a module may be empty; a class or function body needs one statement
                node.body = node.body[1:] or ([] if isinstance(node, ast.Module) else [ast.Pass()])
    return tree


def code_sha256(path) -> str:
    """SHA-256 of the docstring-free AST (line numbers and comments ignored)."""
    tree = _strip_docstrings(ast.parse(Path(path).read_text(encoding="utf-8")))
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def bytes_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(f"{code_sha256(p)}  {bytes_sha256(p)}  {p}")
