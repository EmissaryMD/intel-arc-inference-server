#!/usr/bin/env python3
"""Fails when a model's prompt pass turns and rounds a product's rows in a launch of its own at another place than those below.

A product of the int8 prompt pass reads int8 rows. The step in front of it leaves them where it has a kernel for it (Endings,
src/mqb/blocks/prompt_product.h): the rows are rounded once, from its fp32 values. Where it has none, the product makes them itself
(PromptProduct::makes_rows, or RotatedRows recorded by the walk), a launch more over every row of the chunk. A walk that forgets to
hand a step its operand still gives the right ids, only slower, so the places stand here with their reason.

usage: own_rounding_lint.py <repo root>
"""
import re
import sys
from collections import Counter
from pathlib import Path

# by file: how many places, and why the step in front leaves no int8 rows there
PLACES = {
    "src/model/d1/card.cc": (2, "behind the attention's window, and the feed-forward's second product behind its activation"),
    "src/model/inkling2/prompt.cc": (1, "the attention's inputs that no glue step has left"),
    "src/model/qwen38/step.cc": (2, "the feed-forward's second product, and a unit's first where its norm has no such build"),
    "src/model/qwen4/prompt.cc": (2, "a mixer's first product, behind the residual's step or in front of the product"),
}
OWN = re.compile(r"(\.|->)makes_rows\s*\(|\bRotatedRows\s*\{")


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group()), text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def main():
    root = Path(sys.argv[1])
    found = Counter()
    lines = {}
    for path in sorted((root / "src" / "model").rglob("*")):
        if path.suffix not in (".h", ".cc"):
            continue
        text = strip_comments(path.read_text(errors="replace"))
        name = str(path.relative_to(root))
        for m in OWN.finditer(text):
            found[name] += 1
            lines.setdefault(name, []).append(text.count("\n", 0, m.start()) + 1)
    bad = 0
    for name in sorted(set(found) | set(PLACES)):
        want, why = PLACES.get(name, (0, "none is known"))
        if found[name] == want:
            continue
        bad += 1
        print(f"{name}: {found[name]} products round their own rows (lines {lines.get(name, [])}), {want} do by the list ({why}): give the "
              "step in front the product's operand (Operand::of its Endings), or name the place and its reason here")
    print(f"own_rounding_lint: {sum(found.values())} products round their own rows, {bad} files differ from the list")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
