# scripts/ace_probe.py
import sys, inspect, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.music import ace_wrapper as ace_mod

pl = ace_mod.pipeline
sig = inspect.signature(pl.__call__)
print("== __call__ signature ==")
print(sig)

print("\n== keywords in __call__ params ==")
params = [p.name for p in sig.parameters.values()]
for p in params:
    if re.search(r'(singer|voice|vocal|embed|ref|cond)', p, re.I):
        print("  *", p)

print("\n== attributes containing singer/voice/vocal/embed ==")
for name in dir(pl):
    if re.search(r'(singer|voice|vocal|embed|encoder|cond)', name, re.I):
        print("  -", name)
