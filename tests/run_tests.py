"""Run every test without pytest:  python tests/run_tests.py [name fragment ...]"""
import importlib
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]


def main(fragments):
    failed, count = [], 0
    for path in sorted(HERE.glob("test_*.py")):
        module = importlib.import_module(path.stem)
        for name in [n for n in dir(module) if n.startswith("test_")]:
            if fragments and not any(f in name or f in path.stem for f in fragments):
                continue
            start = time.time()
            count += 1
            try:
                getattr(module, name)()
                print(f"PASS  {path.stem}.{name}  ({time.time() - start:.1f} s)", flush=True)
            except Exception:
                failed.append(f"{path.stem}.{name}")
                print(f"FAIL  {path.stem}.{name}\n{traceback.format_exc()}", flush=True)
    print(f"\n{count - len(failed)} of {count} tests passed" + (f"; failed: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
