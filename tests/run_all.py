"""Zero-dependency test runner executing all Hologram Keyboard test suites.

Run: python tests/run_all.py
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tests import test_gpu_accel, test_replay, test_tap_logic


def main() -> int:
    suites = [
        ("test_tap_logic", test_tap_logic),
        ("test_replay", test_replay),
        ("test_gpu_accel", test_gpu_accel),
    ]
    total = 0
    failed = 0
    for suite_name, mod in suites:
        print(f"=== {suite_name} ===")
        fns = [v for k, v in sorted(vars(mod).items()) if k.startswith("test_") and callable(v)]
        for fn in fns:
            total += 1
            try:
                fn()
                print(f"  [PASS] {fn.__name__}")
            except Exception as exc:
                failed += 1
                print(f"  [FAIL] {fn.__name__}: {exc}")
    print(f"\nTOTAL: {total - failed}/{total} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
