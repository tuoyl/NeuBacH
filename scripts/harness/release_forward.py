"""Release of the sealed forward set into development (user, 2026-12-10; docs/experiments/h18-forward-above-73.md, section 5).

    python -I scripts/harness/release_forward.py            what would be done (counts only)
    python -I scripts/harness/release_forward.py --go       does it

Writes harness/split_v2.csv: split_v1.csv with the role of the sealed_forward observations changed to
released_forward; everything else stays as it is (sealed_interleaved and the sealed Crab observations remain sealed).
Writes harness/released_forward.txt (their numbers, one a line) and moves the reduced directory of each from
D:/NeuBacH/sealed/<obsid> to D:/NeuBacH/reduced_fwd25/<obsid> by renaming (same disk; nothing is copied or deleted).
Paths are built from the numbers of the split; the sealed directory is not listed, so nothing of the observations that
remain sealed is seen. D:/NeuBacH/sealed/_root is left alone.

The rule of the next sealed forward set is fixed here before any of its data exists on disk: every blank-sky
observation that starts on or after NEXT_FORWARD is sealed_forward_2.
"""
import sys
from pathlib import Path

import pandas as pd

V1, V2, LIST = Path("harness/split_v1.csv"), Path("harness/split_v2.csv"), Path("harness/released_forward.txt")
SEALED, OUT = Path("D:/NeuBacH/sealed"), Path("D:/NeuBacH/reduced_fwd25")
NEXT_FORWARD = "2025-09-01"


def main():
    go = "--go" in sys.argv[1:]
    s = pd.read_csv(V1, dtype=str)
    k = s.role == "sealed_forward"
    ids = sorted(s.obs_id[k])
    here = [i for i in ids if (SEALED / i / "DONE").exists()]
    there = [i for i in ids if (OUT / i / "DONE").exists()]
    print(f"sealed_forward in {V1}: {len(ids)}; reduced under the sealed directory: {len(here)}; already released: {len(there)}")
    if not go:
        print("nothing done (give --go)")
        return
    s.loc[k, "role"] = "released_forward"
    V2.write_bytes(s.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    LIST.write_bytes(("\n".join(ids) + "\n").encode("ascii"))
    OUT.mkdir(exist_ok=True)
    moved = 0
    for i in here:
        if (OUT / i).exists():
            raise SystemExit(f"both places hold {i}: stopped, nothing more moved")
        (SEALED / i).rename(OUT / i)
        moved += 1
    print(f"written {V2} and {LIST}; moved {moved} directories to {OUT}; roles now: " + ", ".join(f"{r} {n}" for r, n in s.role.value_counts().items()))


if __name__ == "__main__":
    main()
