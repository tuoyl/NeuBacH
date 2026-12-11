"""The next sealed forward set (user, 2026-12-11; rule in docs/harness.md section 5, mentor review 23).

    python -I scripts/harness/add_forward_2.py

Writes harness/split_v3.csv: split_v2.csv plus one row for every exposure directory of blank sky that starts on or
after 2025-09-01 in the server's archive listing (harness/sealed_forward_2_listing.txt: number and day, taken from
directory names only, no file opened), role sealed_forward_2. Nothing else changes. All listed rows are written whether
or not their files can be read. start_utc is the day of the directory name: the time of day is not known from a
listing and is left at 00:00:00; duration, size and target are not known either and stay empty.
"""
from pathlib import Path

import pandas as pd

V2, V3, LISTING = Path("harness/split_v2.csv"), Path("harness/split_v3.csv"), Path("harness/sealed_forward_2_listing.txt")
FIRST = "20250901"


def main():
    s = pd.read_csv(V2, dtype=str, keep_default_na=False)
    rows = []
    for line in LISTING.read_text(encoding="ascii").split("\n"):
        if not line.strip():
            continue
        o, day = line.split()
        assert o.startswith("P") and "01293" in o and len(day) == 8 and day >= FIRST, line
        assert o not in set(s.obs_id), f"{o} is already in the split"
        rows.append({"obs_id": o, "kind": "blank", "role": "sealed_forward_2", "on_disk": "False",
                     "start_utc": f"{day[:4]}-{day[4:6]}-{day[6:]} 00:00:00", "duration": "", "gb": "", "target": "",
                     "proposal": o[:8]})
    assert len({r["obs_id"] for r in rows}) == len(rows)
    out = pd.concat([s, pd.DataFrame(rows, columns=s.columns)], ignore_index=True)
    assert out.iloc[:len(s)].equals(s)
    V3.write_bytes(out.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    print(f"{V3}: {len(s)} rows of {V2} unchanged, {len(rows)} added with role sealed_forward_2, "
          f"{rows[0]['start_utc'][:10]} to {rows[-1]['start_utc'][:10]}")


if __name__ == "__main__":
    main()
