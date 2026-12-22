#!/usr/bin/env python3
"""CSI CSV 익명화. SSID → AP_<n>, MAC → 02:00:00:00:00:<n>.

원본은 그대로 두고 익명화된 사본만 public/ 에 쓴다.
매핑(진짜 SSID/MAC ↔ 가명)은 out/private_map.csv 에 저장 (gitignore됨).

사용:
  .venv/bin/python host/anonymize.py data/csi/still_baseline.csv data/csi/hand_*.csv
"""
import argparse
import csv
import os
import sys

MAC_COLS = {"mac", "bssid"}
SSID_COLS = {"ssid"}


def main():
    ap = argparse.ArgumentParser(description="CSI CSV 익명화")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--outdir", default="public/dataset")
    ap.add_argument("--mapfile", default="out/private_map.csv")
    args = ap.parse_args()

    # 기존 매핑이 있으면 이어서 사용 (가명이 파일마다 달라지지 않게)
    ssid_map, mac_map = {}, {}
    if os.path.exists(args.mapfile):
        with open(args.mapfile) as f:
            for r in csv.reader(f):
                if len(r) >= 3:
                    if r[0] == "ssid":
                        ssid_map[r[1]] = r[2]
                    elif r[0] == "mac":
                        mac_map[r[1]] = r[2]

    def anon_ssid(s):
        if s not in ssid_map:
            ssid_map[s] = f"AP_{len(ssid_map) + 1}"
        return ssid_map[s]

    def anon_mac(m):
        if m not in mac_map:
            n = len(mac_map) + 1
            mac_map[m] = f"02:00:00:00:00:{n:02x}"
        return mac_map[m]

    os.makedirs(args.outdir, exist_ok=True)
    for path in args.files:
        rows = list(csv.reader(open(path)))
        if not rows:
            continue
        header = rows[0]
        idx_ssid = [i for i, h in enumerate(header) if h.lower() in SSID_COLS]
        idx_mac = [i for i, h in enumerate(header) if h.lower() in MAC_COLS]
        for row in rows[1:]:
            for i in idx_ssid:
                if i < len(row):
                    row[i] = anon_ssid(row[i])
            for i in idx_mac:
                if i < len(row):
                    row[i] = anon_mac(row[i])
        out = os.path.join(args.outdir, os.path.basename(path))
        with open(out, "w", newline="") as f:
            csv.writer(f).writerows(rows)
        print(f"{path} → {out}")

    os.makedirs(os.path.dirname(args.mapfile) or ".", exist_ok=True)
    with open(args.mapfile, "w", newline="") as f:
        w = csv.writer(f)
        for s, a in sorted(ssid_map.items()):
            w.writerow(["ssid", s, a])
        for m, a in sorted(mac_map.items()):
            w.writerow(["mac", m, a])
    print(f"매핑 저장: {args.mapfile} (SSID {len(ssid_map)}, MAC {len(mac_map)})")


if __name__ == "__main__":
    main()
