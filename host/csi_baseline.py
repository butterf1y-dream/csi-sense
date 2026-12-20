#!/usr/bin/env python3
"""CSI 베이스라인. still/walk CSV로 임계값을 정하고 판정.

사용:
  .venv/bin/python host/csi_baseline.py data/csi/still_*.csv data/csi/walk_*.csv

출력: 임계값 1개 + 각 파일 판정 결과. ML 전 단계.
"""
import csv
import glob
import re
import sys

import numpy as np

CLASSIC_HEADER = ("type,id,mac,rssi,rate,sig_mode,mcs,bandwidth,smoothing,"
                  "not_sounding,aggregation,stbc,fec_coding,sgi,noise_floor,"
                  "ampdu_cnt,channel,secondary_channel,local_timestamp,ant,"
                  "sig_len,rx_format,len,first_word,data").split(",")
C6_HEADER = ("type,seq,mac,rssi,rate,noise_floor,fft_gain,agc_gain,channel,"
             "local_timestamp,sig_len,rx_state,len,first_word,data").split(",")


def load_frames(path):
    """각 프레임의 서브캐리어 진폭 배열 리스트 + 타임스탬프 반환."""
    amps = []
    rows = list(csv.reader(open(path)))
    if rows and rows[0] and rows[0][0] == "CSI_DATA":
        # 헤더가 없는 파일: 컬럼 수로 대상 칩을 구분해 헤더를 붙인다
        header = CLASSIC_HEADER if len(rows[0]) == 25 else C6_HEADER
        rows.insert(0, header)
    for row in rows[1:]:
        row = dict(zip(rows[0], row))
        d = row.get("data", "").strip().strip('"').strip("[]")
        if not d:
            continue
        vals = np.array([int(x) for x in re.findall(r"-?\d+", d)], dtype=int)
        m = (vals.size // 2) * 2
        if m < 4:
            continue
        v = vals[:m].reshape(-1, 2).astype(float)
        amps.append(np.sqrt(v[:, 0] ** 2 + v[:, 1] ** 2))
    return amps


def motion(amps):
    """프레임간 진폭 변화 평균. 비정상적으로 짧은 프레임은 버린다."""
    m = int(np.median([x.shape[0] for x in amps]))
    a = np.stack([x[:m] for x in amps if x.shape[0] >= m])
    return np.mean(np.abs(np.diff(a, axis=0)), axis=1)


def main():
    if len(sys.argv) < 3:
        sys.exit("사용: csi_baseline.py <still.csv> <walk.csv> [...]")
    files = []
    for pat in sys.argv[1:]:
        files.extend(glob.glob(pat))
    if not files:
        sys.exit("파일 없음")

    # 첫 파일 = still, 나머지 = walk 취급
    still = motion(load_frames(files[0]))
    walk_parts = [motion(load_frames(p)) for p in files[1:]]
    walk = np.concatenate(walk_parts) if walk_parts else np.array([])

    thr = (np.percentile(still, 95) + np.percentile(walk, 5)) / 2
    print(f"still: {len(still)}프레임 중앙값 {np.median(still):.2f}")
    print(f"walk:  {len(walk)}프레임 중앙값 {np.median(walk):.2f}")
    print(f"임계값: {thr:.2f}")
    for p in files:
        m = motion(load_frames(p))
        rate = (m > thr).mean() * 100
        print(f"  {p}: motion 비율 {rate:.1f}% → {'WALK' if rate > 25 else 'STILL'}")


if __name__ == "__main__":
    main()
