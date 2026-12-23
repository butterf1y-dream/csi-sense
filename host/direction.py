#!/usr/bin/env python3
"""두 수신기의 TDOA로 움직임 방향(좌/우) 추정.

두 C6가 같은 패킷을 받으면, 프레임별 복소 CSI 비 H_A·conj(H_B)의
서브캐리어 위상 기울기로 경로 차이(Δ)를 추정할 수 있다.

절대 방향은 위상 편향 때문에 부정확하지만,
"정지 구간 대비 움직임 구간에서 Δ가 어느 쪽으로 변하는가"는
편향이 상쇄되어 방향(수신기 선 기준 좌/우)을 알려준다.

사용:
  .venv/bin/python host/direction.py data/csi/wave_test_*_ttyACM0.csv data/csi/wave_test_*_ttyACM1.csv
"""
import argparse
import csv
import re
import sys

import numpy as np

C = 3e8
DF = 312.5e3   # 서브캐리어 간격


def load(path):
    """seq → 복소 CSI."""
    out = {}
    for r in csv.reader(open(path)):
        if len(r) < 15 or r[0] != "CSI_DATA":
            continue
        seq = r[1]
        d = r[-1].strip().strip('"').strip('[]')
        vals = np.array([int(x) for x in re.findall(r"-?\d+", d)], dtype=float)
        m = (vals.size // 2) * 2
        if m < 16:
            continue
        v = vals[:m].reshape(-1, 2)
        out[seq] = v[:, 1] + 1j * v[:, 0]   # real + j·imag
    return out


def main():
    ap = argparse.ArgumentParser(description="TDOA 방향 추정")
    ap.add_argument("csv_a")
    ap.add_argument("csv_b")
    ap.add_argument("--win", type=int, default=60, help="윈도우 프레임 수")
    ap.add_argument("--hop", type=int, default=30)
    ap.add_argument("-o", "--out", default="out/plots/direction.png")
    args = ap.parse_args()

    A, B = load(args.csv_a), load(args.csv_b)
    common = [s for s in A if s in B]
    if len(common) < args.win:
        sys.exit(f"공통 패킷 부족: {len(common)}")

    m = min(min(A[s].size, B[s].size) for s in common)
    X, M = [], []   # X: 복소 비, M: motion 지표
    for s in common:
        a, b = A[s][:m], B[s][:m]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-9 or nb < 1e-9:
            continue
        X.append(a / na * np.conj(b / nb))
        M.append(np.mean(np.abs(np.abs(a) - np.abs(b))))
    X = np.array(X)
    M = np.array(M)
    n = len(X)

    k = np.arange(m)
    win = []
    for start in range(0, n - args.win, args.hop):
        seg = X[start:start + args.win]
        slopes = []
        for x in seg:
            w = np.abs(x)
            if w.sum() < 1e-9:
                continue
            ph = np.unwrap(np.angle(x))
            W = w / w.sum()
            kk = k - (W * k).sum()
            den = (W * kk * kk).sum()
            if den < 1e-12:
                continue
            slopes.append((W * kk * (ph - (W * ph).sum())).sum() / den)
        tau = np.median(slopes) / (2 * np.pi * DF)
        win.append({
            "t0": start,
            "motion": M[start:start + args.win].mean(),
            "delta": C * tau,          # 경로 차이(m)
        })
    if not win:
        sys.exit("윈도우 없음")

    motion = np.array([w["motion"] for w in win])
    delta = np.array([w["delta"] for w in win])
    thr = np.percentile(motion, 60)   # 상대적으로 조용한 구간 기준
    quiet = delta[motion <= thr]
    base = np.median(quiet) if quiet.size else np.median(delta)
    shift = delta - base

    print(f"{len(win)} 윈도우, 기준 Δ {base:+.3f} m")
    active = motion > np.percentile(motion, 85)
    if active.sum() == 0:
        print("움직임 구간 없음")
    else:
        s = np.median(shift[active])
        side = "오른쪽(+)" if s > 0 else "왼쪽(-)"
        print(f"움직임 구간 Δ 변화: {s:+.3f} m → {side} "
              f"(수신기 A→B 방향 기준)")
        print(f"  참고: 정지 구간 변동 std {delta[~active].std():.3f} m")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for _f in ("Noto Sans CJK KR", "NanumGothic", "Malgun Gothic"):
        if any(f.name == _f for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = _f
            break
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    t = np.arange(len(win))
    ax1.plot(t, delta, "o-", ms=3)
    ax1.axhline(base, ls="--", lw=0.8, color="gray")
    ax1.fill_between(t, delta.min(), delta.max(), where=active,
                     alpha=0.15, color="red", label="움직임 구간")
    ax1.set_ylabel("경로 차이 Δ (m)")
    ax1.legend()
    ax2.plot(t, motion, "o-", ms=3, color="tab:orange")
    ax2.set_ylabel("motion")
    ax2.set_xlabel("윈도우")
    fig.tight_layout()
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
