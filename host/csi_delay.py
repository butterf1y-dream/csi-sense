#!/usr/bin/env python3
"""CSI 지연 프로파일 (power delay profile).

서브캐리어 축으로 IFFT해서 경로 지연별 전력을 뽑는다.
가장 센 경로(직접파)를 기준으로 상대 지연 → 상대 거리를 보여줌.

  상대거리(m) ≈ c * Δτ / 2   (왕복이므로 /2)

사용:
  .venv/bin/python host/csi_delay.py data/csi/still_*.csv data/csi/hand_*.csv -o out/pdp.png

주의: 20/40MHz 대역폭 한계로 분해능은 ~7.5m(40MHz) 수준.
봉우리 위치는 보간되지만 정밀한 벽 두께 측정은 불가.
"""
import argparse
import csv
import glob
import os
import re

import numpy as np

C = 3e8
SUBCARRIER_SPACING = 312.5e3  # 802.11 20/40MHz 공통


def load_h(path):
    """복소 CSI H[k] 프레임 리스트."""
    frames = []
    rows = list(csv.reader(open(path)))
    for row in rows[1:] if rows and rows[0][0] == "CSI_DATA" else rows:
        d = row[-1].strip().strip('"').strip("[]")
        if not d:
            continue
        vals = np.array([int(x) for x in re.findall(r"-?\d+", d)],
                        dtype=float)
        m = (vals.size // 2) * 2
        if m < 16:
            continue
        v = vals[:m].reshape(-1, 2)
        # 문서 기준: [imag, real] 순서
        H = v[:, 1] + 1j * v[:, 0]
        frames.append(H)
    return frames


def pdp(frames, nfft):
    m = int(np.median([f.size for f in frames]))
    H = np.stack([f[:m] for f in frames if f.size >= m])
    # 널 서브캐리어 제거: 유효 구간만 남기고 구멍은 0으로 채워 균등 샘플 유지
    valid = np.abs(H).mean(axis=0) > 0
    if valid.sum() < 16:
        return np.zeros(nfft), int(valid.sum())
    lo, hi = np.argmax(valid), len(valid) - np.argmax(valid[::-1])
    H = H[:, lo:hi]
    # AGC 이득 변동 제거: 프레임별 정규화
    H = H / np.linalg.norm(H, axis=1, keepdims=True)
    win = np.hanning(H.shape[1])
    P = np.abs(np.fft.ifft(H * win[None, :], n=nfft)) ** 2
    return P.mean(axis=0), int(valid.sum())


def main():
    ap = argparse.ArgumentParser(description="CSI 지연 프로파일")
    ap.add_argument("files", nargs="+")
    ap.add_argument("-o", "--out", default="out/pdp.png")
    ap.add_argument("--nfft", type=int, default=1024)
    ap.add_argument("--peaks", type=int, default=3)
    ap.add_argument("-m", "--max-dist", type=float, default=60.0,
                    help="그래프 최대 상대거리(m)")
    args = ap.parse_args()

    paths = []
    for pat in args.files:
        found = glob.glob(pat)
        paths.extend(found if found else [pat])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for _f in ("Noto Sans CJK KR", "NanumGothic", "Malgun Gothic"):
        if any(f.name == _f for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = _f
            break
    plt.rcParams["axes.unicode_minus"] = False

    tau = np.arange(args.nfft) / (args.nfft * SUBCARRIER_SPACING)
    dist = C * tau / 2

    fig, ax = plt.subplots(figsize=(11, 5))
    for p in paths:
        frames = load_h(p)
        if len(frames) < 10:
            print(f"건너뜀 (프레임 부족): {p}")
            continue
        P, m = pdp(frames, args.nfft)
        Pdb = 10 * np.log10(P / P.max() + 1e-12)
        label = os.path.basename(p)
        ax.plot(dist, Pdb, lw=1, label=f"{label} ({len(frames)}f, {m}sc)")

        # 직접파(최대 봉우리) 기준 상대 봉우리
        idx = [i for i in range(1, len(Pdb) - 1)
               if Pdb[i] > Pdb[i - 1] and Pdb[i] > Pdb[i + 1]
               and Pdb[i] > -20]
        idx.sort(key=lambda i: -Pdb[i])
        tops = ", ".join(
            f"{i}: {dist[i]:.1f}m {Pdb[i]:.0f}dB" for i in idx[:args.peaks])
        print(f"{label}: 봉우리 {tops or '없음'}")

    ax.axvline(0, color="gray", lw=0.5, ls=":")
    ax.set_xlim(0, args.max_dist)
    ax.set_ylim(-60, 2)
    ax.set_xlabel("상대거리 (m)  [가장 센 경로 기준]")
    ax.set_ylabel("전력 (dB)")
    ax.set_title("CSI 지연 프로파일 (PDP) — 봉우리 = 반사 경로")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
