#!/usr/bin/env python3
"""SAR 역투영 이미징 (비간섭 방식).

수신기를 선로 따라 옮기며 찍은 CSI들로 2D 격자 이미지를 만든다.

원리:
  격자점 g에 반사체가 있으면, 수신기 위치 i에서의 왕복 경로는
      L_i(g) = |S-g| + |g-R_i|
  이 지연(τ=L/c)에서 수신 전력이 크게 나온다.
  모든 i에 대해 P_i(τ_i(g))를 더하면 반사체 위치에서 봉우리가 생긴다
  (타원들의 교점).

사용:
  .venv/bin/python host/csi_sar.py 'data/csi/sar_refl_*_p*.csv' \
      --sender 0.5,2.0 --rx0 0,0 --rx-step 0.05 \
      --grid -1,2,-0.5,3 --step 0.05 -o out/sar.png
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csi_delay import C, SUBCARRIER_SPACING, load_h, pdp  # noqa: E402


def parse_pair(s):
    a, b = s.split(",")
    return float(a), float(b)


def image_for(files, sender, rx0, rx_step, gx, gy, nfft, subtract=None):
    """격자 이미지 (dx, dy) 배열."""
    rx_positions = [(rx0[0] + i * rx_step, rx0[1]) for i in range(len(files))]

    def pdp_of(path):
        frames = load_h(path)
        if len(frames) < 10:
            return None
        P, _ = pdp(frames, nfft)
        return P / (P.sum() + 1e-12)

    profiles = []
    for p in files:
        pr = pdp_of(p)
        if pr is None:
            print(f"  건너뜀 (프레임 부족): {os.path.basename(p)}")
            continue
        profiles.append(pr)
    if len(profiles) < 3:
        sys.exit("유효 캡처가 3개 미만")
    rx_positions = rx_positions[:len(profiles)]

    if subtract:
        base = []
        for p in sorted(glob.glob(subtract)):
            pr = pdp_of(p)
            if pr is not None:
                base.append(pr)
        if len(base) == len(profiles):
            profiles = [max(a - b, 0) for a, b in zip(profiles, base)]
            print("베이스라인 차감 적용")
        else:
            print(f"베이스라인 개수 불일치 ({len(base)} vs {len(profiles)}) → 차감 생략")

    df = SUBCARRIER_SPACING
    bin_tau = 1.0 / (nfft * df)
    img = np.zeros((len(gy), len(gx)))
    for j, yy in enumerate(gy):
        for k, xx in enumerate(gx):
            acc = 0.0
            for i, (rx, pr) in enumerate(zip(rx_positions, profiles)):
                L = np.hypot(sender[0] - xx, sender[1] - yy) + \
                    np.hypot(rx[0] - xx, rx[1] - yy)
                idx = int(round((L / C) / bin_tau))
                if 0 <= idx < len(pr):
                    acc += pr[idx]
            img[j, k] = acc
    return img


def main():
    ap = argparse.ArgumentParser(description="SAR 역투영 이미징")
    ap.add_argument("files", help="SAR 캡처 글롭 (p00, p01 순서)")
    ap.add_argument("--sender", required=True, help="송신기 위치 x,y (m)")
    ap.add_argument("--rx0", required=True, help="수신기 시작 위치 x,y (m)")
    ap.add_argument("--rx-step", type=float, default=0.05,
                    help="수신기 이동 간격(m)")
    ap.add_argument("--grid", required=True,
                    help="격자 범위 xmin,xmax,ymin,ymax (m)")
    ap.add_argument("--step", type=float, default=0.05, help="격자 간격(m)")
    ap.add_argument("--nfft", type=int, default=1024)
    ap.add_argument("--subtract", default=None,
                    help="베이스라인 글롭 (반사체 없을 때 캡처)")
    ap.add_argument("-o", "--out", default="out/sar.png")
    args = ap.parse_args()

    files = sorted(glob.glob(args.files))
    if not files:
        sys.exit(f"파일 없음: {args.files}")
    sender = parse_pair(args.sender)
    rx0 = parse_pair(args.rx0)
    gxmin, gxmax, gymin, gymax = [float(v) for v in args.grid.split(",")]

    gx = np.arange(gxmin, gxmax + args.step, args.step)
    gy = np.arange(gymin, gymax + args.step, args.step)

    print(f"{len(files)}개 캡처, 격자 {len(gx)}x{len(gy)}")
    img = image_for(files, sender, rx0, args.rx_step, gx, gy,
                    args.nfft, args.subtract)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for _f in ("Noto Sans CJK KR", "NanumGothic", "Malgun Gothic"):
        if any(f.name == _f for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = _f
            break
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(img, origin="lower",
                   extent=[gx[0], gx[-1], gy[0], gy[-1]],
                   cmap="inferno", aspect="equal")
    n = int(round(len(files) * 1))
    ax.plot([sender[0]], [sender[1]], "x", color="cyan", ms=10,
            label="송신기")
    rx_line_x = [rx0[0] + i * args.rx_step for i in range(n)]
    ax.plot(rx_line_x, [rx0[1]] * n, "o-", color="lime", ms=3,
            lw=1, label="수신기 경로")
    ax.legend(loc="upper right")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("SAR 역투영 이미지")
    fig.colorbar(im, ax=ax, label="상대 전력")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
