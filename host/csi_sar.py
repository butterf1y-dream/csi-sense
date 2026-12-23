#!/usr/bin/env python3
"""SAR 역투영 이미징 (비간섭 방식).

# 원리
#   수신기를 위치 R_i (i=0..N-1)에서 각각 측정했다고 하자.
#   어떤 점 g에 반사체가 있으면, 그 반사체를 거쳐 가는 신호의
#   왕복 경로 길이는
#       L_i(g) = |S - g| + |g - R_i|        (S = 송신기)
#   이고, 도달 지연은 τ_i(g) = L_i(g) / c 다.
#   따라서 각 위치의 지연 프로파일 P_i를 τ_i(g) 지점에서 읽어
#   모든 i를 더하면, g에 반사체가 있을 때만 큰 값이 나온다.
#   기하학적으로는 "송신기·수신기를 초점으로 하는 타원들"의 교점을 찾는 것.
#
# 이 방식은 위상(절대 위상)을 맞출 필요가 없어서(비간섭),
# 위치마다 독립 캡처한 데이터를 그대로 쓸 수 있다. 대신 해상도는 낮다.
#
# 사용:
#   .venv/bin/python host/csi_sar.py 'data/csi/sar_refl_*_p*.csv' \
#       --sender 0.5,2.0 --rx0 0,0 --rx-step 0.05 \
#       --grid -1,2,-0.5,3 --step 0.05 -o out/sar.png
"""
import argparse
import glob
import os
import sys

import numpy as np

# csi_delay.py의 함수들(복소 CSI 로딩, 지연 프로파일)을 그대로 재사용
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csi_delay import C, SUBCARRIER_SPACING, load_h, pdp  # noqa: E402


def parse_pair(s):
    """"x,y" 문자열 → (float, float)."""
    a, b = s.split(",")
    return float(a), float(b)


def image_for(files, sender, rx_positions, gx, gy, nfft, subtract=None):
    """격자 이미지 배열 (dy, dx) 반환.

    files        : 위치 순서대로 정렬된 캡처 파일들
    sender       : 송신기 좌표 (x, y)
    rx_positions : 각 파일에 대응하는 수신기 좌표 리스트 [(x,y), ...]
    gx, gy       : 격자 좌표 축
    subtract     : (선택) 반사체 없이 찍은 베이스라인 글롭 → 차감하면
                   주변 벽/가구 같은 고정 반사의 영향을 줄일 수 있다.
    """
    rx_positions = rx_positions[:len(files)]

    def pdp_of(path):
        """한 캡처의 정규화된 지연 프로파일(전력)을 구한다."""
        frames = load_h(path)
        if len(frames) < 10:      # 프레임이 너무 적으면 잡음뿐이라 버린다
            return None
        P, _ = pdp(frames, nfft)
        return P / (P.sum() + 1e-12)   # 총 전력 1로 정규화

    profiles, kept = [], []
    for i, p in enumerate(files):
        pr = pdp_of(p)
        if pr is None:
            print(f"  건너뜀 (프레임 부족): {os.path.basename(p)}")
            continue
        profiles.append(pr)
        kept.append(i)
    if len(profiles) < 3:
        sys.exit("유효 캡처가 3개 미만")
    rx_positions = [rx_positions[i] for i in kept]

    # (선택) 반사체 없는 베이스라인을 빼서 반사체에 의한 성분만 남긴다
    if subtract:
        base = []
        for p in sorted(glob.glob(subtract)):
            pr = pdp_of(p)
            if pr is not None:
                base.append(pr)
        if len(base) == len(profiles):
            profiles = [np.maximum(a - b, 0) for a, b in zip(profiles, base)]
            print("베이스라인 차감 적용")
        else:
            print(f"베이스라인 개수 불일치 ({len(base)} vs {len(profiles)}) → 차감 생략")

    # 지연 축 간격(초). nfft가 클수록 촘촘해서 보간 오차가 줄어든다.
    bin_tau = 1.0 / (nfft * SUBCARRIER_SPACING)

    img = np.zeros((len(gy), len(gx)))
    for j, yy in enumerate(gy):
        for k, xx in enumerate(gx):
            acc = 0.0
            for rx, pr in zip(rx_positions, profiles):
                # 이 격자점을 거치는 왕복 경로 길이와 그 지연 인덱스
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
    ap.add_argument("--rx0", default=None, help="수신기 시작 위치 x,y (m)")
    ap.add_argument("--rx-step", type=float, default=0.05,
                    help="수신기 이동 간격(m)")
    ap.add_argument("--rx-pos", default=None,
                    help="수신기 위치 목록 'x1,y1;x2,y2;...' (파일 순서와 일치). "
                         "회전형 측정 시 사용. 지정하면 --rx0/--rx-step 무시")
    ap.add_argument("--grid", required=True,
                    help="격자 범위 xmin,xmax,ymin,ymax (m)")
    ap.add_argument("--step", type=float, default=0.05, help="격자 간격(m)")
    ap.add_argument("--nfft", type=int, default=1024,
                    help="지연 프로파일 FFT 크기 (클수록 촘촘)")
    ap.add_argument("--subtract", default=None,
                    help="베이스라인 글롭 (반사체 없을 때 캡처)")
    ap.add_argument("-o", "--out", default="out/sar.png")
    args = ap.parse_args()

    files = sorted(glob.glob(args.files))
    if not files:
        sys.exit(f"파일 없음: {args.files}")
    sender = parse_pair(args.sender)
    if args.rx_pos:
        # 회전형 등 임의 위치: 'x1,y1;x2,y2;...'
        rx_positions = [parse_pair(p) for p in args.rx_pos.split(";") if p]
    elif args.rx0:
        rx0 = parse_pair(args.rx0)
        rx_positions = [(rx0[0] + i * args.rx_step, rx0[1])
                        for i in range(len(files))]
    else:
        sys.exit("--rx0 또는 --rx-pos 중 하나는 필요")
    gxmin, gxmax, gymin, gymax = [float(v) for v in args.grid.split(",")]

    gx = np.arange(gxmin, gxmax + args.step, args.step)
    gy = np.arange(gymin, gymax + args.step, args.step)

    print(f"{len(files)}개 캡처, 격자 {len(gx)}x{len(gy)}")
    img = image_for(files, sender, rx_positions, gx, gy,
                    args.nfft, args.subtract)

    # ---- 시각화 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    # 한글이 깨지지 않게 CJK 폰트가 있으면 사용
    for _f in ("Noto Sans CJK KR", "NanumGothic", "Malgun Gothic"):
        if any(f.name == _f for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = _f
            break
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(img, origin="lower",
                   extent=[gx[0], gx[-1], gy[0], gy[-1]],
                   cmap="inferno", aspect="equal")
    n = len(files)
    # 송신기와 수신기 이동 경로를 그림 위에 표시
    ax.plot([sender[0]], [sender[1]], "x", color="cyan", ms=10,
            label="송신기")
    rxp = rx_positions[:n]
    ax.plot([p[0] for p in rxp], [p[1] for p in rxp], "o-", color="lime",
            ms=3, lw=1, label="수신기 경로")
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
