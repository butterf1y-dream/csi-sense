#!/usr/bin/env python3
"""SAR 이미징 검증용 합성 CSI 생성기.

알려진 반사체 위치에서의 왕복 경로 지연을 넣어 가짜 CSI 프레임을 만든다.
csi_sar.py가 그 위치에 봉우리를 만드는지 확인하는 테스트용.

모델: H[k] = 직접파 + a·exp(-j2π k Δf τ_excess) + 잡음
  τ_excess = (|S-Rf| + |Rf-R| - |S-R|) / c   (직접파 대비 추가 지연)

사용:
  .venv/bin/python host/sar_synth.py --sender 0.5,2 --rx0 0,0 --rx-step 0.05 \
      --positions 10 --reflector 0.5,1 -o out/synth
  .venv/bin/python host/csi_sar.py 'out/synth/sar_synth_*_p*.csv' \
      --sender 0.5,2 --rx0 0,0 --grid -1,2,-0.5,3 -o out/plots/sar_synth.png
"""
import argparse
import os

import numpy as np

C = 3e8
DF = 312.5e3
NSC = 128          # 서브캐리어 수 (프레임당 복소수 개수)
FRAMES = 150       # 위치당 프레임 수


def parse_pair(s):
    a, b = s.split(",")
    return float(a), float(b)


def main():
    ap = argparse.ArgumentParser(description="합성 SAR CSI 생성")
    ap.add_argument("--sender", required=True)
    ap.add_argument("--rx0", required=True)
    ap.add_argument("--rx-step", type=float, default=0.05)
    ap.add_argument("--positions", type=int, default=10)
    ap.add_argument("--reflector", required=True)
    ap.add_argument("--amp", type=float, default=0.25,
                    help="반사 세기 (직접파 대비)")
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("-o", "--out", default="out/synth")
    args = ap.parse_args()

    S = np.array(parse_pair(args.sender))
    Rf = np.array(parse_pair(args.reflector))
    rx0 = np.array(parse_pair(args.rx0))
    k = np.arange(NSC)
    os.makedirs(args.out, exist_ok=True)

    rng = np.random.default_rng(0)
    for i in range(args.positions):
        R = rx0 + np.array([i * args.rx_step, 0.0])
        d_direct = np.linalg.norm(S - R)
        d_reflect = np.linalg.norm(S - Rf) + np.linalg.norm(Rf - R)
        tau = (d_reflect - d_direct) / C
        H = 1.0 + args.amp * np.exp(-2j * np.pi * k * DF * tau)
        H += args.noise * (rng.normal(size=NSC) + 1j * rng.normal(size=NSC))

        # int8 스케일로 변환해서 실제 CSI처럼 [imag, real] 쌍으로 출력
        scale = 40 / np.abs(H).max()
        iq = np.empty(NSC * 2, dtype=int)
        iq[0::2] = np.clip(np.round(H.imag * scale), -128, 127)
        iq[1::2] = np.clip(np.round(H.real * scale), -128, 127)
        data = ",".join(map(str, iq))

        path = os.path.join(args.out, f"sar_synth_x_p{i:02d}.csv")
        with open(path, "w") as f:
            f.write("type,seq,mac,rssi,rate,noise_floor,fft_gain,agc_gain,"
                    "channel,local_timestamp,sig_len,rx_state,len,first_word,data\n")
            for n in range(FRAMES):
                f.write(f"CSI_DATA,{i*FRAMES+n},1a:00:00:00:00:00,-45,11,-96,"
                        f"32,4,11,{n*1000},47,0,{NSC*2},0,\"[{data}]\"\n")
        print(f"{path}  (τ_excess {tau*1e9:.0f}ns)")


if __name__ == "__main__":
    main()
