#!/usr/bin/env python3
"""스켈레톤 움직임 → CSI 시뮬레이터.

카메라 없이 시작하는 버전: 관절 좌표를 수학적으로 애니메이션하고,
몸을 점 반사체 집합으로 근사해서 가상 송신기·수신기 사이의 CSI를 합성.

모델:
  H[k] = 직접파 + Σ_j a_j · exp(-j2π k Δf τ_j)
  τ_j = (|TX - J_j| + |J_j - RX| - |TX - RX|) / c

체형 파라미터(팔 길이, 어깨 폭 등)를 바꾸면 같은 동작도 다른 CSI가 나옴.

출력은 csi_recv와 같은 CSI_DATA CSV → csi_ml.py로 바로 학습 가능.

사용:
  .venv/bin/python host/pose_synth.py --label still --seconds 10
  .venv/bin/python host/pose_synth.py --label hand  --seconds 10
  .venv/bin/python host/pose_synth.py --label walk  --seconds 10 --shoulder 0.45
"""
import argparse
import os

import numpy as np

C = 3e8
DF = 312.5e3     # 서브캐리어 간격
NSC = 128        # 서브캐리어 수
RATE = 60        # 초당 프레임


def body_params(args):
    """체형 파라미터 (사람마다 다르게)."""
    return {
        "height": args.height,          # 전체 키 (m)
        "shoulder": args.shoulder,      # 어깨 반폭
        "arm": args.arm,                # 팔 길이
        "leg": args.leg,                # 다리 길이
    }


def joints_at(t, action, P, phase=0.0):
    """t(초)에서 관절 3D 좌표를 반환. 사람은 원점 근처에 서 있음.

    반환: {이름: (x, y, z)}  x=좌우, y=전후, z=높이
    """
    h = P["height"]
    hip_z = P["leg"] * 0.9
    shoulder_z = hip_z + (h - P["leg"]) * 0.75
    head_z = min(h - 0.12, shoulder_z + 0.25)
    sw = P["shoulder"]

    J = {
        "head": np.array([0.0, 0.0, head_z]),
        "l_shoulder": np.array([-sw, 0.0, shoulder_z]),
        "r_shoulder": np.array([sw, 0.0, shoulder_z]),
        "hip": np.array([0.0, 0.0, hip_z]),
        "l_hip": np.array([-sw * 0.6, 0.0, hip_z]),
        "r_hip": np.array([sw * 0.6, 0.0, hip_z]),
    }
    s = np.sin(2 * np.pi * t + phase)

    if action == "hand":
        ang = 0.9 * np.sin(2 * np.pi * 1.2 * t)
        J["r_elbow"] = J["r_shoulder"] + P["arm"] * np.array(
            [0.35 * np.cos(ang), 0.2 * np.sin(ang), -0.35])
        J["r_wrist"] = J["r_elbow"] + P["arm"] * np.array(
            [0.5 * np.cos(ang + 0.6), 0.3 * np.sin(ang + 0.6), 0.55])
        J["l_elbow"] = J["l_shoulder"] + P["arm"] * np.array(
            [-0.2, 0, -0.45])
        J["l_wrist"] = J["l_elbow"] + P["arm"] * np.array([-0.1, 0.1, -0.5])
        J["l_knee"] = J["l_hip"] + np.array([0, 0, -P["leg"] * 0.5])
        J["r_knee"] = J["r_hip"] + np.array([0, 0, -P["leg"] * 0.5])
        J["l_ankle"] = J["l_knee"] + np.array([0, 0, -P["leg"] * 0.45])
        J["r_ankle"] = J["r_knee"] + np.array([0, 0, -P["leg"] * 0.45])
    elif action == "walk":
        # 제자리 걷기: 다리/팔 교대
        J["l_knee"] = J["l_hip"] + np.array(
            [0, s * P["leg"] * 0.25, -P["leg"] * 0.5])
        J["r_knee"] = J["r_hip"] + np.array(
            [0, -s * P["leg"] * 0.25, -P["leg"] * 0.5])
        J["l_ankle"] = J["l_knee"] + np.array(
            [0, s * P["leg"] * 0.3, -P["leg"] * 0.45])
        J["r_ankle"] = J["r_knee"] + np.array(
            [0, -s * P["leg"] * 0.3, -P["leg"] * 0.45])
        J["l_elbow"] = J["l_shoulder"] + np.array(
            [0, -s * 0.15, -0.3])
        J["r_elbow"] = J["r_shoulder"] + np.array(
            [0, s * 0.15, -0.3])
        J["l_wrist"] = J["l_elbow"] + np.array([0, -s * 0.15, -0.25])
        J["r_wrist"] = J["r_elbow"] + np.array([0, s * 0.15, -0.25])
        J["head"] = J["head"] + np.array([0, 0, 0.01 * s])
    else:  # still: 호흡만
        breath = 0.01 * np.sin(2 * np.pi * 0.3 * t)
        for k in J:
            J[k] = J[k] + np.array([0, 0, breath * (J[k][2] / h)])
        J["l_elbow"] = J["l_shoulder"] + np.array([-0.05, 0, -0.3])
        J["r_elbow"] = J["r_shoulder"] + np.array([0.05, 0, -0.3])
        J["l_wrist"] = J["l_elbow"] + np.array([0, 0, -0.28])
        J["r_wrist"] = J["r_elbow"] + np.array([0, 0, -0.28])
        J["l_knee"] = J["l_hip"] + np.array([0, 0, -P["leg"] * 0.5])
        J["r_knee"] = J["r_hip"] + np.array([0, 0, -P["leg"] * 0.5])
        J["l_ankle"] = J["l_knee"] + np.array([0, 0, -P["leg"] * 0.45])
        J["r_ankle"] = J["r_knee"] + np.array([0, 0, -P["leg"] * 0.45])
    return J


# 관절별 반사 세기 (몸통이 크고 손목은 작음)
WEIGHT = {"head": 1.6, "l_shoulder": 1.3, "r_shoulder": 1.3,
          "hip": 1.5, "l_hip": 1.0, "r_hip": 1.0,
          "l_elbow": 0.7, "r_elbow": 0.7,
          "l_wrist": 0.5, "r_wrist": 0.5,
          "l_knee": 0.8, "r_knee": 0.8,
          "l_ankle": 0.5, "r_ankle": 0.5}


def synthesize(t, action, P, tx, rx, rng):
    """t에서 128서브캐리어 복소 CSI."""
    J = joints_at(t, action, P)
    k = np.arange(NSC)

    d_direct = np.linalg.norm(tx - rx)
    H = np.ones(NSC, dtype=complex)   # 직접파

    for name, pos in J.items():
        d = np.linalg.norm(tx - pos) + np.linalg.norm(pos - rx)
        tau = (d - d_direct) / C
        a = WEIGHT.get(name, 0.6)
        # 거리에 따른 감쇠 + 고정 위상(반사 시 위상 뒤집힘 근사)
        a *= 1.0 / (1.0 + d)
        H += a * np.exp(-2j * np.pi * k * DF * tau)

    # 수신기 잡음 (진폭/위상)
    H += 0.02 * (rng.normal(size=NSC) + 1j * rng.normal(size=NSC))
    return H


def to_csi_line(seq, H):
    """복소 CSI → CSI_DATA 한 줄 (int8 [imag, real] 쌍)."""
    scale = 40.0 / np.abs(H).max()
    iq = np.empty(NSC * 2, dtype=int)
    iq[0::2] = np.clip(np.round(H.imag * scale), -128, 127)
    iq[1::2] = np.clip(np.round(H.real * scale), -128, 127)
    data = ",".join(map(str, iq))
    return (f"CSI_DATA,{seq},1a:00:00:00:00:00,-45,11,-96,32,4,11,"
            f"{seq * 1000},47,0,{NSC * 2},0,\"[{data}]\"")


def main():
    ap = argparse.ArgumentParser(description="스켈레톤 → CSI 시뮬레이터")
    ap.add_argument("--label", default="still",
                    choices=["still", "hand", "walk"])
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--height", type=float, default=1.7)
    ap.add_argument("--shoulder", type=float, default=0.22)
    ap.add_argument("--arm", type=float, default=0.32)
    ap.add_argument("--leg", type=float, default=0.8)
    ap.add_argument("--tx", default="0,0,1.2", help="송신기 x,y,z")
    ap.add_argument("--rx", default="2.0,0,1.2", help="수신기 x,y,z")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="out/dataset")
    args = ap.parse_args()

    P = body_params(args)
    tx = np.array([float(v) for v in args.tx.split(",")])
    rx = np.array([float(v) for v in args.rx.split(",")])
    rng = np.random.default_rng(args.seed)

    n = int(args.seconds * RATE)
    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(
        args.outdir,
        f"{args.label}_sim_h{args.height:.2f}_s{args.seed}_{int(args.seconds)}s.csv")
    with open(path, "w") as f:
        f.write("type,seq,mac,rssi,rate,noise_floor,fft_gain,agc_gain,"
                "channel,local_timestamp,sig_len,rx_state,len,first_word,data\n")
        phase = rng.uniform(0, 2 * np.pi)
        for i in range(n):
            H = synthesize(i / RATE, args.label, P, tx, rx, rng)
            f.write(to_csi_line(i, H) + "\n")
    print(f"{path}  ({n} 프레임, {args.label}, 키 {args.height}m)")


if __name__ == "__main__":
    main()
