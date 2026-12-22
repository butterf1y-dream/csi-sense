#!/usr/bin/env python3
"""SAR 측정용 단계별 캡처.

수신기를 일정 간격으로 옮겨가며 각 위치에서 CSI를 캡처한다.
나중에 csi_sar.py가 역투영 이미지를 만든다.

사용:
  .venv/bin/python host/sar_collect.py --port /dev/ttyACM0 --positions 10 --step 0.05 --seconds 5 --label refl

각 위치에서:
  "위치 3 (0.15m)에서 엔터" → 수신기를 그 위치로 옮기고 엔터 → 5초 캡처
"""
import argparse
import csv
import os
import sys
import time
from datetime import datetime

try:
    import serial
except ImportError:
    sys.exit("pyserial 필요: .venv/bin/pip install -r host/requirements.txt")

C6_HEADER = ("type,seq,mac,rssi,rate,noise_floor,fft_gain,agc_gain,channel,"
             "local_timestamp,sig_len,rx_state,len,first_word,data")
CLASSIC_HEADER = ("type,id,mac,rssi,rate,sig_mode,mcs,bandwidth,smoothing,"
                  "not_sounding,aggregation,stbc,fec_coding,sgi,noise_floor,"
                  "ampdu_cnt,channel,secondary_channel,local_timestamp,ant,"
                  "sig_len,rx_format,len,first_word,data")


def capture(ser, seconds, path):
    header = None
    n = 0
    t_end = time.time() + seconds
    with open(path, "w") as f:
        while time.time() < t_end:
            line = ser.readline().decode("utf-8", "replace").strip()
            if not line or not line.startswith("CSI_DATA"):
                continue
            if header is None:
                ncol = line.count(",") + 1
                header = CLASSIC_HEADER if ncol == 25 else C6_HEADER
                f.write(header + "\n")
            f.write(line + "\n")
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description="SAR 단계별 캡처")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--positions", type=int, default=10)
    ap.add_argument("--step", type=float, default=0.05, help="간격(m)")
    ap.add_argument("--seconds", type=int, default=5)
    ap.add_argument("--label", default="sar")
    ap.add_argument("--outdir", default="data/csi")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ser = serial.Serial(args.port, args.baud, timeout=0.2)
    ser.reset_input_buffer()

    print(f"수신기 {args.port} 준비 완료.")
    print(f"총 {args.positions}개 위치 x {args.seconds}초, 간격 {args.step*100:.0f}cm")
    print("순서: 수신기를 위치 0에 두고 엔터 → 캡처 → 다음 위치로 이동 ...\n")

    try:
        for i in range(args.positions):
            d = i * args.step
            input(f"위치 {i} ({d:.2f}m)에 수신기를 두고 엔터...")
            path = os.path.join(args.outdir, f"{args.label}_{stamp}_p{i:02d}.csv")
            n = capture(ser, args.seconds, path)
            print(f"  → {n} 프레임 저장: {path}")
    finally:
        ser.close()
    print("\n완료! 이제 csi_sar.py로 이미지 생성.")


if __name__ == "__main__":
    main()
