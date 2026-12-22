#!/usr/bin/env python3
"""CSI 라벨 기록. csi_recv 시리얼에서 CSI_DATA 줄만 받아서 저장.

사용:
  .venv/bin/python host/csi_record.py --port /dev/ttyUSB0 --label still --seconds 60
  → data/csi/still_<시간>.csv 생성

label은 still / walk 등 자유롭게. q + 엔터로 중간 종료.
"""
import argparse
import os
import select
import sys
import time
from datetime import datetime

try:
    import serial
except ImportError:
    sys.exit("pyserial 필요: .venv/bin/pip install -r host/requirements.txt")

CLASSIC_HEADER = ("type,id,mac,rssi,rate,sig_mode,mcs,bandwidth,smoothing,"
                  "not_sounding,aggregation,stbc,fec_coding,sgi,noise_floor,"
                  "ampdu_cnt,channel,secondary_channel,local_timestamp,ant,"
                  "sig_len,rx_format,len,first_word,data")
C6_HEADER = ("type,seq,mac,rssi,rate,noise_floor,fft_gain,agc_gain,channel,"
             "local_timestamp,sig_len,rx_state,len,first_word,data")


def main():
    ap = argparse.ArgumentParser(description="CSI 라벨 기록")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--label", default="still")
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--outdir", default="out/dataset",
                    help="라벨 CSV 저장 위치 (기본 out/dataset)")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(args.outdir, f"{args.label}_{stamp}.csv")

    ser = serial.Serial(args.port, args.baud, timeout=0.2)
    ser.reset_input_buffer()
    print(f"{path} 에 {args.seconds}초 기록 (q + 엔터 = 중단)")

    header = None
    n = 0
    t_end = time.time() + args.seconds
    use_stdin = sys.stdin.isatty()
    with open(path, "w") as f:
        while time.time() < t_end:
            watch = [ser] + ([sys.stdin] if use_stdin else [])
            r, _, _ = select.select(watch, [], [], 0.2)
            for fd in r:
                if fd is ser:
                    line = ser.readline().decode("utf-8", "replace").strip()
                    if not line.startswith("CSI_DATA"):
                        # 첫 줄 헤더(type,id,mac,...)면 저장
                        if line.startswith("type,") and header is None:
                            header = line
                            f.write(line + "\n")
                        continue
                    if header is None:
                        # 헤더를 못 받았으면 컬럼 수로 칩 구분 후 생성
                        ncol = line.count(",") + 1
                        header = (CLASSIC_HEADER if ncol == 25
                                  else C6_HEADER)
                        f.write(header + "\n")
                    f.write(line + "\n")
                    n += 1
                    if n % 500 == 0:
                        print(f"  {n} 프레임...")
                else:
                    if sys.stdin.readline().strip() == "q":
                        t_end = 0
                        break

    print(f"완료: {n} 프레임 → {path}")


if __name__ == "__main__":
    main()
