#!/usr/bin/env python3
"""두 수신기의 CSI를 동시에 캡처.

사용:
  .venv/bin/python host/csi_dual.py --ports /dev/ttyACM0,/dev/ttyACM1 --label dual --seconds 30

결과: data/csi/dual_<시각>_<포트>.csv 두 개 (같은 시작 시각 기준).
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
    ap = argparse.ArgumentParser(description="동시 수신 CSI 캡처")
    ap.add_argument("--ports", required=True, help="예: /dev/ttyACM0,/dev/ttyACM1")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--label", default="dual")
    ap.add_argument("--seconds", type=int, default=30)
    ap.add_argument("--outdir", default="data/csi")
    args = ap.parse_args()

    ports = [p.strip() for p in args.ports.split(",") if p.strip()]
    if len(ports) < 2:
        sys.exit("포트 2개 필요: --ports A,B")

    os.makedirs(args.outdir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    sers, files, headers, counts = {}, {}, {}, {}
    for p in ports:
        sers[p] = serial.Serial(p, args.baud, timeout=0.2)
        sers[p].reset_input_buffer()
        name = os.path.basename(p)
        path = os.path.join(args.outdir, f"{args.label}_{stamp}_{name}.csv")
        files[p] = open(path, "w")
        headers[p] = None
        counts[p] = 0
        print(f"{p} → {path}")

    t_end = time.time() + args.seconds
    try:
        while time.time() < t_end:
            ready, _, _ = select.select(list(sers.values()), [], [], 0.2)
            for s in ready:
                p = s.port
                line = s.readline().decode("utf-8", "replace").strip()
                if not line:
                    continue
                if line.startswith("CSI_DATA"):
                    if headers[p] is None:
                        ncol = line.count(",") + 1
                        headers[p] = (CLASSIC_HEADER if ncol == 25
                                      else C6_HEADER)
                        files[p].write(headers[p] + "\n")
                    files[p].write(line + "\n")
                    counts[p] += 1
                elif line.startswith("type,") and headers[p] is None:
                    headers[p] = line
                    files[p].write(line + "\n")
    finally:
        for p in ports:
            files[p].close()
            sers[p].close()
            print(f"{p}: {counts[p]} 프레임")


if __name__ == "__main__":
    main()
