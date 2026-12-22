#!/usr/bin/env python3
"""SAR 측정용 단계별 캡처.

# SAR(합성 개구) 측정이란?
#   안테나 하나를 직선으로 조금씩 옮기면서 신호를 모으면,
#   마치 "아주 긴 안테나 여러 개"로 동시에 측정한 것과 같은 효과가 난다.
#   각 위치에서 반사체까지의 왕복 거리가 달라지므로,
#   위치별 데이터를 합치면 반사체가 어디 있는지 그림으로 그릴 수 있다.
#
# 이 스크립트의 역할:
#   수신기(C6)를 10cm씩 옮겨가며 위치마다 몇 초간 CSI를 캡처하고,
#   파일명에 위치 번호(p00, p01, ...)를 붙여 저장한다.
#   이후 csi_sar.py가 이 파일들을 읽어 역투영 이미지를 만든다.
#
# 사용:
#   .venv/bin/python host/sar_collect.py --port /dev/ttyACM0 \
#       --positions 10 --step 0.05 --seconds 5 --label refl
"""
import argparse
import os
import sys
import time
from datetime import datetime

# 시리얼 통신 라이브러리 (없으면 안내 후 종료)
try:
    import serial
except ImportError:
    sys.exit("pyserial 필요: .venv/bin/pip install -r host/requirements.txt")

# 수신기 종류별 CSI 줄의 "헤더" 정의.
# 헤더는 시리얼로 매번 오지 않을 수 있으므로(리셋 후 첫 프레임에만 출력),
# 파일 맨 첫 줄에 어떤 컬럼인지 우리가 직접 써넣는다.
C6_HEADER = ("type,seq,mac,rssi,rate,noise_floor,fft_gain,agc_gain,channel,"
             "local_timestamp,sig_len,rx_state,len,first_word,data")
CLASSIC_HEADER = ("type,id,mac,rssi,rate,sig_mode,mcs,bandwidth,smoothing,"
                  "not_sounding,aggregation,stbc,fec_coding,sgi,noise_floor,"
                  "ampdu_cnt,channel,secondary_channel,local_timestamp,ant,"
                  "sig_len,rx_format,len,first_word,data")


def capture(ser, seconds, path):
    """지정 시간 동안 시리얼에서 CSI_DATA 줄만 골라 파일로 저장.

    - 헤더가 아직 없으면 첫 프레임의 컬럼 수(25개면 ESP32, 15개면 C6)로
      어떤 헤더를 쓸지 판단한다.
    - 반환값: 저장한 프레임 수.
    """
    header = None
    n = 0
    t_end = time.time() + seconds
    with open(path, "w") as f:
        while time.time() < t_end:
            line = ser.readline().decode("utf-8", "replace").strip()
            # CSI_DATA가 아닌 줄(부팅 로그, 경고 메시지 등)은 버린다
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
    ap.add_argument("--port", default="/dev/ttyACM0",
                    help="수신기 시리얼 포트")
    ap.add_argument("--baud", type=int, default=921600,
                    help="수신기 보드레이트 (csi_recv 기본값)")
    ap.add_argument("--positions", type=int, default=10,
                    help="측정 위치 개수")
    ap.add_argument("--step", type=float, default=0.05,
                    help="위치 간격(m)")
    ap.add_argument("--seconds", type=int, default=5,
                    help="위치당 캡처 시간")
    ap.add_argument("--label", default="sar",
                    help="파일 이름 접두사 (반사체 유무 구분용: refl / base)")
    ap.add_argument("--outdir", default="data/csi")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    # 같은 세션의 파일끼리 이름이 묶이도록 시작 시각을 한 번만 만든다
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ser = serial.Serial(args.port, args.baud, timeout=0.2)
    ser.reset_input_buffer()   # 이전에 남아있던 데이터 버리기

    print(f"수신기 {args.port} 준비 완료.")
    print(f"총 {args.positions}개 위치 x {args.seconds}초, 간격 {args.step*100:.0f}cm")
    print("순서: 수신기를 위치 0에 두고 엔터 → 캡처 → 다음 위치로 이동 ...\n")

    try:
        for i in range(args.positions):
            d = i * args.step
            # 사용자가 실제로 보드를 옮긴 뒤 엔터를 누르면 캡처 시작
            input(f"위치 {i} ({d:.2f}m)에 수신기를 두고 엔터...")
            path = os.path.join(args.outdir,
                                f"{args.label}_{stamp}_p{i:02d}.csv")
            n = capture(ser, args.seconds, path)
            print(f"  → {n} 프레임 저장: {path}")
    finally:
        ser.close()   # 중간에 Ctrl-C 해도 포트는 닫는다
    print("\n완료! 이제 csi_sar.py로 이미지 생성.")


if __name__ == "__main__":
    main()
