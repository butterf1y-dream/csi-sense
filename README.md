# last_wish

Wi-Fi 신호로 공간을 읽는 프로젝트.
ESP32 계열 보드(C6 / ESP32)로 CSI·RSSI를 수집해서 움직임 감지, ML 분류,
SAR 이미징까지 단계적으로 진행한다.

## 구성

- `firmware/` — C6 수동 스캐너 (주변 AP의 BSSID/RSSI 수집 → 지도)
- `csi/` — CSI 송신기/수신기 펌웨어 + 브라우저 실시간 뷰어
- `host/` — PC 도구 (기록, 분석, ML, SAR 이미징, 보드 GUI)

## PC 환경 (처음 한 번)

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r host/requirements.txt
```

## wifi_mapper — RSSI 지도

```bash
./flash.sh            # C6에 스캐너 올리기
./log.sh              # 걸어다니며 p x,y → q로 종료
./map.sh              # out/plots/ 에 2D + 3D HTML 지도
```

## csi — 움직임 감지 / ML / SAR

펌웨어:

```bash
cd csi/csi_send && idf.py -p /dev/ttyACM0 flash   # 송신
cd ../csi_recv && idf.py -p /dev/ttyUSB0 flash    # 수신
```

실시간 그래프: `csi/tools/csi_viewer.html` 을 Chrome으로 열기.

PC 도구:

```bash
.venv/bin/python host/board_ui.py           # 보드 연결 상태 GUI
.venv/bin/python host/csi_record.py --port /dev/ttyUSB0 --label still --seconds 60
.venv/bin/python host/csi_dual.py --ports /dev/ttyACM0,/dev/ttyACM1 --seconds 20
.venv/bin/python host/csi_baseline.py out/dataset/still_*.csv out/dataset/hand_*.csv
.venv/bin/python host/csi_timeline.py out/dataset/hand_xxx.csv
.venv/bin/python host/csi_ml.py out/dataset/still_*.csv out/dataset/hand_*.csv --verbose
.venv/bin/python host/csi_delay.py out/dataset/still_*.csv out/dataset/hand_*.csv --mp 4
.venv/bin/python host/sar_collect.py --port /dev/ttyACM0 --positions 10
.venv/bin/python host/csi_sar.py 'out/dataset/sar_*_p*.csv' --sender 0.5,2 --rx0 0,0 --grid -1,2,-0.5,3
```

## 데이터 정책

측정 원본은 로컬 전용 (gitignore). 공개용은 익명화 사본만.

```
out/
├── dataset/   # 라벨 CSV (ML 재료)
├── model/     # 학습된 모델 (joblib)
└── plots/     # 그래프/이미지 결과

public/dataset/  # 익명화 후 공개 가능한 사본 (SSID→AP_n, MAC→02:...)
```

익명화: `.venv/bin/python host/anonymize.py data/csi/*.csv`
(매핑은 `out/private_map.csv`, gitignore됨)

## 주의

- 남의 망에 접속/공격 금지. 이 프로젝트는 듣기만 함.
- 학교에서 측정할 땐 선생님 허락 받기.

MIT (LICENSE 참조)
