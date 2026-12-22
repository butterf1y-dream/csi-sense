# last_wish

C6 + ESP32로 Wi-Fi 신호를 재는 실험 모음.

- `firmware/` — C6 수동 스캐너 (주변 AP의 BSSID/RSSI 수집)
- `csi/` — 송신기/수신기 (서브캐리어 변화로 움직임 감지)
- `host/` — PC 스크립트 (기록 + 지도 + 베이스라인)

측정 데이터는 로컬 전용. git에 안 올라감.

```
out/
├── dataset/   # 라벨 CSV (ML 재료)
├── model/     # 학습된 모델 (joblib)
└── plots/     # 그래프/이미지 결과

public/dataset/  # 익명화 후 공개 가능한 사본 (SSID→AP_n, MAC→02:...)
```

익명화: `.venv/bin/python host/anonymize.py data/csi/*.csv` (매핑은 out/private_map.csv, gitignore됨)

## wifi_mapper (RSSI 지도)

```bash
./flash.sh            # C6에 스캐너 올리기
./log.sh              # 걸어다니며 p x,y → q로 종료
./map.sh              # out/map_3d.html 생성
```

## csi (움직임 감지)

PC 환경 준비 (처음 한 번):
```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r host/requirements.txt
```

```bash
# C6 = 송신, ESP32 = 수신 (1m 이상 떨어뜨리기)
cd csi/csi_send && idf.py -p /dev/ttyACM0 flash
cd ../csi_recv && idf.py -p /dev/ttyUSB0 flash

# 실시간 그래프: csi/tools/csi_viewer.html 을 Chrome으로 열기

# 라벨 기록 + 임계값
.venv/bin/python host/csi_record.py --port /dev/ttyUSB0 --label still --seconds 60
.venv/bin/python host/csi_record.py --port /dev/ttyUSB0 --label walk --seconds 60
.venv/bin/python host/csi_baseline.py data/csi/still_*.csv data/csi/walk_*.csv
.venv/bin/python host/csi_timeline.py data/csi/hand_xxx.csv -o out/timeline.png
.venv/bin/python host/csi_ml.py data/csi/still_*.csv data/csi/hand_*.csv
.venv/bin/python host/csi_delay.py data/csi/still_*.csv data/csi/hand_*.csv -o out/pdp.png
```

## 주의

- 남의 망에 접속/공격 금지. 이 프로젝트는 듣기만 함.
- 학교에서 측정할 땐 선생님 허락 받기.

MIT (LICENSE 참조)
