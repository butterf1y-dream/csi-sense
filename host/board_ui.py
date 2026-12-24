#!/usr/bin/env python3
"""보드 연결 상태 GUI (PySide6).

- 2초마다 /dev/ttyACM*, /dev/ttyUSB* 스캔
- 각 포트의 USB 브리지 정보 표시 (CH343, CP210x 등)
- [칩 확인] 버튼으로 esptool 실행 → ESP32-C6 / ESP32-D0WD 등 칩 이름 표시
- 포트별 메모(역할 이름) 입력 가능

실행:
  .venv/bin/python host/board_ui.py
"""
import glob
import os
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMainWindow,
                               QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

ESPTOOL_PY = os.path.expanduser(
    "~/.espressif/python_env/idf6.0_py3.14_env/bin/python")
PORT_GLOBS = ["/dev/ttyACM*", "/dev/ttyUSB*"]
USB_NAMES = {
    "1a86:55d3": "CH343",
    "1a86:7523": "CH340",
    "10c4:ea60": "CP210x",
    "303a:1001": "ESP 내장 USB (JTAG)",
    "303a:4001": "ESP 내장 USB",
}


def find_ports():
    ports = []
    for pat in PORT_GLOBS:
        ports.extend(sorted(glob.glob(pat)))
    return ports


def usb_info(port):
    """(vid:pid, 브리지 이름) 추정."""
    name = os.path.basename(port)
    dev = Path(f"/sys/class/tty/{name}/device")
    if not dev.exists():
        return "-", "-"
    # device → ../../ (USB 인터페이스 디렉터리)에서 idVendor/idProduct 읽기
    for parent in [dev] + list(dev.parents)[:4]:
        vid = parent / "idVendor"
        pid = parent / "idProduct"
        if vid.exists() and pid.exists():
            key = f"{vid.read_text().strip()}:{pid.read_text().strip()}"
            return key, USB_NAMES.get(key, "USB")
    return "-", "-"


class ChipProbe(QThread):
    """esptool을 별도 스레드에서 실행해서 UI가 안 멈추게."""
    done = Signal(str, str)   # port, 결과 문자열

    def __init__(self, port):
        super().__init__()
        self.port = port

    def run(self):
        try:
            out = subprocess.run(
                [ESPTOOL_PY, "-m", "esptool", "--chip", "auto",
                 "--port", self.port, "--before", "default-reset",
                 "--after", "hard-reset", "chip-id"],
                capture_output=True, text=True, timeout=60)
            text = (out.stdout + out.stderr)
            chip = "?"
            for line in text.splitlines():
                if "Chip type:" in line:
                    chip = line.split("Chip type:")[1].strip()
                    break
            else:
                chip = "확인 실패"
            self.done.emit(self.port, chip)
        except Exception as e:  # noqa: BLE001
            self.done.emit(self.port, f"오류: {e}")


class BoardMonitor(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("csi-sense 보드 모니터")
        self.resize(820, 420)
        self.chips = {}      # port -> 칩 이름
        self.probes = {}     # port -> ChipProbe (참조 유지)
        self.notes = {}      # port -> 역할 메모

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        top = QHBoxLayout()
        self.status = QLabel("스캔 중...")
        self.auto = QCheckBox("자동 새로고침 (2초)")
        self.auto.setChecked(True)
        refresh = QPushButton("새로고침")
        refresh.clicked.connect(self.refresh)
        top.addWidget(self.status, 1)
        top.addWidget(self.auto)
        top.addWidget(refresh)
        layout.addLayout(top)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["포트", "USB 브리지", "칩", "역할(메모)", "상태"])
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(2000)
        self.refresh()

    def refresh(self):
        if not self.auto.isChecked():
            return
        ports = find_ports()
        self.status.setText(
            f"보드 {len(ports)}개 연결됨" if ports else "연결된 보드 없음")
        self.table.setRowCount(len(ports))
        for row, port in enumerate(ports):
            vid, bridge = usb_info(port)
            self.table.setItem(row, 0, QTableWidgetItem(port))
            self.table.setItem(row, 1, QTableWidgetItem(f"{bridge} ({vid})"))
            self.table.setItem(row, 2,
                               QTableWidgetItem(self.chips.get(port, "-")))

            note = QLineEdit(self.notes.get(port, ""))
            note.setPlaceholderText("예: 수신 A / 송신")
            note.editingFinished.connect(
                lambda p=port, w=note: self.notes.__setitem__(p, w.text()))
            self.table.setCellWidget(row, 3, note)

            btn = QPushButton("칩 확인")
            btn.clicked.connect(lambda _=False, p=port: self.probe(p))
            self.table.setCellWidget(row, 4, btn)

    def probe(self, port):
        if port in self.probes and self.probes[port].isRunning():
            return
        item_row = [r for r in range(self.table.rowCount())
                    if self.table.item(r, 0)
                    and self.table.item(r, 0).text() == port]
        if item_row:
            self.table.item(item_row[0], 2).setText("확인 중...")
        probe = ChipProbe(port)
        probe.done.connect(self.on_probe_done)
        self.probes[port] = probe
        probe.start()

    def on_probe_done(self, port, chip):
        self.chips[port] = chip
        for r in range(self.table.rowCount()):
            item = self.table.item(r, 0)
            if item and item.text() == port:
                cell = self.table.item(r, 2)
                cell.setText(chip)
                cell.setForeground(
                    QColor("green") if "ESP32" in chip else QColor("red"))


def main():
    app = QApplication(sys.argv)
    w = BoardMonitor()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
