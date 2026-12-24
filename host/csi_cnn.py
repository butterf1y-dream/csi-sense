#!/usr/bin/env python3
"""CSI 활동 분류용 1D CNN (PyTorch, CPU).

입력: 1초 윈도우(60프레임) x 서브캐리어 진폭 시계열.
서브캐리어를 채널처럼 쌓아 시간 방향으로 1D 합성곱을 적용한다.

사용:
  .venv/bin/python host/csi_cnn.py out/dataset/still_*.csv out/dataset/hand_*.csv --epochs 20
  .venv/bin/python host/csi_cnn.py out/dataset/still_*.csv out/dataset/hand_*.csv --predict out/dataset/새파일.csv
"""
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np

WIN = 60        # 1초 윈도우
HOP = 30        # 50% 겹침
MAX_SC = 128    # 서브캐리어 상한 (길면 자르고 짧으면 0패딩)


def load_windows(path):
    """(윈도우 배열, 라벨) 반환. 윈도우 shape = (서브캐리어, 시간)."""
    label = re.split(r"[_]", os.path.basename(path))[0].lower()
    amps = []
    for row in csv.reader(open(path)):
        if not row or row[0] != "CSI_DATA":
            continue
        d = row[-1].strip().strip('"').strip('[]')
        if not d:
            continue
        vals = np.array([int(x) for x in re.findall(r"-?\d+", d)],
                        dtype=float)
        m = (vals.size // 2) * 2
        if m < 8:
            continue
        v = vals[:m].reshape(-1, 2)
        amps.append(np.sqrt(v[:, 0] ** 2 + v[:, 1] ** 2))
    if len(amps) < WIN:
        return np.zeros((0, MAX_SC, WIN), dtype=np.float32), label
    m = int(np.median([a.shape[0] for a in amps]))
    A = np.stack([a[:m] if a.shape[0] >= m
                  else np.pad(a, (0, m - a.shape[0])) for a in amps])
    # 프레임별 정규화 (AGC 차이 제거)
    A = (A - A.mean(axis=1, keepdims=True)) / (A.std(axis=1, keepdims=True) + 1e-6)
    wins = []
    for i in range(0, len(A) - WIN, HOP):
        seg = A[i:i + WIN].T          # (서브캐리어, 시간)
        if seg.shape[0] > MAX_SC:
            seg = seg[:MAX_SC]
        elif seg.shape[0] < MAX_SC:
            seg = np.pad(seg, ((0, MAX_SC - seg.shape[0]), (0, 0)))
        wins.append(seg)
    return np.array(wins, dtype=np.float32), label


def build_model(n_sc, n_classes):
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv1d(n_sc, 32, kernel_size=5, padding=2),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.MaxPool1d(2),            # 60 -> 30
        nn.Conv1d(32, 64, kernel_size=5, padding=2),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.MaxPool1d(2),            # 30 -> 15
        nn.Conv1d(64, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),    # (B, 64, 1)
        nn.Flatten(),
        nn.Linear(64, n_classes),
    )


def main():
    ap = argparse.ArgumentParser(description="CSI 1D CNN")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--save", default="out/model/csi_cnn.pt")
    ap.add_argument("--predict", default=None)
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    paths = []
    for pat in args.files:
        found = glob.glob(pat)
        paths.extend(found if found else [pat])
    paths = list(dict.fromkeys(paths))

    Xs, ys, labels = [], [], sorted(
        {re.split(r"[_]", os.path.basename(p))[0].lower() for p in paths})
    lab2id = {l: i for i, l in enumerate(labels)}
    for p in paths:
        X, y = load_windows(p)
        if len(X) == 0:
            print(f"건너뜀: {p}")
            continue
        Xs.append(X)
        ys.extend([lab2id[y]] * len(X))
        print(f"{os.path.basename(p)}: {len(X)} 윈도우 ({y})")
    X = np.concatenate(Xs)
    y = np.array(ys)
    print(f"총 {len(X)} 윈도우, 클래스: {labels}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    model = build_model(MAX_SC, len(labels)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(X),
                                      torch.from_numpy(y)),
                        batch_size=args.batch, shuffle=True)

    model.train()
    for ep in range(args.epochs):
        tot, correct, n = 0.0, 0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
            correct += (out.argmax(1) == yb).sum().item()
            n += len(xb)
        print(f"epoch {ep+1}/{args.epochs}  loss {tot/n:.4f}  "
              f"acc {correct/n*100:.1f}%")

    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(), "labels": labels,
                "max_sc": MAX_SC, "win": WIN}, args.save)
    print(f"저장: {args.save}")

    if args.predict:
        Xp, _ = load_windows(args.predict)
        if len(Xp) == 0:
            sys.exit("예측할 윈도우 없음")
        model.eval()
        with torch.no_grad():
            proba = torch.softmax(
                model(torch.from_numpy(Xp).to(device)), dim=1).cpu().numpy()
        pred = proba.argmax(axis=1)
        print(f"\n=== {os.path.basename(args.predict)} ({len(Xp)} 윈도우) ===")
        for i, l in enumerate(labels):
            print(f"  {l:>6}: {(pred == i).mean()*100:5.1f}% "
                  f"(평균 확률 {proba[:, i].mean():.2f})")


if __name__ == "__main__":
    main()
