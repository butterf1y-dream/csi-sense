#!/usr/bin/env python3
"""학습된 CSI 분류기를 ONNX로 내보내기 (하드웨어 없는 사용자용).

- 작은 모델(LogisticRegression)을 라벨 CSV로 학습
- public/model/csi_classifier.onnx  +  csi_classifier.json (특징/라벨 명세)
- 데모(public/demo)의 자바스크립트가 이 JSON을 읽어 같은 특징을 계산함

사용:
  .venv/bin/python host/export_onnx.py out/dataset/still_*.csv out/dataset/hand_*.csv
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# csi_ml.py와 반드시 동일한 특징 순서!
FEATURES = ["amp_mean", "amp_std", "amp_median",
            "diff_mean", "diff_std", "diff_max",
            "amp_p10", "amp_p90"]


def load(path):
    label = re.split(r"[_]", os.path.basename(path))[0].lower()
    rows = list(csv.reader(open(path)))
    feats = []
    prev = None
    for row in rows[1:]:
        d = row[-1].strip().strip('"').strip("[]")
        if not d:
            continue
        vals = np.array([int(x) for x in re.findall(r"-?\d+", d)], dtype=float)
        m = (vals.size // 2) * 2
        if m < 8:
            continue
        v = vals[:m].reshape(-1, 2)
        a = np.sqrt(v[:, 0] ** 2 + v[:, 1] ** 2)
        diff = np.abs(a - prev) if prev is not None and prev.shape == a.shape \
            else np.zeros_like(a)
        feats.append([a.mean(), a.std(), np.median(a),
                      diff.mean(), diff.std(), diff.max(),
                      np.percentile(a, 10), np.percentile(a, 90)])
        prev = a
    return np.array(feats), label


def main():
    ap = argparse.ArgumentParser(description="CSI 분류기 ONNX 내보내기")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--outdir", default="public/model")
    args = ap.parse_args()

    paths = []
    for pat in args.files:
        found = glob.glob(pat)
        paths.extend(found if found else [pat])
    paths = list(dict.fromkeys(paths))
    if len(paths) < 2:
        sys.exit("라벨 파일 2개 이상 필요")

    Xs, ys = [], []
    for p in paths:
        X, y = load(p)
        if len(X):
            Xs.append(X)
            ys.append(np.array([y] * len(X)))
            print(f"{os.path.basename(p)}: {len(X)} 프레임 ({y})")
    X = np.vstack(Xs)
    y = np.concatenate(ys)

    clf = make_pipeline(StandardScaler(),
                       LogisticRegression(max_iter=1000))
    clf.fit(X, y)
    acc = clf.score(X, y)
    print(f"학습 정확도: {acc*100:.1f}% (클래스: {', '.join(clf.classes_)})")

    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    onnx_model = convert_sklearn(clf, initial_types=[
        ("input", FloatTensorType([None, len(FEATURES)]))],
        options={"zipmap": False})
    os.makedirs(args.outdir, exist_ok=True)
    onnx_path = os.path.join(args.outdir, "csi_classifier.onnx")
    with open(onnx_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    meta = {
        "features": FEATURES,
        "classes": list(clf.classes_),
        "input": "CSI_DATA 한 줄의 data 배열 ([I,Q,I,Q...])",
        "output": "클래스별 확률",
    }
    # 브라우저에서 ONNX 런타임 없이 바로 계산할 수 있게 가중치도 내보낸다
    scaler = clf.named_steps["standardscaler"]
    lr = clf.named_steps["logisticregression"]
    weights = {
        **meta,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": lr.coef_.tolist(),
        "intercept": lr.intercept_.tolist(),
    }
    with open(os.path.join(args.outdir, "csi_classifier_weights.json"), "w") as f:
        json.dump(weights, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.outdir, "csi_classifier.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    size = os.path.getsize(onnx_path)
    print(f"저장: {onnx_path} ({size/1024:.0f} KB)")

    # onnxruntime으로 sklearn과 결과 일치 검증
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    proba_idx = out_names.index("probabilities") if "probabilities" in out_names else -1
    onnx_out = sess.run(None, {"input": X[:50].astype(np.float32)})[proba_idx]
    sk_out = clf.predict_proba(X[:50])
    diff = np.abs(onnx_out - sk_out).max()
    print(f"검증: sklearn vs onnx 최대 확률 차이 {diff:.2e}")


if __name__ == "__main__":
    main()
