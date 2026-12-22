#!/usr/bin/env python3
"""CSI 프레임 분류 (still / hand / walk ...).

라벨은 파일명 접두사에서 가져옴: still_*.csv, hand_*.csv, walk_*.csv

사용:
  .venv/bin/python host/csi_ml.py data/csi/still_*.csv data/csi/hand_*.csv
  .venv/bin/python host/csi_ml.py --predict data/csi/new.csv data/csi/still_*.csv data/csi/hand_*.csv

검증은 파일 단위 그룹 CV(leave-one-file-out)라서 같은 파일의 프레임이
학습/평가에 섞이지 않음. 데이터가 적으면 결과가 낙관적일 수 있으니 주의.
"""
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load(path):
    """프레임별 특징 행렬 X, 라벨, 그룹(파일명) 반환."""
    label = re.split(r"[_]", os.path.basename(path))[0].lower()
    rows = list(csv.reader(open(path)))
    if rows and rows[0] and rows[0][0] == "CSI_DATA":
        n = len(rows[0])
        rows.insert(0, (["type"] + [f"c{i}" for i in range(1, n - 2)]
                        + ["data"]))

    feats = []
    prev = None
    for row in rows[1:]:
        d = row[-1].strip().strip('"').strip("[]")
        if not d:
            continue
        vals = np.array([int(x) for x in re.findall(r"-?\d+", d)],
                        dtype=float)
        m = (vals.size // 2) * 2
        if m < 8:
            continue
        v = vals[:m].reshape(-1, 2)
        a = np.sqrt(v[:, 0] ** 2 + v[:, 1] ** 2)
        if prev is not None and prev.shape == a.shape:
            diff = np.abs(a - prev)
        else:
            diff = np.zeros_like(a)
        feats.append([
            a.mean(), a.std(), np.median(a),
            diff.mean(), diff.std(), diff.max(),
            np.percentile(a, 10), np.percentile(a, 90),
        ])
        prev = a
    return np.array(feats), np.array([label] * len(feats))


def summarize(name, y_true, y_pred):
    print(f"\n=== {name} ===")
    print(classification_report(y_true, y_pred, zero_division=0))


def predict_file(clf, classes, path):
    """새 파일의 프레임별 예측 비율을 출력."""
    Xn, _ = load(path)
    proba = clf.predict_proba(Xn)
    print(f"\n=== {os.path.basename(path)} 예측 ({len(Xn)} 프레임) ===")
    for i, c in enumerate(classes):
        hit = (np.argmax(proba, axis=1) == i).mean() * 100
        print(f"  {c:>6}: {hit:5.1f}% (평균 확률 {proba[:, i].mean():.2f})")


def main():
    ap = argparse.ArgumentParser(description="CSI 프레임 분류")
    ap.add_argument("files", nargs="*", help="라벨 CSV들 (still_*.csv ...)")
    ap.add_argument("--predict", default=None,
                    help="이 파일의 프레임별 예측도 출력")
    ap.add_argument("--model", default="rf", choices=["rf", "lr"])
    ap.add_argument("--save", default=None, metavar="PATH",
                    help="학습된 모델 저장 (예: out/model.joblib)")
    ap.add_argument("--load", default=None, metavar="PATH",
                    help="저장된 모델 불러오기 (학습 생략, --predict와 함께)")
    ap.add_argument("--verbose", action="store_true",
                    help="폴드별 점수 + 학습 곡선 그래프(out/learning_curve.png)")
    args = ap.parse_args()

    paths = []
    for pat in args.files:
        found = glob.glob(pat)
        paths.extend(found if found else [pat])
    paths = list(dict.fromkeys(paths))

    # 저장된 모델만 불러와서 예측하는 모드 (학습 생략)
    if args.load:
        import joblib
        bundle = joblib.load(args.load)
        clf = bundle["model"]
        classes = bundle["classes"]
        print(f"모델 불러옴: {args.load} (클래스: {', '.join(map(str, classes))})")
        if args.predict:
            predict_file(clf, classes, args.predict)
        return

    if len(paths) < 2:
        sys.exit("라벨 파일이 2개 이상 필요 (예: still_*.csv hand_*.csv)")

    Xs, ys, gs = [], [], []
    for p in paths:
        X, y = load(p)
        if len(X) == 0:
            print(f"건너뜀 (프레임 없음): {p}")
            continue
        Xs.append(X)
        ys.append(y)
        # 1초(약 60프레임) 단위 그룹: 인접 프레임 누설 방지 + 두 클래스가
        # 항상 학습/평가 양쪽에 존재하게 함
        gs.extend([f"{os.path.basename(p)}:{i // 60}" for i in range(len(y))])
        print(f"{os.path.basename(p)}: {len(X)} 프레임, 라벨 {y[0]}")
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    g = np.array(gs)

    if len(set(g)) < 2:
        sys.exit("그룹(파일)이 2개 이상 필요")

    clf = (make_pipeline(StandardScaler(), RandomForestClassifier(
               n_estimators=200, random_state=0))
           if args.model == "rf" else
           make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)))

    n_groups = len(set(g))
    cv = GroupKFold(n_splits=min(n_groups, 5))
    pred = cross_val_predict(clf, X, y, groups=g, cv=cv)
    summarize(f"초 단위 그룹 CV ({args.model}, {n_groups} 그룹, "
              f"{len(paths)} 파일)", y, pred)

    if args.verbose:
        from sklearn.model_selection import cross_val_score, learning_curve
        scores = cross_val_score(clf, X, y, groups=g, cv=cv)
        print("폴드별 정확도:", ", ".join(f"{s*100:.1f}%" for s in scores))
        print(f"평균 {scores.mean()*100:.1f}% ± {scores.std()*100:.1f}%")

        sizes, train_sc, test_sc = learning_curve(
            clf, X, y, groups=g, cv=cv, train_sizes=np.linspace(0.1, 1.0, 6),
            scoring="accuracy")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        for _f in ("Noto Sans CJK KR", "NanumGothic", "Malgun Gothic"):
            if any(f.name == _f for f in font_manager.fontManager.ttflist):
                plt.rcParams["font.family"] = _f
                break
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(sizes, train_sc.mean(axis=1) * 100, "o-", label="학습")
        ax.plot(sizes, test_sc.mean(axis=1) * 100, "o-", label="검증(CV)")
        ax.fill_between(sizes,
                        (test_sc.mean(axis=1) - test_sc.std(axis=1)) * 100,
                        (test_sc.mean(axis=1) + test_sc.std(axis=1)) * 100,
                        alpha=0.2)
        ax.set_xlabel("학습 프레임 수")
        ax.set_ylabel("정확도 (%)")
        ax.set_title("학습 곡선")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        os.makedirs("out/plots", exist_ok=True)
        fig.savefig("out/plots/learning_curve.png", dpi=130)
        print("저장: out/plots/learning_curve.png")

    clf.fit(X, y)
    if args.save:
        import joblib
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        joblib.dump({"model": clf, "classes": list(clf.classes_)}, args.save)
        print(f"모델 저장: {args.save}  (클래스: {', '.join(map(str, clf.classes_))})")
    if args.predict:
        predict_file(clf, clf.classes_, args.predict)


if __name__ == "__main__":
    main()
