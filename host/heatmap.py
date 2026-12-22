#!/usr/bin/env python3
"""points.csv → AP별 RSSI 히트맵 + '가장 센 AP' 지도 (IDW 보간)

사용:
  .venv/bin/python host/heatmap.py data/points.csv -o out --step 0.5

결과:
  out/ap_<ID>.png   AP별 히트맵
  out/best_ap.png   각 위치에서 가장 센 AP 번호 지도
  out/summary.csv   AP별 통계
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import colors as mcolors
from matplotlib import font_manager

# 한국어 글꼴이 있으면 사용 (없으면 기본 폰트로 폴백)
for _f in ("Noto Sans CJK KR", "NanumGothic", "Malgun Gothic"):
    if any(f.name == _f for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _f
        break
plt.rcParams["axes.unicode_minus"] = False


def load(path):
    pts = defaultdict(list)
    meta = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            ap_id = int(row["ap_id"])
            pts[ap_id].append((float(row["x"]), float(row["y"]),
                               float(row["rssi_avg"])))
            meta.setdefault(ap_id, (row["bssid"], row["ssid"]))
    return pts, meta


def idw(points, xs, ys, power=2.0):
    """Inverse Distance Weighting 보간.

    points: (N, 3) x,y,value / xs, ys: 그리드 좌표(1D)
    """
    P = np.asarray(points, dtype=float)
    d2 = (P[:, 0][None, :] - xs[:, None]) ** 2 + \
         (P[:, 1][None, :] - ys[:, None]) ** 2
    d2[d2 < 1e-9] = 1e-9
    w = 1.0 / d2 ** power
    v = (w @ P[:, 2]) / w.sum(axis=1)
    return v


def main():
    ap = argparse.ArgumentParser(description="wifi_mapper 히트맵")
    ap.add_argument("points")
    ap.add_argument("-o", "--out", default="out/plots")
    ap.add_argument("--step", type=float, default=0.5, help="그리드 간격(m)")
    ap.add_argument("--power", type=float, default=2.0, help="IDW 거듭제곱")
    ap.add_argument("--only", type=int, default=None, help="특정 AP id만")
    ap.add_argument("--cmap", default="viridis")
    ap.add_argument("--html", action="store_true",
                    help="plotly 3D 인터랙티브 HTML(map_3d.html)도 생성")
    ap.add_argument("--ap-pos", default=None,
                    help="AP 위치 CSV (ap_id,x,y[,label]) — 앵커 마커 표시")
    args = ap.parse_args()

    pts, meta = load(args.points)
    if not pts:
        sys.exit("points.csv에 데이터가 없음")

    ids = [args.only] if args.only in pts else sorted(pts.keys())
    os.makedirs(args.out, exist_ok=True)

    xs_all = [p[0] for v in pts.values() for p in v]
    ys_all = [p[1] for v in pts.values() for p in v]
    xmin, xmax = min(xs_all) - 1.0, max(xs_all) + 1.0
    ymin, ymax = min(ys_all) - 1.0, max(ys_all) + 1.0
    gx = np.arange(xmin, xmax + args.step, args.step)
    gy = np.arange(ymin, ymax + args.step, args.step)
    GX, GY = np.meshgrid(gx, gy)
    shape = GX.shape
    grid = np.column_stack([GX.ravel(), GY.ravel()])

    interp = {}
    for ap_id in ids:
        P = np.asarray(pts[ap_id], dtype=float)
        interp[ap_id] = idw(P, grid[:, 0], grid[:, 1], args.power)
        interp[ap_id] = interp[ap_id].reshape(shape)

    # --- AP별 히트맵 ---
    for ap_id in ids:
        bssid, ssid = meta[ap_id]
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(interp[ap_id], origin="lower",
                       extent=[gx[0], gx[-1], gy[0], gy[-1]],
                       cmap=args.cmap, aspect="equal")
        P = np.asarray(pts[ap_id])
        ax.scatter(P[:, 0], P[:, 1], c="w", s=30, edgecolors="k", zorder=3)
        for x, y, v in P:
            ax.annotate(f"{v:.0f}", (x, y), fontsize=7,
                        ha="center", va="bottom")
        ax.set_title(f"AP {ap_id} — {ssid} ({bssid})")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        fig.colorbar(im, ax=ax, label="RSSI (dBm)")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"ap_{ap_id}.png"), dpi=150)
        plt.close(fig)

    # --- 가장 센 AP 지도 ---
    stack = np.stack([interp[i] for i in ids])      # (n_ap, H, W)
    best = np.argmax(stack, axis=0)                 # ids 인덱스
    cmap = plt.get_cmap("tab20")
    norm = mcolors.BoundaryNorm(np.arange(-0.5, len(ids) + 0.5, 1), cmap.N)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(best, origin="lower",
              extent=[gx[0], gx[-1], gy[0], gy[-1]],
              cmap=cmap, norm=norm, aspect="equal")
    handles = [mpatches.Patch(color=cmap(norm(i)),
                              label=f"{ids[i]} {meta[ids[i]][1]}")
               for i in range(len(ids))]
    ax.legend(handles=handles, loc="upper right", fontsize=8,
              title="AP 번호")
    ax.set_title("위치별 가장 센 AP")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "best_ap.png"), dpi=150)
    plt.close(fig)

    # --- 요약 ---
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ap_id", "bssid", "ssid", "points",
                    "mean_rssi", "max_rssi", "min_rssi"])
        for ap_id in ids:
            P = np.asarray(pts[ap_id])
            w.writerow([ap_id, meta[ap_id][0], meta[ap_id][1], len(P),
                        round(P[:, 2].mean(), 1),
                        int(P[:, 2].max()), int(P[:, 2].min())])

    print(f"저장 완료: {args.out}/")

    if args.html:
        render_html(ids, meta, pts, interp, gx, gy, args.out, args.ap_pos)


def render_html(ids, meta, pts, interp, gx, gy, out_dir, ap_pos_path=None):
    """plotly로 3D 인터랙티브 HTML을 만든다.

    AP별 3D 표면(높이=RSSI) + 측정 지점 마커 + 버튼으로 AP 전환.
    마지막 버튼은 '가장 센 AP' 지도.
    """
    import plotly.graph_objects as go

    anchors = {}
    if ap_pos_path:
        with open(ap_pos_path, newline="") as f:
            for row in csv.DictReader(f):
                anchors[int(row["ap_id"])] = (
                    float(row["x"]), float(row["y"]),
                    row.get("label", ""),
                )

    traces = []
    group = {}   # AP 인덱스 k -> 해당 AP에 속한 trace 인덱스들

    for k, ap_id in enumerate(ids):
        idxs = []
        bssid, ssid = meta[ap_id]

        surf = go.Surface(
            x=gx, y=gy, z=interp[ap_id],
            colorscale="Turbo",
            colorbar=dict(title="RSSI (dBm)") if k == 0 else None,
            showscale=(k == 0),
            name=f"AP {ap_id} {ssid}",
            visible=(k == 0),
            hovertemplate="x %{x:.1f} m, y %{y:.1f} m, RSSI %{z:.0f} dBm"
                          "<extra></extra>",
        )
        traces.append(surf)
        idxs.append(len(traces) - 1)

        P = np.asarray(pts[ap_id])
        sc = go.Scatter3d(
            x=P[:, 0], y=P[:, 1], z=P[:, 2],
            mode="markers",
            marker=dict(size=3, color=P[:, 2], colorscale="Turbo"),
            text=[f"{v:.0f} dBm" for v in P[:, 2]],
            name="측정 지점",
            visible=(k == 0),
            showlegend=False,
            hovertemplate="x %{x:.1f}, y %{y:.1f}, RSSI %{z:.0f} dBm"
                          "<extra></extra>",
        )
        traces.append(sc)
        idxs.append(len(traces) - 1)

        if ap_id in anchors:
            ax_, ay_, label = anchors[ap_id]
            zmax = float(np.nanmax(interp[ap_id]))
            anc = go.Scatter3d(
                x=[ax_], y=[ay_], z=[zmax],
                mode="markers+text",
                text=[label or f"AP {ap_id}"],
                textposition="top center",
                marker=dict(size=7, color="black", symbol="diamond"),
                name="AP 위치",
                visible=(k == 0),
                showlegend=False,
                hovertemplate=f"AP {ap_id} {ssid}<extra></extra>",
            )
            traces.append(anc)
            idxs.append(len(traces) - 1)

        group[k] = idxs

    # '가장 센 AP' 지도 (이산 색상 표면)
    stack = np.stack([interp[i] for i in ids])
    best = np.argmax(stack, axis=0)
    best_id = np.array(ids)[best].astype(float)
    n = len(ids)
    cmap = plt.get_cmap("tab20")
    colorscale = [
        [i / max(n - 1, 1),
         f"rgb({int(c[0] * 255)},{int(c[1] * 255)},{int(c[2] * 255)})"]
        for i, c in enumerate(cmap(np.linspace(0, 1, n)))
    ]
    best_surf = go.Surface(
        x=gx, y=gy, z=best_id,
        colorscale=colorscale,
        showscale=False,
        name="가장 센 AP",
        visible=False,
        hovertemplate="가장 센 AP: %{z}<extra></extra>",
    )
    traces.append(best_surf)
    best_idx = len(traces) - 1

    buttons = []
    for k, ap_id in enumerate(ids):
        vis = [False] * len(traces)
        for i in group[k]:
            vis[i] = True
        buttons.append(dict(
            label=f"AP {ap_id} — {meta[ap_id][1]}",
            method="update",
            args=[{"visible": vis},
                  {"title": f"AP {ap_id} — {meta[ap_id][1]} ({meta[ap_id][0]})"}],
        ))
    vis = [False] * len(traces)
    vis[best_idx] = True
    buttons.append(dict(label="가장 센 AP", method="update",
                        args=[{"visible": vis},
                              {"title": "위치별 가장 센 AP"}]))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=f"AP {ids[0]} — {meta[ids[0]][1]}",
        scene=dict(
            xaxis_title="x (m)", yaxis_title="y (m)",
            zaxis_title="RSSI (dBm)",
            aspectmode="data",
        ),
        updatemenus=[dict(
            active=0,
            buttons=buttons,
            x=0.01, y=1.12,
            xanchor="left", yanchor="top",
            direction="down",
        )],
        margin=dict(l=0, r=0, t=40, b=0),
    )
    html_path = os.path.join(out_dir, "map_3d.html")
    fig.write_html(html_path, include_plotlyjs="cdn")
    print(f"3D HTML 저장: {html_path}")


if __name__ == "__main__":
    main()

