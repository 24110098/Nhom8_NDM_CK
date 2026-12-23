"""Hoạt ảnh mượt cho các hình 3D (Plotly frames, dạng dict thuần).

Plotly KHÔNG tự nội suy chuyển động cho đồ thị 3D (transition chỉ áp dụng cho 2D),
nên ở đây tự sinh các khung trung gian với hàm làm mềm (easing) smoothstep:
điểm dời từ vị trí cũ sang vị trí mới, quả cầu lớn dần, tâm cụm trượt đi...

Mọi số liệu (toạ độ, nhãn cụm, láng giềng, điểm lõi) đều đến từ kết quả của src/
qua pipeline.py; file này chỉ nội suy để HIỂN THỊ.

Mỗi hàm trả về một figure dict có "frames", nút ▶ Phát / ⏸ Dừng / ⏮ Về đầu và
thanh trượt. Hàm add_orbit thêm nút 🔄 Xoay 360° cho bất kỳ hình 3D nào.
"""
import numpy as np

from figures3d import NOISE, QUERY, _fig, _l, _scene, _sphere, person_color

FRAME_MS = 55            # thời gian mỗi khung (ms) khi bấm Phát: ~18 khung/giây


# =================================================================== nền tảng
def ease(t):
    """smoothstep: chậm ở đầu và cuối, nhanh ở giữa -> chuyển động tự nhiên."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * t


def tweens(n):
    """n giá trị t đã làm mềm trong (0, 1]."""
    return [float(ease((i + 1) / n)) for i in range(n)]


def _anim_cfg(duration):
    return {"frame": {"duration": duration, "redraw": True}, "transition": {"duration": 0},
            "fromcurrent": True, "mode": "immediate"}


def _jump_cfg():
    return {"frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}, "mode": "immediate"}


def _compact(obj, sig=4):
    """Làm tròn mọi số thực về `sig` chữ số có nghĩa: dữ liệu gửi xuống trình duyệt nhỏ đi
    khoảng một nửa mà mắt không thấy khác."""
    if isinstance(obj, float):
        return float(f"{obj:.{sig}g}")
    if isinstance(obj, list):
        return [_compact(v, sig) for v in obj]
    if isinstance(obj, dict):
        return {k: _compact(v, sig) for k, v in obj.items()}
    return obj


def _finish(fig, frames, key_labels, duration=FRAME_MS, slider_prefix="Bước: "):
    """Gắn frames, nút điều khiển và thanh trượt vào figure."""
    names = [f["name"] for f in frames]
    fig["data"] = _compact(fig["data"])
    fig["frames"] = [{**f, "data": _compact(f["data"])} if "data" in f else f for f in frames]
    buttons = [
        {"label": "▶ Phát", "method": "animate", "args": [names, _anim_cfg(duration)]},
        {"label": "⏸ Dừng", "method": "animate",
         "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate",
                           "transition": {"duration": 0}}]},
        {"label": "⏮ Về đầu", "method": "animate", "args": [[names[0]], _jump_cfg()]},
    ]
    fig["layout"]["updatemenus"] = [{"type": "buttons", "direction": "left", "x": 0.0, "y": 0.0,
                                     "xanchor": "left", "yanchor": "top", "pad": {"t": 8, "r": 8},
                                     "showactive": False, "buttons": buttons}]
    steps = [{"label": key_labels.get(n, ""), "method": "animate", "args": [[n], _jump_cfg()]} for n in names]
    fig["layout"]["sliders"] = [{"active": 0, "x": 0.33, "len": 0.67, "y": 0.0, "yanchor": "top",
                                 "pad": {"t": 8}, "ticklen": 0, "minorticklen": 0,
                                 "currentvalue": {"prefix": slider_prefix, "font": {"size": 12}},
                                 "transition": {"duration": 0}, "steps": steps}]
    m = fig["layout"].setdefault("margin", {})
    m["b"] = max(m.get("b", 0), 70)
    return fig


def _scenes(fig):
    return [k for k in fig["layout"] if k.startswith("scene")] or (
        ["scene"] if any(t.get("type") in ("scatter3d", "surface", "mesh3d", "cone") for t in fig["data"]) else [])


def add_orbit(fig, n=90, duration=40):
    """Nút 🔄 Xoay 360°: các khung chỉ đổi góc camera quanh trục z (dữ liệu giữ nguyên)."""
    scenes = _scenes(fig)
    if not scenes:
        return fig
    eyes = {}
    for s in scenes:
        e = fig["layout"].get(s, {}).get("camera", {}).get("eye", {"x": 1.5, "y": 1.5, "z": 1.0})
        eyes[s] = (float(np.hypot(e["x"], e["y"])) or 2.0, float(np.arctan2(e["y"], e["x"])), float(e["z"]))
    frames = []
    for i in range(n + 1):
        lay = {}
        for s, (r, a0, z) in eyes.items():
            a = a0 + 2 * np.pi * i / n
            lay[s] = {"camera": {"eye": {"x": float(r * np.cos(a)), "y": float(r * np.sin(a)), "z": z}}}
        frames.append({"name": f"__orbit{i}", "layout": lay})
    fig.setdefault("frames", [])
    fig["frames"] = [f for f in fig["frames"] if not f["name"].startswith("__orbit")] + frames
    btn = {"label": "🔄 Xoay 360°", "method": "animate", "args": [[f["name"] for f in frames], _anim_cfg(duration)]}
    menus = fig["layout"].setdefault("updatemenus", [])
    if menus and menus[0].get("type") == "buttons":
        if not any(b["label"].startswith("🔄") for b in menus[0]["buttons"]):
            menus[0]["buttons"].append(btn)
    else:
        menus.append({"type": "buttons", "direction": "left", "x": 0.0, "y": 1.0, "xanchor": "left",
                      "yanchor": "top", "showactive": False, "pad": {"t": 4}, "buttons": [btn]})
    return fig


def _ranges(*arrays, pad=0.08):
    A = np.vstack([np.asarray(a, float).reshape(-1, 3) for a in arrays])
    lo, hi = A.min(axis=0), A.max(axis=0)
    p = (hi - lo) * pad + 1e-9
    return [[float(lo[i] - p[i]), float(hi[i] + p[i])] for i in range(3)]


def _fixed_scene(rng, titles, eye=(1.5, 1.5, 1.0)):
    sc = _scene(*titles, aspect="cube", eye=eye)
    for ax, r in zip(("xaxis", "yaxis", "zaxis"), rng):
        sc[ax] = {**sc[ax], "range": r, "autorange": False}
    return sc


def _pts(Z, color, name, size=4, opacity=0.85, symbol="circle", text=None, showlegend=True, legendgroup=None):
    Z = np.asarray(Z, float).reshape(-1, 3)
    tr = {"type": "scatter3d", "mode": "markers", "x": _l(Z[:, 0]), "y": _l(Z[:, 1]), "z": _l(Z[:, 2]),
          "name": name, "showlegend": showlegend,
          "marker": {"size": size, "color": color, "opacity": opacity, "symbol": symbol}}
    if text is not None:
        tr["text"] = list(text)
        tr["hoverinfo"] = "text"
    if legendgroup:
        tr["legendgroup"] = legendgroup
    return tr


def _segments(pairs, color="#333333", width=3, name="đoạn nối"):
    """Nhiều đoạn thẳng trong MỘT trace (ngăn cách bằng None)."""
    x, y, z = [], [], []
    for a, b in pairs:
        x += [float(a[0]), float(b[0]), None]
        y += [float(a[1]), float(b[1]), None]
        z += [float(a[2]), float(b[2]), None]
    return {"type": "scatter3d", "mode": "lines", "x": x, "y": y, "z": z, "connectgaps": False,
            "line": {"color": color, "width": width}, "name": name, "showlegend": False, "hoverinfo": "skip"}


# =================================================================== PCA từng bước
PCA_KEYS = ["1. Dữ liệu gốc", "2. Trừ trung bình μ", "3. Mọc các trục chính",
            "4. Chiếu xuống mặt phẳng PC1–PC2", "5. Chiếu xuống trục PC1"]


def pca_steps(toy, hold=10, n_tween=18):
    """Năm bước PCA nối nhau bằng chuyển động mượt trên đám mây điểm thật (3 pixel)."""
    y = toy["y"]
    people = np.unique(y)
    comps, std = toy["components"], toy["std"]
    axis_vec = [comps[i] * std[i] * 2.0 for i in range(3)]
    u, v = comps[0] * std[0] * 2.2, comps[1] * std[1] * 2.2
    corners = np.array([-u - v, u - v, u + v, -u + v])
    states = [
        dict(P=toy["X"], o=toy["mean"], s=0.0, plane=0.0, mu=1.0),
        dict(P=toy["Xc"], o=np.zeros(3), s=0.0, plane=0.0, mu=0.6),
        dict(P=toy["Xc"], o=np.zeros(3), s=1.0, plane=0.0, mu=0.0),
        dict(P=toy["plane"], o=np.zeros(3), s=1.0, plane=0.22, mu=0.0),
        dict(P=toy["line"], o=np.zeros(3), s=1.0, plane=0.0, mu=0.0),
    ]
    axis_cols = ["#e15759", "#59a14f", "#4e79a7"]

    def traces(st):
        st = {**st, "s": float(st["s"]), "plane": float(st["plane"]), "mu": float(st["mu"])}
        out = [_pts(st["P"][y == c], person_color(int(c)), f"Người {int(c) + 1}", size=4.5) for c in people]
        for i in range(3):
            tip = st["o"] + axis_vec[i] * st["s"]
            out.append({"type": "scatter3d", "mode": "lines+markers",
                        "x": [float(st["o"][0]), float(tip[0])], "y": [float(st["o"][1]), float(tip[1])],
                        "z": [float(st["o"][2]), float(tip[2])], "line": {"color": axis_cols[i], "width": 9},
                        "marker": {"size": [0, 7 if st["s"] > 0.05 else 0], "color": axis_cols[i], "symbol": "diamond"},
                        "name": f"PC{i + 1} ({toy['ratio'][i] * 100:.0f}%)"})
        out.append({"type": "mesh3d", "x": _l(corners[:, 0]), "y": _l(corners[:, 1]), "z": _l(corners[:, 2]),
                    "i": [0, 0], "j": [1, 2], "k": [2, 3], "color": "#e15759", "opacity": st["plane"],
                    "name": "mặt phẳng PC1–PC2", "hoverinfo": "skip", "showlegend": False})
        out.append(_pts(st["o"][None], "#000000", "μ (trung bình)", size=10, symbol="x", opacity=max(st["mu"], 0.001)))
        return out

    frames, keys = [], {}

    def add(st, title, key=None):
        name = f"f{len(frames)}"
        frames.append({"name": name, "data": traces(st), "layout": {"title": {"text": title}}})
        if key:
            keys[name] = key

    for k, st in enumerate(states):
        if k > 0:
            prev = states[k - 1]
            for t in tweens(n_tween):
                add({key: lerp(prev[key], st[key], t) if key != "P" else lerp(prev["P"], st["P"], t)
                     for key in st}, PCA_KEYS[k])
        for h in range(hold):
            add(st, PCA_KEYS[k], PCA_KEYS[k].split(".")[0] if h == 0 else None)
    tips = [toy["mean"] + a for a in axis_vec] + [a for a in axis_vec] + [-a for a in axis_vec]
    rng = _ranges(toy["X"], toy["Xc"], np.array(tips), pad=0.04)
    names = ["mắt trái", "mắt phải", "miệng"]
    fig = _fig(traces(states[0]), title=PCA_KEYS[0], height=600,
               scene=_fixed_scene(rng, [f"pixel {n}" for n in names]))
    return _finish(fig, frames, keys)


# =================================================================== PCA -> LDA
def pca_to_lda(res, hold=12, n_tween=36):
    """Cùng các ảnh, biến hình liên tục từ toạ độ PCA sang toạ độ LDA (đã chuẩn hoá thang đo)."""
    y = res["y"]
    people = np.unique(y)

    def norm(Z):
        Z = np.asarray(Z, float) - np.mean(Z, axis=0)
        return Z / Z.std()

    A, B = norm(res["PCA"]), norm(res["LDA"])
    frames, keys = [], {}

    def add(Z, t, key=None):
        name = f"f{len(frames)}"
        ratio = res["PCA_ratio"] + (res["LDA_ratio"] - res["PCA_ratio"]) * t
        frames.append({"name": name, "layout": {"title": {"text": f"{'PCA' if t < 0.5 else 'LDA'}  ·  "
                                                                  f"PCA {100 * (1 - t):.0f}% → LDA {100 * t:.0f}%"}},
                       "data": [_pts(Z[y == c], person_color(int(c)), f"Người {int(c) + 1}", size=5) for c in people]})
        if key:
            keys[name] = key
        _ = ratio

    for h in range(hold):
        add(A, 0.0, "PCA" if h == 0 else None)
    for t in tweens(n_tween):
        add(lerp(A, B, t), t)
    for h in range(hold):
        add(B, 1.0, "LDA" if h == 0 else None)
    fig = _fig([_pts(A[y == c], person_color(int(c)), f"Người {int(c) + 1}", size=5) for c in people],
               title="PCA", height=580, scene=_fixed_scene(_ranges(A, B), ["trục 1", "trục 2", "trục 3"]))
    return _finish(fig, frames, keys, duration=60)


# =================================================================== k-NN
def knn_grow(res, n_tween=40, hold=14):
    """Quả cầu quanh ảnh truy vấn lớn dần; điểm nào bị chạm thì sáng lên, k láng giềng được nối."""
    G, y, q = np.asarray(res["G"], float), np.asarray(res["y"]), np.asarray(res["q"], float)
    nb, dk = list(res["neighbors"]), np.asarray(res["distances"], float)
    R = float(dk[-1]) * 1.02
    d_all = np.linalg.norm(G - q, axis=1)
    people = np.unique(y)
    static = [_pts(G[y == c], person_color(int(c)), f"Người {int(c) + 1}", size=4, opacity=0.45) for c in people]
    base = len(static)

    def dyn(r):
        hit = np.flatnonzero(d_all <= r)
        found = [j for j in nb if d_all[j] <= r]
        return [
            _sphere(q, max(r, 1e-6), QUERY, opacity=0.13, n=22, name="quả cầu bán kính r"),
            _pts(G[hit] if len(hit) else np.empty((0, 3)), "#000000", "đã chạm", size=8, symbol="circle-open",
                 showlegend=False),
            _segments([(q, G[j]) for j in found], color=QUERY, width=5),
            _pts(q[None], QUERY, "ảnh truy vấn", size=10, symbol="diamond"),
        ]

    frames, keys = [], {}
    for i, t in enumerate([0.0] + tweens(n_tween) + [1.0] * hold):
        r = R * t
        name = f"f{len(frames)}"
        n_found = int(np.sum(d_all[nb] <= r))
        frames.append({"name": name, "data": dyn(r), "traces": list(range(base, base + 4)),
                       "layout": {"title": {"text": f"r = {r:.2f}: đã gặp {n_found}/{len(nb)} láng giềng"}}})
        if i == 0 or (i == n_tween and True):
            keys[name] = "r = 0" if i == 0 else f"r = d_k"
    fig = _fig(static + dyn(0.0), title="r = 0", height=580,
               scene=_fixed_scene(_ranges(G, q[None] + R, q[None] - R), ["PC1", "PC2", "PC3"]))
    return _finish(fig, frames, keys, slider_prefix="")


# =================================================================== K-Means
def kmeans_smooth(X, history, hold=6, n_move=12):
    """Mỗi vòng: (1) GÁN - các tia nối điểm tới tâm gần nhất, đổi màu; (2) DỜI TÂM - tâm trượt mượt
    tới trung bình các điểm của nó, các tia kéo theo."""
    X = np.asarray(X, float)

    def traces(labels, centers):
        cols = [person_color(int(c)) for c in labels]
        return [
            _segments([(X[i], centers[labels[i]]) for i in range(len(X))], color="rgba(80,80,80,0.35)", width=2),
            {**_pts(X, cols, "điểm (màu = cụm)", size=4.5), "text": [f"cụm {c}" for c in labels], "hoverinfo": "text"},
            {**_pts(centers, [person_color(k) for k in range(len(centers))], "tâm cụm", size=11, symbol="x"),
             "marker": {"size": 11, "symbol": "x", "color": [person_color(k) for k in range(len(centers))],
                        "line": {"color": "#000000", "width": 2}}},
        ]

    frames, keys = [], {}

    def add(labels, centers, title, key=None):
        name = f"f{len(frames)}"
        frames.append({"name": name, "data": traces(labels, centers), "layout": {"title": {"text": title}}})
        if key:
            keys[name] = key

    for t, h in enumerate(history):
        L, C = h["labels"], h["centers"]
        lab = "khởi tạo k-means++ rồi gán" if t == 0 else "gán lại theo tâm mới"
        for i in range(hold):
            add(L, C, f"Vòng {t}: {lab} · J = {h['inertia']:.2f}", f"vòng {t}" if i == 0 else None)
        if t + 1 < len(history):
            C2 = history[t + 1]["centers"]
            for s in tweens(n_move):
                add(L, lerp(C, C2, s), f"Vòng {t + 1}: dời tâm về trung bình cụm")
    add(history[-1]["labels"], history[-1]["centers"], f"Hội tụ sau {len(history) - 1} vòng · J = {history[-1]['inertia']:.2f}",
        "hội tụ")
    all_c = np.vstack([h["centers"] for h in history])
    fig = _fig(traces(history[0]["labels"], history[0]["centers"]), title="Vòng 0", height=600,
               scene=_fixed_scene(_ranges(X, all_c), ["PC1", "PC2", "PC3"]))
    return _finish(fig, frames, keys, duration=60, slider_prefix="")


# =================================================================== phân cấp Ward
def ward_merge(X, merges, n_clusters, hold=3):
    """Hoạt ảnh phân cấp gộp Ward: mỗi khung là MỘT lần gộp thật của src.clustering.Agglomerative.
    Hai cụm được gộp sáng lên, một đoạn nối tâm hai cụm, rồi đổi chung màu. Dừng khi còn n_clusters cụm."""
    X = np.asarray(X, float)
    n = len(X)
    M = np.asarray(merges)
    members = {i: [i] for i in range(n)}
    segs = []
    frames, keys = [], {}

    def colors():
        col = np.empty(n, dtype=object)
        for rank, (_, pts) in enumerate(sorted(members.items(), key=lambda kv: min(kv[1]))):
            col[pts] = person_color(rank)
        return list(col)

    def traces(hi=()):
        tr = [_segments(segs, color="rgba(60,60,60,0.45)", width=3)] if segs else [_segments([(X[0], X[0])])]
        tr.append(_pts(X, colors(), "điểm (màu = cụm)", size=4.5))
        hl = list(hi) if len(hi) else [0]
        tr.append({**_pts(X[hl], "#e8112d", "hai cụm đang gộp", size=8, opacity=0.9 if len(hi) else 0.0)})
        return tr

    def add(title, hi=(), key=None):
        name = f"f{len(frames)}"
        frames.append({"name": name, "data": traces(hi), "layout": {"title": {"text": title}}})
        if key:
            keys[name] = key

    for h in range(hold):
        add(f"Bắt đầu: {n} cụm (mỗi điểm một cụm)", key="bắt đầu" if h == 0 else None)
    for s, (a, b, d, size) in enumerate(M[: n - n_clusters]):
        A, B = members[int(a)], members[int(b)]
        k = n - s - 1
        title = f"Gộp lần {s + 1}: hai cụm ({len(A)} + {len(B)} điểm), khoảng cách Ward {d:.3g} → còn {k} cụm"
        add(title, hi=A + B, key=f"{k} cụm" if k % 5 == 0 or k <= n_clusters else None)
        segs.append((X[A].mean(axis=0), X[B].mean(axis=0)))
        members.pop(int(a)), members.pop(int(b))
        members[n + s] = A + B
        add(title, hi=A + B)
    for _ in range(hold):
        add(f"Dừng: còn {n_clusters} cụm", key="kết quả" if _ == 0 else None)
    fig = _fig(frames[0]["data"], title=frames[0]["layout"]["title"]["text"], height=600,
               scene=_fixed_scene(_ranges(X), ["PC1", "PC2", "PC3"]))
    return _finish(fig, frames, keys, duration=90, slider_prefix="")


# =================================================================== DBSCAN
def dbscan_order(X, core, eps):
    """Thứ tự lan cụm để TRÌNH CHIẾU: duyệt theo chiều rộng từ từng điểm lõi chưa thăm.

    Nhãn cụm và điểm lõi lấy từ kết quả DBSCAN của src; hàm này chỉ dựng lại thứ tự thăm
    để làm hoạt ảnh (một điểm lõi "phát" quả cầu eps, các điểm trong quả cầu được nhận vào cụm).
    """
    X = np.asarray(X, float)
    N = len(X)
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    nb = [np.flatnonzero(D[i] <= eps) for i in range(N)]
    seen = np.zeros(N, bool)
    events = []
    for i in range(N):
        if core[i] and not seen[i]:
            seen[i] = True
            queue = [i]
            events.append(("seed", i, [i]))
            while queue:
                p = queue.pop(0)
                new = [int(q) for q in nb[p] if not seen[q]]
                for q in new:
                    seen[q] = True
                    if core[q]:
                        queue.append(q)
                events.append(("expand", p, new))
    return events


def dbscan_expand(X, labels, core, eps, n_move=2):
    """Hoạt ảnh lan cụm: quả cầu eps trượt từ điểm lõi này sang điểm lõi kế tiếp, nuốt dần các điểm."""
    X = np.asarray(X, float)
    labels, core = np.asarray(labels), np.asarray(core, bool)
    events = dbscan_order(X, core, eps)
    revealed = np.zeros(len(X), bool)

    def dyn(center, done=False, cid=None):
        r = np.flatnonzero(revealed)
        u = np.flatnonzero(~revealed)
        cols = [person_color(int(labels[i])) if labels[i] >= 0 else NOISE for i in r]
        syms = ["circle" if core[i] else "circle-open" for i in r]
        rest = X[u] if not done else np.empty((0, 3))
        noise = X[u] if done else np.empty((0, 3))
        return [
            {**_pts(X[r] if len(r) else np.empty((0, 3)), cols, "đã vào cụm (đặc = lõi, rỗng = biên)", size=6),
             "marker": {"size": 6, "color": cols, "symbol": syms}},
            _pts(rest, "#c7c7c7", "chưa thăm", size=3.5, opacity=0.5),
            _pts(noise, NOISE, "nhiễu", size=5, symbol="x"),
            _sphere(center, eps, "#000000", opacity=0.10 if not done else 0.0, n=18, name="quả cầu eps"),
            _pts(np.asarray(center)[None], QUERY, "điểm lõi đang lan", size=9 if not done else 0.1, symbol="diamond"),
        ]

    frames, keys = [], {}
    cur = X[events[0][1]] if events else X.mean(axis=0)
    start = cur.copy()
    cl = 0
    for kind, p, new in events:
        target = X[p]
        for s in tweens(n_move):
            frames.append({"name": f"f{len(frames)}", "data": dyn(lerp(cur, target, s)),
                           "layout": {"title": {"text": f"Cụm {cl}: quả cầu eps tới điểm lõi {p}"}}})
        cur = target
        if kind == "seed":
            cl = int(labels[p]) if labels[p] >= 0 else cl
            keys[f"f{len(frames)}"] = f"cụm {cl}"
        revealed[new] = True
        frames.append({"name": f"f{len(frames)}", "data": dyn(cur),
                       "layout": {"title": {"text": f"Cụm {cl}: nhận thêm {len(new)} điểm "
                                                     f"({int(revealed.sum())}/{len(X)})"}}})
    n_noise = int((~revealed).sum())
    for i in range(10):
        frames.append({"name": f"f{len(frames)}", "data": dyn(cur, done=True),
                       "layout": {"title": {"text": f"Xong: {len(set(labels[labels >= 0]))} cụm, {n_noise} điểm nhiễu"}}})
    keys[frames[-10]["name"]] = "xong"
    revealed[:] = False
    fig = _fig(dyn(start), title="Bắt đầu: chọn một điểm lõi chưa thăm", height=600,
               scene=_fixed_scene(_ranges(X, X + eps, X - eps), ["PC1", "PC2", "PC3"]))
    return _finish(fig, frames, keys, duration=70, slider_prefix="")


# =================================================================== trang trích đặc trưng
def equalize_morph(before, after, step=2, n_tween=26, hold=10):
    """Bề mặt cường độ biến hình mượt từ trước sang sau cân bằng histogram."""
    A = np.asarray(before, float)[::step, ::step][::-1]
    B = np.asarray(after, float)[::step, ::step][::-1]

    def surf(Z):
        return {"type": "surface", "z": _l(np.round(Z, 1)), "colorscale": "Gray", "cmin": 0, "cmax": 255,
                "colorbar": {"title": {"text": "mức xám"}, "len": 0.7}}

    frames, keys = [], {}
    seq = [0.0] * hold + tweens(n_tween) + [1.0] * hold
    for i, t in enumerate(seq):
        frames.append({"name": f"f{i}", "data": [surf(lerp(A, B, t))],
                       "layout": {"title": {"text": f"Cân bằng histogram: {t * 100:.0f}%"}}})
    keys["f0"], keys[f"f{len(seq) - 1}"] = "trước", "sau"
    sc = _scene("cột", "hàng", "mức xám", aspect="manual", aspectratio={"x": 0.82, "y": 1, "z": 0.5},
                eye=(1.3, -1.6, 1.1))
    sc["zaxis"] = {**sc["zaxis"], "range": [0, 255], "autorange": False}
    fig = _fig([surf(A)], title="Trước cân bằng", height=500, scene=sc)
    return _finish(fig, frames, keys, slider_prefix="")


def lbp_scan(img, codes, step=6):
    """Cửa sổ 3x3 quét ảnh theo từng dải hàng; ảnh mã LBP được tô dần tương ứng (2D)."""
    img = np.asarray(img, float)
    codes = np.asarray(codes, float)
    h, w = codes.shape
    rows = list(range(0, h, step)) + [h]

    def rect(r0, r1, dx=0.0):
        x0, x1 = -0.5 + dx, w + 1.5 + dx
        return {"type": "scatter", "mode": "lines", "x": [x0, x1, x1, x0, x0],
                "y": [r0 - 0.5, r0 - 0.5, r1 + 1.5, r1 + 1.5, r0 - 0.5],
                "line": {"color": QUERY, "width": 2}, "hoverinfo": "skip", "showlegend": False}

    def code_heat(r):
        Z = np.full_like(codes, np.nan)
        Z[:r] = codes[:r]
        return {"type": "heatmap", "z": [[None if np.isnan(v) else int(v) for v in row] for row in Z],
                "colorscale": "Viridis", "zmin": 0, "zmax": 58, "xaxis": "x2", "yaxis": "y2",
                "colorbar": {"title": {"text": "nhãn uniform"}, "len": 0.8}, "showscale": True}

    data = [{"type": "heatmap", "z": _l(img), "colorscale": "Gray", "showscale": False, "xaxis": "x", "yaxis": "y",
             "hovertemplate": "hàng %{y}, cột %{x}: %{z}<extra></extra>"},
            {**rect(0, step), "xaxis": "x", "yaxis": "y"}, code_heat(0), {**rect(0, step, -1), "xaxis": "x2", "yaxis": "y2"}]
    frames, keys = [], {}
    for i, r in enumerate(rows):
        r0, r1 = max(r - step, 0), r
        frames.append({"name": f"f{i}", "traces": [1, 2, 3],
                       "data": [{**rect(r0, r1), "xaxis": "x", "yaxis": "y"}, code_heat(r),
                                {**rect(r0, r1, -1), "xaxis": "x2", "yaxis": "y2"}],
                       "layout": {"title": {"text": f"Đang tính mã LBP cho hàng {r0}–{r1}"}}})
    keys["f0"], keys[f"f{len(rows) - 1}"] = "bắt đầu", "xong"
    ax = {"showgrid": False, "zeroline": False, "showticklabels": False}
    fig = _fig(data, title="Quét cửa sổ 3×3", height=430,
               xaxis={**ax, "domain": [0, 0.46]}, yaxis={**ax, "autorange": "reversed", "scaleanchor": "x"},
               xaxis2={**ax, "domain": [0.52, 0.98]}, yaxis2={**ax, "autorange": "reversed", "scaleanchor": "x2"})
    fig["layout"]["margin"] = {"l": 10, "r": 10, "t": 40, "b": 10}
    return _finish(fig, frames, keys, duration=70, slider_prefix="")


def lbp_hist_build(hists, grid, hold=10):
    """Vector đặc trưng LBP được dựng dần: mỗi khung thêm histogram của một ô lưới."""
    H = np.asarray(hists, float)
    n_cells, n_bins = H.shape

    def surf(k):
        Z = [[float(v) for v in H[c]] if c < k else [None] * n_bins for c in range(n_cells)]
        return {"type": "surface", "z": Z, "x": list(range(n_bins)), "y": list(range(n_cells)),
                "colorscale": "Viridis", "cmin": 0, "cmax": float(H.max()),
                "colorbar": {"title": {"text": "tần suất"}, "len": 0.7}}

    frames, keys = [], {}
    seq = list(range(1, n_cells + 1)) + [n_cells] * hold
    for i, k in enumerate(seq):
        r, c = divmod(min(k, n_cells) - 1, grid[1])
        frames.append({"name": f"f{i}", "data": [surf(k)],
                       "layout": {"title": {"text": f"Đã nối {k}/{n_cells} histogram (ô hàng {r}, cột {c}) "
                                                     f"→ {k * n_bins} chiều"}}})
    keys["f0"], keys[f"f{n_cells - 1}"] = "ô 0", "đủ vector"
    sc = _scene("bin uniform", "ô lưới", "tần suất", aspect="manual", aspectratio={"x": 1.3, "y": 1, "z": 0.55},
                eye=(1.5, -1.5, 0.9))
    sc["yaxis"] = {**sc["yaxis"], "range": [0, n_cells - 1], "autorange": False}
    sc["zaxis"] = {**sc["zaxis"], "range": [0, float(H.max()) * 1.05], "autorange": False}
    fig = _fig([surf(1)], title="Dựng vector đặc trưng LBP", height=500, scene=sc)
    return _finish(fig, frames, keys, duration=80, slider_prefix="")


def pca_reconstruct(mean, recons, x, shape, step=3, n_tween=6, hold=4):
    """Bề mặt khuôn mặt biến hình từ mặt trung bình μ thành ảnh tái tạo với k tăng dần."""
    ks = sorted(recons)
    imgs = [np.asarray(mean, float).reshape(shape)] + [np.asarray(recons[k], float) for k in ks]
    labels = ["μ"] + [f"k={k}" for k in ks]
    x = np.asarray(x, float).reshape(shape)
    mses = [float(np.mean((im - x) ** 2)) for im in imgs]
    sub = [im[::step, ::step][::-1] for im in imgs]

    def surf(Z):
        return {"type": "surface", "z": _l(np.round(Z, 3)), "colorscale": "Gray", "cmin": 0, "cmax": 1,
                "colorbar": {"title": {"text": "cường độ"}, "len": 0.7}}

    frames, keys = [], {}
    for j in range(len(sub)):
        if j > 0:
            for t in tweens(n_tween):
                frames.append({"name": f"f{len(frames)}", "data": [surf(lerp(sub[j - 1], sub[j], t))],
                               "layout": {"title": {"text": f"{labels[j - 1]} → {labels[j]}"}}})
        for h in range(hold):
            if h == 0:
                keys[f"f{len(frames)}"] = labels[j]
            frames.append({"name": f"f{len(frames)}", "data": [surf(sub[j])],
                           "layout": {"title": {"text": f"x̂ = μ + Σ z<sub>i</sub>u<sub>i</sub>, {labels[j]}: "
                                                         f"MSE = {mses[j]:.4f}"}}})
    sc = _scene("cột", "hàng", "cường độ", aspect="manual", aspectratio={"x": 0.82, "y": 1, "z": 0.45},
                eye=(1.2, -1.7, 1.2))
    sc["zaxis"] = {**sc["zaxis"], "range": [0, 1], "autorange": False}
    fig = _fig([surf(sub[0])], title="Mặt trung bình μ", height=500, scene=sc)
    return _finish(fig, frames, keys, duration=60, slider_prefix="")


def face_journey(G3, y, q3, coeff_names, neighbors=None, prefix="PC", n_tween=20, hold=8, query_name="Bạn"):
    """Khuôn mặt "bay" vào không gian đặc trưng theo đúng phép chiếu: xuất phát từ μ (gốc),
    đi z1 đơn vị theo trục 1, rồi z2 theo trục 2, rồi z3 theo trục 3; sau đó nối tới các láng giềng."""
    G3, y, q3 = np.asarray(G3, float), np.asarray(y), np.asarray(q3, float)
    people = np.unique(y)
    static = [_pts(G3[y == c], person_color(int(c)), f"Người {int(c) + 1}", size=3.5, opacity=0.5) for c in people]
    base = len(static)
    way = [np.zeros(3), np.array([q3[0], 0, 0]), np.array([q3[0], q3[1], 0]), q3]
    cols = ["#e15759", "#59a14f", "#4e79a7"]

    def dyn(pos, seg_done, partial, n_nb):
        out = []
        for s in range(3):
            if s < seg_done:
                a, b = way[s], way[s + 1]
            elif s == seg_done:
                a, b = way[s], partial
            else:
                a = b = way[s]
            out.append({"type": "scatter3d", "mode": "lines", "x": [float(a[0]), float(b[0])],
                        "y": [float(a[1]), float(b[1])], "z": [float(a[2]), float(b[2])],
                        "line": {"color": cols[s], "width": 8}, "name": f"z{s + 1}·{prefix}{s + 1}"})
        nbs = [] if neighbors is None else [(q3, G3[j]) for j in list(neighbors)[:n_nb] if j < len(G3)]
        out.append(_segments(nbs, color=QUERY, width=4))
        out.append(_pts(np.zeros((1, 3)), "#000000", "μ (gốc)", size=7, symbol="x"))
        out.append({**_pts(pos[None], QUERY, query_name, size=11, symbol="diamond"), "mode": "markers+text",
                    "text": [query_name], "textposition": "top center"})
        return out

    frames, keys = [], {}

    def add(d, title, key=None):
        name = f"f{len(frames)}"
        frames.append({"name": name, "data": d, "traces": list(range(base, base + 6)),
                       "layout": {"title": {"text": title}}})
        if key:
            keys[name] = key

    for h in range(hold):
        add(dyn(way[0], 0, way[0], 0), "Bắt đầu tại mặt trung bình μ (gốc toạ độ)", "μ" if h == 0 else None)
    for s in range(3):
        for t in tweens(n_tween):
            p = lerp(way[s], way[s + 1], t)
            add(dyn(p, s, p, 0), f"+ {coeff_names[s]}: đi theo trục {prefix}{s + 1}")
        for h in range(hold // 2):
            add(dyn(way[s + 1], s + 1, way[s + 1], 0), f"+ {coeff_names[s]}", f"{prefix}{s + 1}" if h == 0 else None)
    n_nb = 0 if neighbors is None else len(neighbors)
    for k in range(1, n_nb + 1):
        for h in range(5):
            add(dyn(q3, 3, q3, k), f"Láng giềng gần thứ {k}", f"nb{k}" if (h == 0 and k == 1) else None)
    for h in range(hold):
        add(dyn(q3, 3, q3, n_nb), "Vị trí cuối cùng trong không gian đặc trưng")
    fig = _fig(static + dyn(way[0], 0, way[0], 0), title="Hành trình vào không gian đặc trưng", height=580,
               scene=_fixed_scene(_ranges(G3, np.array(way)), [f"{prefix}1", f"{prefix}2", f"{prefix}3"]))
    return _finish(fig, frames, keys, slider_prefix="")


# =================================================================== không gian đặc trưng (4.2)
def procrustes_align(A, B):
    """Xoay / lật B (phép trực giao) cho khớp hướng với A, sau khi cả hai đã chuẩn hoá thang đo.

    Kết quả t-SNE / UMAP có hướng tuỳ ý; không xoay trước thì hoạt ảnh biến hình sẽ quay vòng
    thay vì trượt điểm về vị trí mới."""
    U, _, Vt = np.linalg.svd(B.T @ A)
    return B @ (U @ Vt)


def embedding_morph(A, B, labels, name_a, name_b, hold=10, n_tween=36):
    """Biến hình mượt từ bố cục A (thường là PCA) sang bố cục B (kernel PCA / t-SNE / UMAP)."""
    labels = np.asarray(labels)
    people = np.unique(labels)

    def norm(Z):
        Z = np.asarray(Z, float) - np.mean(Z, axis=0)
        return Z / (Z.std() + 1e-12)

    A, B = norm(A), norm(B)
    B = procrustes_align(A, B)
    three = A.shape[1] >= 3

    def traces(Z):
        if three:
            return [_pts(Z[labels == c, :3], person_color(int(c)), f"Người {int(c) + 1}", size=5) for c in people]
        return [{"type": "scatter", "mode": "markers", "x": _l(Z[labels == c, 0]), "y": _l(Z[labels == c, 1]),
                 "name": f"Người {int(c) + 1}", "marker": {"size": 8, "color": person_color(int(c))}} for c in people]

    frames, keys = [], {}

    def add(Z, t, key=None):
        name = f"f{len(frames)}"
        frames.append({"name": name, "data": traces(Z),
                       "layout": {"title": {"text": f"{name_a} {100 * (1 - t):.0f}% → {name_b} {100 * t:.0f}%"}}})
        if key:
            keys[name] = key

    for h in range(hold):
        add(A, 0.0, name_a if h == 0 else None)
    for t in tweens(n_tween):
        add(lerp(A, B, t), t)
    for h in range(hold):
        add(B, 1.0, name_b if h == 0 else None)
    rng = _ranges(np.c_[A[:, :3], np.zeros((len(A), max(0, 3 - A.shape[1])))],
                  np.c_[B[:, :3], np.zeros((len(B), max(0, 3 - B.shape[1])))])
    if three:
        fig = _fig(traces(A), title=name_a, height=580, scene=_fixed_scene(rng, ["trục 1", "trục 2", "trục 3"]))
    else:
        fig = _fig(traces(A), title=name_a, height=540,
                   xaxis={"range": rng[0], "autorange": False, "zeroline": False},
                   yaxis={"range": rng[1], "autorange": False, "zeroline": False, "scaleanchor": "x"})
    return _finish(fig, frames, keys, duration=60, slider_prefix="")
