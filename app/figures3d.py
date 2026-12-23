"""Hình 3D (và vài hình 2D) cho app, dựng dưới dạng dict theo cấu trúc JSON của Plotly.

Vì là dict thuần nên file này không cần cài Plotly để kiểm thử; app.py chuyển sang
plotly.graph_objects.Figure(dict) để Streamlit vẽ (xoay, phóng to, rê chuột xem số).
"""
import colorsys

import numpy as np

# ------------------------------------------------------------------ màu sắc
QUAL = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1",
        "#ff9da7", "#9c755f", "#bab0ac", "#1f77b4", "#d62728"]
QUERY = "#e8112d"
NOISE = "#9aa0a6"
GRAY_SCALE = [[0, "#000000"], [1, "#ffffff"]]
HEAT = "Viridis"


def person_color(i):
    """Màu ổn định cho người thứ i (0..39+), các màu cách nhau theo tỉ lệ vàng."""
    if i < len(QUAL):
        return QUAL[i]
    h = (i * 0.61803398875) % 1.0
    r, g, b = colorsys.hls_to_rgb(h, 0.5, 0.65)
    return "#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255))


def _l(a):
    return np.asarray(a).tolist()


def _axis(title):
    return {"title": {"text": title}}


def _scene(xt="x", yt="y", zt="z", aspect="auto", eye=(1.5, 1.5, 1.0), **extra):
    sc = {"xaxis": _axis(xt), "yaxis": _axis(yt), "zaxis": _axis(zt), "aspectmode": aspect,
          "camera": {"eye": {"x": eye[0], "y": eye[1], "z": eye[2]}}}
    sc.update(extra)
    return sc


def _fig(data, title=None, height=520, **layout):
    lay = {"height": height, "margin": {"l": 0, "r": 0, "t": 40 if title else 10, "b": 0},
           "legend": {"itemsizing": "constant"}}
    if title:
        lay["title"] = {"text": title, "x": 0.02}
    lay.update(layout)
    return {"data": data, "layout": lay}


def _sphere(center, radius, color, opacity=0.18, n=24, name="quả cầu"):
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n // 2)
    x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    return {"type": "surface", "x": _l(x), "y": _l(y), "z": _l(z), "opacity": opacity,
            "showscale": False, "colorscale": [[0, color], [1, color]], "name": name,
            "hoverinfo": "skip"}


def _bars(xs, ys, heights, colors, width=0.8, base=0.0, name="cột", text=None):
    """Nhiều cột hộp chữ nhật 3D gộp trong MỘT mesh3d (nhanh hơn nhiều trace)."""
    X, Y, Z, I, J, K, FC = [], [], [], [], [], [], []
    cube_faces = [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                  (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    for n, (x, y, h, col) in enumerate(zip(xs, ys, heights, colors)):
        d = width / 2
        vx = [x - d, x + d, x + d, x - d] * 2
        vy = [y - d, y - d, y + d, y + d] * 2
        vz = [base] * 4 + [base + h] * 4
        off = 8 * n
        X += vx
        Y += vy
        Z += vz
        for a, b, c in cube_faces:
            I.append(a + off)
            J.append(b + off)
            K.append(c + off)
            FC.append(col)
    return {"type": "mesh3d", "x": X, "y": Y, "z": Z, "i": I, "j": J, "k": K,
            "facecolor": FC, "flatshading": True, "opacity": 1.0, "name": name, "hoverinfo": "skip"}


def _people_traces(Z, labels, names=None, size=4, opacity=0.85, legend=True, symbol="circle"):
    """Một trace cho mỗi người: bấm vào chú thích để ẩn/hiện từng người."""
    traces = []
    labels = np.asarray(labels)
    for c in np.unique(labels):
        m = labels == c
        nm = names[c] if names is not None else f"Người {int(c) + 1}"
        traces.append({"type": "scatter3d", "mode": "markers", "x": _l(Z[m, 0]), "y": _l(Z[m, 1]),
                       "z": _l(Z[m, 2]), "name": nm, "legendgroup": nm, "showlegend": legend,
                       "marker": {"size": size, "color": person_color(int(c)), "opacity": opacity,
                                  "symbol": symbol},
                       "hovertemplate": nm + "<extra></extra>"})
    return traces


# ======================================================== B2. Tiền xử lý
def intensity_surfaces(before, after, step=2):
    """Ảnh như một địa hình: trục z = mức xám. Trước và sau cân bằng histogram."""
    data = []
    for k, (img, title) in enumerate(((before, "Trước cân bằng"), (after, "Sau cân bằng"))):
        z = np.asarray(img, float)[::step, ::step]
        z = z[::-1]                                  # để mặt hướng lên như ảnh
        data.append({"type": "surface", "z": _l(z), "colorscale": "Gray", "cmin": 0, "cmax": 255,
                     "showscale": k == 1, "scene": "scene" if k == 0 else "scene2", "name": title,
                     "colorbar": {"title": {"text": "mức xám"}, "len": 0.7},
                     "hovertemplate": "x=%{x} y=%{y}<br>mức xám=%{z}<extra></extra>"})
    sc = dict(xt="cột", yt="hàng", zt="mức xám", aspect="manual", eye=(1.3, -1.6, 1.1))
    s1 = _scene(**sc, aspectratio={"x": 0.82, "y": 1, "z": 0.5})
    s2 = dict(s1)
    s1["domain"] = {"x": [0, 0.5], "y": [0, 1]}
    s2["domain"] = {"x": [0.5, 1], "y": [0, 1]}
    s1["zaxis"] = {**s1["zaxis"], "range": [0, 255]}
    s2["zaxis"] = {**s2["zaxis"], "range": [0, 255]}
    return _fig(data, height=460, scene=s1, scene2=s2, annotations=[
        {"text": "<b>Trước</b> cân bằng histogram", "x": 0.2, "y": 1.0, "xref": "paper", "yref": "paper",
         "showarrow": False},
        {"text": "<b>Sau</b> cân bằng histogram", "x": 0.75, "y": 1.0, "xref": "paper", "yref": "paper",
         "showarrow": False}])


def histogram_cdf(hist_before, hist_after, cdf_before, cdf_after):
    """Histogram (cột) và CDF (đường) trước / sau cân bằng. Hình 2D."""
    x = list(range(256))
    data = [
        {"type": "bar", "x": x, "y": _l(hist_before), "name": "Histogram trước", "marker": {"color": "#bab0ac"},
         "opacity": 0.8},
        {"type": "bar", "x": x, "y": _l(hist_after), "name": "Histogram sau", "marker": {"color": "#4e79a7"},
         "opacity": 0.6},
        {"type": "scatter", "x": x, "y": _l(cdf_before), "name": "CDF trước", "yaxis": "y2",
         "line": {"color": "#7f7f7f", "dash": "dot"}},
        {"type": "scatter", "x": x, "y": _l(cdf_after), "name": "CDF sau", "yaxis": "y2",
         "line": {"color": "#e15759"}},
    ]
    return _fig(data, height=330, barmode="overlay",
                xaxis={"title": {"text": "mức xám"}}, yaxis={"title": {"text": "số pixel"}},
                yaxis2={"title": {"text": "CDF"}, "overlaying": "y", "side": "right", "range": [0, 1.02]},
                margin={"l": 50, "r": 50, "t": 20, "b": 40})


# ======================================================== B3. LBP
BIT1 = "#59a14f"
BIT0 = "#e15759"
CENTER = "#4e79a7"


def lbp_neighborhood(info):
    """Lân cận 3x3 dạng cột 3D: chiều cao = mức xám; mặt phẳng ngang = ngưỡng (pixel tâm).

    Láng giềng cao hơn hoặc bằng mặt phẳng -> bit 1 (xanh lá), thấp hơn -> bit 0 (đỏ).
    """
    vals = [info["center"]] + list(info["neighbors"])
    base = max(0, min(vals) - 12)                   # trục z bắt đầu gần giá trị nhỏ nhất để thấy rõ chênh lệch
    top = max(vals) + 14
    lift = (top - base) * 0.06
    xs, ys, hs, cols = [1], [1], [info["center"] - base], [CENTER]
    tx, ty, tz, tt = [1], [1], [info["center"] + lift], [f"<b>tâm g<sub>c</sub>={info['center']}</b>"]
    for p, ((dy, dx), g, b) in enumerate(zip(info["offsets"], info["neighbors"], info["bits"])):
        x, y = 1 + dx, 1 - dy                        # hàng trên của ảnh nằm phía sau
        xs.append(x)
        ys.append(y)
        hs.append(g - base)
        cols.append(BIT1 if b else BIT0)
        tx.append(x)
        ty.append(y)
        tz.append(g + lift)
        tt.append(f"p={p}: {g} → <b>{b}</b><br>{b}×2<sup>{p}</sup>={b * 2 ** p}")
    data = [_bars(xs, ys, hs, cols, width=0.7, base=base, name="mức xám")]
    c = info["center"]
    data.append({"type": "mesh3d", "x": [-0.5, 2.5, 2.5, -0.5], "y": [-0.5, -0.5, 2.5, 2.5], "z": [c] * 4,
                 "i": [0, 0], "j": [1, 2], "k": [2, 3], "color": CENTER, "opacity": 0.25,
                 "name": "ngưỡng = g_c", "hoverinfo": "name"})
    data.append({"type": "scatter3d", "mode": "text", "x": tx, "y": ty, "z": tz, "text": tt,
                 "textfont": {"size": 11}, "hoverinfo": "skip", "showlegend": False})
    return _fig(data, height=470, showlegend=False,
                scene=_scene("cột (dx)", "hàng (dy)", "mức xám", aspect="manual", eye=(1.6, -1.6, 1.0),
                             aspectratio={"x": 1, "y": 1, "z": 0.8},
                             zaxis={"title": {"text": f"mức xám (từ {base})"}, "range": [base, top + 2 * lift]},
                             xaxis={"title": {"text": "cột"}, "tickvals": [0, 1, 2], "ticktext": ["c-1", "c", "c+1"]},
                             yaxis={"title": {"text": "hàng"}, "tickvals": [0, 1, 2], "ticktext": ["r+1", "r", "r-1"]}))


def lbp_histogram_surface(hists, grid, highlight=None):
    """Đặc trưng LBP của cả khuôn mặt: ô lưới × bin uniform × tần suất."""
    n_cells, n_bins = hists.shape
    data = [{"type": "surface", "z": _l(hists), "x": list(range(n_bins)), "y": list(range(n_cells)),
             "colorscale": HEAT, "colorbar": {"title": {"text": "tần suất"}, "len": 0.7},
             "hovertemplate": "ô %{y}<br>bin %{x}<br>tần suất %{z:.3f}<extra></extra>"}]
    if highlight is not None:
        data.append({"type": "scatter3d", "mode": "lines", "x": list(range(n_bins)), "y": [highlight] * n_bins,
                     "z": _l(hists[highlight] + 0.003), "line": {"color": QUERY, "width": 6},
                     "name": f"ô {highlight}", "showlegend": False})
    return _fig(data, height=480, scene=_scene(
        "bin uniform (0..58; 58 = không uniform)", f"ô lưới (0..{n_cells - 1}, {grid[0]}×{grid[1]})",
        "tần suất", aspect="manual", aspectratio={"x": 1.3, "y": 1, "z": 0.55}, eye=(1.5, -1.5, 0.9)))


def lbp_cell_bars(hist, cell_id):
    """Histogram của một ô dạng cột (2D)."""
    return _fig([{"type": "bar", "x": list(range(len(hist))), "y": _l(hist),
                  "marker": {"color": ["#bab0ac" if b == 58 else "#4e79a7" for b in range(len(hist))]}}],
                height=260, xaxis={"title": {"text": f"bin của ô {cell_id} (xám = bin 58: không uniform)"}},
                yaxis={"title": {"text": "tần suất"}}, margin={"l": 50, "r": 10, "t": 10, "b": 40})


# ======================================================== B4–B5. PCA / LDA
def eigen_surface(vec, shape, title="Eigenface", step=2):
    """Một eigenface / fisherface như bề mặt: đỉnh = trọng số dương, đáy = trọng số âm."""
    z = np.asarray(vec, float).reshape(shape)[::step, ::step][::-1]
    lim = float(np.abs(z).max()) or 1.0
    return _fig([{"type": "surface", "z": _l(z), "colorscale": "RdBu", "reversescale": True,
                  "cmin": -lim, "cmax": lim, "colorbar": {"title": {"text": "trọng số"}, "len": 0.7}}],
                title=title, height=430,
                scene=_scene("cột", "hàng", "trọng số", aspect="manual",
                             aspectratio={"x": 0.82, "y": 1, "z": 0.5}, eye=(1.3, -1.6, 1.1)))


def coeff_bars(coeffs, n=30):
    c = np.asarray(coeffs)[:n]
    return _fig([{"type": "bar", "x": [f"PC{i + 1}" for i in range(len(c))], "y": _l(c),
                  "marker": {"color": ["#4e79a7" if v >= 0 else "#e15759" for v in c]}}],
                height=280, yaxis={"title": {"text": "hệ số z<sub>i</sub> = (x − μ)·u<sub>i</sub>"}},
                margin={"l": 60, "r": 10, "t": 10, "b": 40})


def space_3d(G3, y, axis_prefix, q3=None, neighbors=None, E3=None, enrolled_names=None,
             title=None, query_name="Khuôn mặt của bạn"):
    """Gallery trong 3 trục đầu của một không gian đặc trưng + vị trí khuôn mặt truy vấn.

    neighbors: chỉ số (trong gallery + ảnh đăng ký) của các láng giềng gần nhất -> vẽ đường nối.
    """
    data = _people_traces(np.asarray(G3), y, size=3.5, opacity=0.55)
    pts = np.asarray(G3)
    if E3 is not None and len(E3):
        E3 = np.asarray(E3)
        data.append({"type": "scatter3d", "mode": "markers+text", "x": _l(E3[:, 0]), "y": _l(E3[:, 1]),
                     "z": _l(E3[:, 2]), "text": list(enrolled_names), "name": "Đã đăng ký",
                     "marker": {"size": 7, "color": "#000000", "symbol": "square"}})
        pts = np.vstack([pts, E3])
    if q3 is not None:
        if neighbors is not None:
            for r, j in enumerate(neighbors):
                if j < len(pts):
                    p = pts[j]
                    data.append({"type": "scatter3d", "mode": "lines",
                                 "x": [q3[0], p[0]], "y": [q3[1], p[1]], "z": [q3[2], p[2]],
                                 "line": {"color": QUERY, "width": 6 if r == 0 else 2,
                                          "dash": "solid" if r == 0 else "dash"},
                                 "name": f"láng giềng {r + 1}", "showlegend": False, "hoverinfo": "skip"})
        data.append({"type": "scatter3d", "mode": "markers+text", "x": [q3[0]], "y": [q3[1]], "z": [q3[2]],
                     "text": [query_name], "textposition": "top center", "name": query_name,
                     "marker": {"size": 10, "color": QUERY, "symbol": "diamond",
                                "line": {"color": "#000000", "width": 1}}})
    return _fig(data, title=title, height=560,
                scene=_scene(f"{axis_prefix}1", f"{axis_prefix}2", f"{axis_prefix}3"))


def distance_bars(names, distances, label, threshold=None):
    data = [{"type": "bar", "x": list(names), "y": _l(distances),
             "marker": {"color": [QUERY] + ["#4e79a7"] * (len(distances) - 1)}}]
    shapes = []
    if threshold is not None:
        shapes.append({"type": "line", "xref": "paper", "x0": 0, "x1": 1, "y0": threshold, "y1": threshold,
                       "line": {"color": "#000000", "dash": "dash"}})
    return _fig(data, height=260, shapes=shapes, yaxis={"title": {"text": label}},
                margin={"l": 60, "r": 10, "t": 10, "b": 40})


def threshold_hist(known, unknown, threshold):
    data = [{"type": "histogram", "x": _l(known), "name": "người quen (có trong gallery)", "opacity": 0.65,
             "marker": {"color": "#59a14f"}, "nbinsx": 30},
            {"type": "histogram", "x": _l(unknown), "name": "người lạ (mô phỏng)", "opacity": 0.65,
             "marker": {"color": "#e15759"}, "nbinsx": 30}]
    return _fig(data, height=280, barmode="overlay",
                shapes=[{"type": "line", "yref": "paper", "y0": 0, "y1": 1, "x0": threshold, "x1": threshold,
                         "line": {"color": "#000000", "dash": "dash"}}],
                xaxis={"title": {"text": "khoảng cách tới láng giềng gần nhất"}},
                yaxis={"title": {"text": "số ảnh"}}, margin={"l": 50, "r": 10, "t": 10, "b": 40})


# ======================================================== Trang "Mô hình 3D"
def _arrow(origin, vec, color, name):
    o, v = np.asarray(origin), np.asarray(vec)
    tip = o + v
    return [{"type": "scatter3d", "mode": "lines", "x": [o[0], tip[0]], "y": [o[1], tip[1]], "z": [o[2], tip[2]],
             "line": {"color": color, "width": 8}, "name": name},
            {"type": "cone", "x": [tip[0]], "y": [tip[1]], "z": [tip[2]], "u": [v[0]], "v": [v[1]], "w": [v[2]],
             "sizemode": "absolute", "sizeref": float(np.linalg.norm(v)) * 0.25, "anchor": "tip",
             "colorscale": [[0, color], [1, color]], "showscale": False, "name": name, "hoverinfo": "skip"}]


PCA_STEPS = ["1. Dữ liệu gốc", "2. Trừ trung bình", "3. Tìm trục chính", "4. Chiếu xuống mặt phẳng (k=2)",
             "5. Chiếu xuống đường thẳng (k=1)"]


def pca_toy(toy, step):
    """PCA từng bước trên đám mây điểm thật 3 chiều (3 pixel của ảnh khuôn mặt)."""
    y = toy["y"]
    if step == 0:
        Z, origin = toy["X"], toy["mean"]
    else:
        Z, origin = toy["Xc"], np.zeros(3)
    data = _people_traces(Z, y, size=4, opacity=0.35 if step >= 3 else 0.85)
    if step == 0:
        data.append({"type": "scatter3d", "mode": "markers+text", "x": [origin[0]], "y": [origin[1]],
                     "z": [origin[2]], "text": ["μ (trung bình)"], "name": "trung bình",
                     "marker": {"size": 9, "color": "#000000", "symbol": "x"}})
    if step >= 2:
        cols = ["#e15759", "#59a14f", "#4e79a7"]
        for i in range(3):
            vec = toy["components"][i] * toy["std"][i] * 2.5
            data += _arrow(origin, vec, cols[i], f"PC{i + 1}: {toy['ratio'][i] * 100:.1f}% phương sai")
    if step == 3:
        P = toy["plane"]
        data.append({"type": "scatter3d", "mode": "markers", "x": _l(P[:, 0]), "y": _l(P[:, 1]), "z": _l(P[:, 2]),
                     "name": "hình chiếu lên mặt phẳng PC1–PC2",
                     "marker": {"size": 4, "color": "#000000", "symbol": "diamond"}})
        u, v = toy["components"][0] * toy["std"][0] * 3, toy["components"][1] * toy["std"][1] * 3
        corners = np.array([-u - v, u - v, u + v, -u + v])
        data.append({"type": "mesh3d", "x": _l(corners[:, 0]), "y": _l(corners[:, 1]), "z": _l(corners[:, 2]),
                     "i": [0, 0], "j": [1, 2], "k": [2, 3], "color": "#e15759", "opacity": 0.15,
                     "name": "mặt phẳng PC1–PC2", "hoverinfo": "name"})
    if step == 4:
        L = toy["line"]
        data.append({"type": "scatter3d", "mode": "markers", "x": _l(L[:, 0]), "y": _l(L[:, 1]), "z": _l(L[:, 2]),
                     "name": "hình chiếu lên PC1", "marker": {"size": 4, "color": "#000000", "symbol": "diamond"}})
    names = ["mắt trái", "mắt phải", "miệng"] if len(toy["pixels"]) == 3 else ["px1", "px2", "px3"]
    titles = [f"pixel {n} {tuple(p)}" for n, p in zip(names, toy["pixels"])]
    return _fig(data, height=580, title=PCA_STEPS[step], scene=_scene(*titles, aspect="cube"))


def pca_vs_lda(res):
    y = res["y"]
    data = []
    for k, s in enumerate(("PCA", "LDA")):
        for tr in _people_traces(res[s], y, size=4, legend=(k == 0)):
            tr["scene"] = "scene" if k == 0 else "scene2"
            data.append(tr)
    s1 = _scene("PC1", "PC2", "PC3")
    s2 = _scene("LD1", "LD2", "LD3")
    s1["domain"] = {"x": [0, 0.5], "y": [0, 1]}
    s2["domain"] = {"x": [0.5, 1], "y": [0, 1]}
    return _fig(data, height=520, scene=s1, scene2=s2, annotations=[
        {"text": f"<b>PCA</b> (tán xạ giữa/trong lớp = {res['PCA_ratio']:.2f})", "x": 0.18, "y": 1.0,
         "xref": "paper", "yref": "paper", "showarrow": False},
        {"text": f"<b>LDA</b> (tán xạ giữa/trong lớp = {res['LDA_ratio']:.2f})", "x": 0.82, "y": 1.0,
         "xref": "paper", "yref": "paper", "showarrow": False}])


def knn_sphere(res):
    data = _people_traces(res["G"], res["y"], size=4, opacity=0.6)
    q = res["q"]
    for r, j in enumerate(res["neighbors"]):
        p = res["G"][j]
        data.append({"type": "scatter3d", "mode": "lines", "x": [q[0], p[0]], "y": [q[1], p[1]], "z": [q[2], p[2]],
                     "line": {"color": person_color(int(res["y"][j])), "width": 5}, "showlegend": False,
                     "hoverinfo": "skip"})
    data.append(_sphere(q, float(res["distances"][-1]), QUERY, opacity=0.12, name="bán kính tới láng giềng thứ k"))
    data.append({"type": "scatter3d", "mode": "markers+text", "x": [q[0]], "y": [q[1]], "z": [q[2]],
                 "text": ["truy vấn"], "name": "ảnh truy vấn",
                 "marker": {"size": 10, "color": QUERY, "symbol": "diamond", "line": {"color": "#000", "width": 1}}})
    return _fig(data, height=560, scene=_scene("PC1", "PC2", "PC3", aspect="data"))


def kmeans_animation(X, history, true_labels=None):
    """Hoạt ảnh K-Means: mỗi khung là một vòng (gán nhãn theo tâm gần nhất -> dời tâm)."""
    def frame_data(h):
        cols = [person_color(int(c)) for c in h["labels"]]
        C = h["centers"]
        return [{"type": "scatter3d", "mode": "markers", "x": _l(X[:, 0]), "y": _l(X[:, 1]), "z": _l(X[:, 2]),
                 "marker": {"size": 4, "color": cols, "opacity": 0.8}, "name": "điểm (màu = cụm)",
                 "text": [f"cụm {c}" for c in h["labels"]], "hoverinfo": "text"},
                {"type": "scatter3d", "mode": "markers", "x": _l(C[:, 0]), "y": _l(C[:, 1]), "z": _l(C[:, 2]),
                 "marker": {"size": 9, "color": [person_color(k) for k in range(len(C))], "symbol": "x",
                            "line": {"color": "#000", "width": 2}}, "name": "tâm cụm"}]

    frames = [{"name": str(h["t"]), "data": frame_data(h),
               "layout": {"title": {"text": f"Vòng {h['t']}: J = {h['inertia']:.3f}"}}} for h in history]
    lo, hi = X.min(axis=0), X.max(axis=0)
    pad = (hi - lo) * 0.05
    ranges = {ax: {"range": [float(lo[i] - pad[i]), float(hi[i] + pad[i])], "autorange": False,
                   "title": {"text": f"PC{i + 1}"}} for i, ax in enumerate(("xaxis", "yaxis", "zaxis"))}
    anim = {"frame": {"duration": 900, "redraw": True}, "transition": {"duration": 0}, "fromcurrent": True,
            "mode": "immediate"}
    fig = _fig(frame_data(history[0]), title=f"Vòng 0 (khởi tạo k-means++): J = {history[0]['inertia']:.3f}",
               height=600, scene={**ranges, "aspectmode": "cube"},
               updatemenus=[{"type": "buttons", "direction": "left", "x": 0.02, "y": 0.02, "xanchor": "left",
                             "yanchor": "bottom", "pad": {"r": 10, "t": 10},
                             "buttons": [{"label": "▶ Chạy", "method": "animate", "args": [None, anim]},
                                         {"label": "⏸ Dừng", "method": "animate",
                                          "args": [[None], {"frame": {"duration": 0, "redraw": False},
                                                            "mode": "immediate"}]}]}],
               sliders=[{"active": 0, "x": 0.2, "len": 0.78, "y": 0.02, "yanchor": "bottom",
                         "currentvalue": {"prefix": "Vòng: "},
                         "steps": [{"label": str(h["t"]), "method": "animate",
                                    "args": [[str(h["t"])], {"frame": {"duration": 0, "redraw": True},
                                                            "mode": "immediate", "transition": {"duration": 0}}]}
                                   for h in history]}])
    fig["frames"] = frames
    return fig


def dbscan_3d(X, res, selected, eps):
    """DBSCAN: lõi (tròn đặc), biên (tròn rỗng), nhiễu (x xám) + quả cầu eps quanh điểm chọn."""
    X = np.asarray(X)
    labels, kind = res["labels"], res["kind"]
    data = []
    for k, sym, nm in (("lõi", "circle", "điểm lõi"), ("biên", "circle-open", "điểm biên"), ("nhiễu", "x", "nhiễu")):
        m = kind == k
        if not m.any():
            continue
        cols = [NOISE if labels[i] < 0 else person_color(int(labels[i])) for i in np.flatnonzero(m)]
        data.append({"type": "scatter3d", "mode": "markers", "x": _l(X[m, 0]), "y": _l(X[m, 1]), "z": _l(X[m, 2]),
                     "name": nm, "marker": {"size": 5 if k == "lõi" else 4, "color": cols, "symbol": sym},
                     "text": [f"{nm}, cụm {labels[i]}" for i in np.flatnonzero(m)], "hoverinfo": "text"})
    p = X[selected]
    data.append(_sphere(p, eps, "#000000", opacity=0.12, name="quả cầu eps"))
    near = np.flatnonzero(np.linalg.norm(X - p, axis=1) <= eps)
    for j in near:
        if j != selected:
            data.append({"type": "scatter3d", "mode": "lines", "x": [p[0], X[j, 0]], "y": [p[1], X[j, 1]],
                         "z": [p[2], X[j, 2]], "line": {"color": "#000000", "width": 2}, "showlegend": False,
                         "hoverinfo": "skip"})
    data.append({"type": "scatter3d", "mode": "markers", "x": [p[0]], "y": [p[1]], "z": [p[2]],
                 "name": "điểm đang xét", "marker": {"size": 10, "color": QUERY, "symbol": "diamond"}})
    return _fig(data, height=580, scene=_scene("PC1", "PC2", "PC3", aspect="data")), len(near)


def clusters_3d(Z3, labels, true_labels, method):
    """Kết quả phân cụm trong 3D (PC1–PC3): bên trái tô theo cụm, bên phải theo danh tính thật."""
    labels = np.asarray(labels)
    data = []
    noise = labels == -1
    cols = [person_color(int(c)) for c in labels[~noise]]
    data.append({"type": "scatter3d", "mode": "markers", "x": _l(Z3[~noise, 0]), "y": _l(Z3[~noise, 1]),
                 "z": _l(Z3[~noise, 2]), "marker": {"size": 4, "color": cols},
                 "text": [f"cụm {c}" for c in labels[~noise]], "hoverinfo": "text", "name": f"cụm ({method})",
                 "scene": "scene"})
    if noise.any():
        data.append({"type": "scatter3d", "mode": "markers", "x": _l(Z3[noise, 0]), "y": _l(Z3[noise, 1]),
                     "z": _l(Z3[noise, 2]), "marker": {"size": 3, "color": NOISE, "symbol": "x"},
                     "name": "nhiễu", "scene": "scene"})
    data.append({"type": "scatter3d", "mode": "markers", "x": _l(Z3[:, 0]), "y": _l(Z3[:, 1]), "z": _l(Z3[:, 2]),
                 "marker": {"size": 4, "color": [person_color(int(c)) for c in true_labels]},
                 "text": [f"người {c + 1}" for c in true_labels], "hoverinfo": "text", "name": "danh tính thật",
                 "scene": "scene2"})
    s1, s2 = _scene("PC1", "PC2", "PC3"), _scene("PC1", "PC2", "PC3")
    s1["domain"] = {"x": [0, 0.5], "y": [0, 1]}
    s2["domain"] = {"x": [0.5, 1], "y": [0, 1]}
    return _fig(data, height=520, scene=s1, scene2=s2, annotations=[
        {"text": f"<b>Tô theo cụm {method}</b>", "x": 0.2, "y": 1.0, "xref": "paper", "yref": "paper",
         "showarrow": False},
        {"text": "<b>Tô theo danh tính thật</b>", "x": 0.8, "y": 1.0, "xref": "paper", "yref": "paper",
         "showarrow": False}])


# ======================================================== Phân cấp Ward
def cut_height(merges, n_clusters):
    """Độ cao cắt cây cho đúng n_clusters cụm: giữa lần gộp thứ N − K và lần gộp kế tiếp."""
    h = np.asarray(merges)[:, 2]
    n = len(h) + 1
    k = int(np.clip(n_clusters, 1, n))
    lo = h[n - k - 1] if n - k - 1 >= 0 else 0.0
    hi = h[n - k] if n - k < len(h) else lo * 1.05 + 1e-9
    return float((lo + hi) / 2)


def dendrogram(merges, labels, n_clusters, leaf_names=None, title="Dendrogram (phân cấp Ward)"):
    """Cây gộp từ merges_ của src.clustering.Agglomerative: mỗi hàng (a, b, độ cao, kích thước), nút mới
    của bước s có số hiệu N + s. Nhánh dưới đường cắt tô theo cụm, nhánh trên đường cắt màu xám."""
    M = np.asarray(merges, float)
    n = len(M) + 1
    labels = np.asarray(labels)
    children = {n + s: (int(a), int(b)) for s, (a, b, _, _) in enumerate(M)}
    height = {n + s: float(M[s, 2]) for s in range(len(M))}
    order = []                                      # thứ tự lá (duyệt sâu, không đệ quy)
    stack = [2 * n - 2]
    while stack:
        v = stack.pop()
        if v < n:
            order.append(v)
        else:
            a, b = children[v]
            stack += [b, a]
    xpos = {leaf: float(i) for i, leaf in enumerate(order)}
    first_leaf = {}

    def leaf_of(v):
        while v >= n:
            v = children[v][0]
        return v
    for v in range(n, 2 * n - 1):                   # nút con luôn có số hiệu nhỏ hơn nút cha
        a, b = children[v]
        xpos[v] = (xpos[a] + xpos[b]) / 2
        first_leaf[v] = leaf_of(v)
    cut = cut_height(M, n_clusters)
    segs = {}
    for v in range(n, 2 * n - 1):
        a, b = children[v]
        ha, hb, hv = height.get(a, 0.0), height.get(b, 0.0), height[v]
        color = person_color(int(labels[first_leaf[v]])) if hv < cut else "#9aa0a6"
        xs, ys = segs.setdefault(color, ([], []))
        xs += [xpos[a], xpos[a], xpos[b], xpos[b], None]
        ys += [ha, hv, hv, hb, None]
    data = [{"type": "scatter", "mode": "lines", "x": xs, "y": ys, "line": {"color": c, "width": 1.4},
             "hoverinfo": "skip", "showlegend": False} for c, (xs, ys) in segs.items()]
    data.append({"type": "scatter", "mode": "lines", "x": [-1, n], "y": [cut, cut], "name": f"cắt: {n_clusters} cụm",
                 "line": {"color": QUERY, "dash": "dash", "width": 1.5}})
    if leaf_names is not None:
        data.append({"type": "scatter", "mode": "markers", "x": [xpos[i] for i in order], "y": [0.0] * n,
                     "text": [str(leaf_names[i]) for i in order], "hoverinfo": "text", "showlegend": False,
                     "marker": {"size": 4, "color": [person_color(int(labels[i])) for i in order]}})
    return _fig(data, title=title, height=380, xaxis={"showticklabels": False, "title": {"text": "ảnh (xếp theo cây)"},
                                                      "zeroline": False},
                yaxis={"title": {"text": "khoảng cách gộp (Ward)"}}, margin=_m(60, 10, 40, 30),
                legend={"orientation": "h", "y": 1.08})


def ward_3d(X, labels, merges, n_clusters):
    """Kết quả Ward trên 3D: điểm tô theo cụm; các đoạn nối tâm hai cụm được gộp (cho tới khi còn K cụm)."""
    X = np.asarray(X, float)
    n = len(X)
    members = {i: [i] for i in range(n)}
    segs = []
    for s, (a, b, _, _) in enumerate(np.asarray(merges)[: n - n_clusters]):
        A, B = members.pop(int(a)), members.pop(int(b))
        segs.append((X[A].mean(axis=0), X[B].mean(axis=0)))
        members[n + s] = A + B
    data = [{"type": "scatter3d", "mode": "lines", "connectgaps": False, "hoverinfo": "skip", "showlegend": False,
             "x": sum([[float(p[0]), float(q[0]), None] for p, q in segs], []),
             "y": sum([[float(p[1]), float(q[1]), None] for p, q in segs], []),
             "z": sum([[float(p[2]), float(q[2]), None] for p, q in segs], []),
             "line": {"color": "rgba(60,60,60,0.45)", "width": 3}},
            {"type": "scatter3d", "mode": "markers", "x": _l(X[:, 0]), "y": _l(X[:, 1]), "z": _l(X[:, 2]),
             "marker": {"size": 5, "color": [person_color(int(c)) for c in labels]},
             "text": [f"cụm {c}" for c in labels], "hoverinfo": "text", "name": "điểm (màu = cụm)"}]
    return _fig(data, title=f"Ward: còn {n_clusters} cụm (đoạn xám nối tâm hai cụm mỗi lần gộp)", height=560,
                scene=_scene("PC1", "PC2", "PC3"))


# ======================================================== Biểu đồ phân tích
def _m(l=50, r=10, t=30, b=40):
    return {"l": l, "r": r, "t": t, "b": b}


def gauge(value, title, suffix="%", good=0.5):
    """Đồng hồ đo 0–100 (độ tin cậy, phương sai giữ lại...)."""
    v = float(value) * 100
    return {"data": [{"type": "indicator", "mode": "gauge+number", "value": v,
                      "number": {"suffix": suffix, "valueformat": ".1f"},
                      "title": {"text": title, "font": {"size": 14}},
                      "gauge": {"axis": {"range": [0, 100]},
                                "bar": {"color": "#59a14f" if v >= good * 100 else "#e15759"},
                                "steps": [{"range": [0, good * 100], "color": "#f4dede"},
                                          {"range": [good * 100, 100], "color": "#e3f1df"}]}}],
            "layout": {"height": 210, "margin": _m(20, 20, 40, 10)}}


def timing_bars(times):
    names = list(times)
    vals = [None if np.isnan(v) else round(float(v), 2) for v in times.values()]
    return _fig([{"type": "bar", "x": vals, "y": names, "orientation": "h", "text": [
        "chưa cài" if v is None else f"{v:.1f} ms" for v in vals], "textposition": "auto",
        "marker": {"color": QUAL[:len(names)]}}], height=240,
        xaxis={"title": {"text": "mili giây / khuôn mặt"}}, margin=_m(140, 10, 10, 40))


def stat_compare(before, after, keys, labels):
    """Cột đôi trước / sau cho vài thống kê ảnh."""
    return _fig([{"type": "bar", "name": "trước", "x": labels, "y": [before[k] for k in keys],
                  "marker": {"color": "#bab0ac"}},
                 {"type": "bar", "name": "sau", "x": labels, "y": [after[k] for k in keys],
                  "marker": {"color": "#4e79a7"}}], height=260, barmode="group", margin=_m(40, 10, 10, 30))


def pattern_pie(top, uniform_ratio):
    labels = ["không uniform" if t == 58 else f"mẫu {t}" for t, _ in top] + ["còn lại"]
    vals = [p for _, p in top] + [max(0.0, 1 - sum(p for _, p in top))]
    return {"data": [{"type": "pie", "labels": labels, "values": vals, "hole": 0.45, "sort": False,
                      "textinfo": "label+percent"}],
            "layout": {"height": 260, "margin": _m(10, 10, 30, 10), "showlegend": False,
                       "title": {"text": f"5 mẫu LBP phổ biến · uniform {uniform_ratio * 100:.1f}%", "x": 0.02,
                                 "font": {"size": 13}}}}


def dffs_hist(ref, value):
    return _fig([{"type": "histogram", "x": _l(ref), "nbinsx": 25, "name": "ảnh ORL giữ lại",
                  "marker": {"color": "#4e79a7"}, "opacity": 0.75}], height=240,
                shapes=[{"type": "line", "yref": "paper", "y0": 0, "y1": 1, "x0": value, "x1": value,
                         "line": {"color": QUERY, "width": 3}}],
                annotations=[{"x": value, "y": 1, "yref": "paper", "text": "khuôn mặt này", "showarrow": False,
                              "font": {"color": QUERY}, "yanchor": "bottom"}],
                xaxis={"title": {"text": "DFFS = ‖x − x̂‖ (khoảng cách tới không gian mặt)"}},
                yaxis={"title": {"text": "số ảnh"}}, margin=_m(50, 10, 20, 40))


def confusion_heatmap(M, title="Ma trận nhầm lẫn"):
    M = np.asarray(M)
    labels = [f"N{i + 1}" for i in range(len(M))]
    return _fig([{"type": "heatmap", "z": M.tolist(), "x": labels, "y": labels, "colorscale": "Blues",
                  "hovertemplate": "thật %{y} → dự đoán %{x}: %{z}<extra></extra>",
                  "colorbar": {"title": {"text": "số ảnh"}}}], title=title, height=560,
                xaxis={"title": {"text": "dự đoán"}, "tickfont": {"size": 8}},
                yaxis={"title": {"text": "thật"}, "autorange": "reversed", "tickfont": {"size": 8}},
                margin=_m(60, 10, 40, 50))


def per_class_bars(pc):
    x = [f"N{i + 1}" for i in range(len(pc["f1"]))]
    return _fig([{"type": "bar", "name": n, "x": x, "y": _l(pc[k])}
                 for k, n in (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"))],
                height=300, barmode="group", yaxis={"range": [0, 1.05]}, margin=_m(40, 10, 10, 40),
                legend={"orientation": "h", "y": 1.12})


def radar(rows, keys):
    """So sánh các luồng trên nhiều tiêu chí (đã chuẩn hoá về 0–1, càng ra ngoài càng tốt)."""
    data = []
    vals = {k: np.array([r[k] for r in rows], float) for k in keys}
    for i, r in enumerate(rows):
        rr = []
        for k in keys:
            v = vals[k]
            if k in ("ms/ảnh", "EER"):          # nhỏ hơn là tốt hơn -> đảo chiều
                s = (v.max() - r[k]) / (v.max() - v.min() + 1e-12)
            elif k in ("d'",):
                s = r[k] / (v.max() + 1e-12)
            else:
                s = r[k]
            rr.append(float(s))
        data.append({"type": "scatterpolar", "r": rr + rr[:1], "theta": keys + keys[:1], "fill": "toself",
                     "name": r["Luồng"], "opacity": 0.55, "line": {"color": QUAL[i]}})
    return {"data": data, "layout": {"height": 420, "polar": {"radialaxis": {"range": [0, 1.02]}},
                                     "margin": _m(40, 40, 30, 30), "legend": {"orientation": "h"}}}


def metric_bars(rows, key, fmt=".3f"):
    return _fig([{"type": "bar", "x": [r["Luồng"] for r in rows], "y": [r[key] for r in rows],
                  "text": [format(r[key], fmt) for r in rows], "textposition": "outside",
                  "marker": {"color": QUAL[:len(rows)]}}], height=260, yaxis={"title": {"text": key}},
                margin=_m(50, 10, 20, 30))


def genuine_impostor_hist(gi):
    return _fig([{"type": "histogram", "x": _l(gi["genuine"]), "name": "cùng người (genuine)",
                  "histnorm": "probability density", "opacity": 0.65, "marker": {"color": "#59a14f"}, "nbinsx": 50},
                 {"type": "histogram", "x": _l(gi["impostor"]), "name": "khác người (impostor)",
                  "histnorm": "probability density", "opacity": 0.65, "marker": {"color": "#e15759"}, "nbinsx": 50}],
                title=f"d' = {gi['d_prime']:.2f} (độ tách hai phân bố)", height=320, barmode="overlay",
                shapes=[{"type": "line", "yref": "paper", "y0": 0, "y1": 1, "x0": gi["eer_threshold"],
                         "x1": gi["eer_threshold"], "line": {"dash": "dash", "color": "#000"}}],
                xaxis={"title": {"text": "khoảng cách"}}, margin=_m(50, 10, 40, 40),
                legend={"orientation": "h", "y": -0.25})


def far_frr(gi):
    t = gi["thresholds"]
    return _fig([{"type": "scatter", "x": _l(t), "y": _l(gi["far"]), "name": "FAR (nhận nhầm người lạ)",
                  "line": {"color": "#e15759"}},
                 {"type": "scatter", "x": _l(t), "y": _l(gi["frr"]), "name": "FRR (từ chối nhầm người quen)",
                  "line": {"color": "#4e79a7"}},
                 {"type": "scatter", "x": [gi["eer_threshold"]], "y": [gi["eer"]], "mode": "markers+text",
                  "text": [f"EER = {gi['eer'] * 100:.1f}%"], "textposition": "top right", "name": "EER",
                  "marker": {"size": 11, "color": "#000"}}],
                title="FAR / FRR theo ngưỡng", height=320, xaxis={"title": {"text": "ngưỡng khoảng cách"}},
                yaxis={"title": {"text": "tỉ lệ"}, "range": [0, 1]}, margin=_m(50, 10, 40, 40),
                legend={"orientation": "h", "y": -0.25})


def det_curve(gi):
    """Đường ROC: tỉ lệ chấp nhận đúng (1 − FRR) theo tỉ lệ nhận nhầm (FAR)."""
    far, tar = gi["far"], 1 - gi["frr"]
    auc = float(np.trapezoid(tar, far)) if hasattr(np, "trapezoid") else float(np.trapz(tar, far))
    return _fig([{"type": "scatter", "x": _l(far), "y": _l(tar), "fill": "tozeroy", "name": "ROC",
                  "line": {"color": "#4e79a7"}},
                 {"type": "scatter", "x": [0, 1], "y": [0, 1], "line": {"dash": "dot", "color": "#999"},
                  "showlegend": False}],
                title=f"ROC xác minh khuôn mặt · AUC = {auc:.3f}", height=320,
                xaxis={"title": {"text": "FAR"}, "range": [0, 1]}, yaxis={"title": {"text": "1 − FRR"}, "range": [0, 1.02]},
                margin=_m(50, 10, 40, 40), showlegend=False)


def scree(ratio, title, marks=(0.9, 0.95), n=100, bar_name="phương sai từng thành phần"):
    r = np.asarray(ratio)[:n]
    cum = np.cumsum(np.asarray(ratio))[:n]
    shapes, ann = [], []
    for m in marks:
        if cum[-1] >= m:
            k = int(np.searchsorted(cum, m)) + 1
            shapes.append({"type": "line", "x0": k, "x1": k, "y0": 0, "y1": 1, "yref": "paper",
                           "line": {"dash": "dot", "color": "#888"}})
            ann.append({"x": k, "y": 1, "yref": "paper", "text": f"{int(m * 100)}%: k={k}", "showarrow": False,
                        "yanchor": "bottom", "font": {"size": 10}})
    return _fig([{"type": "bar", "x": list(range(1, len(r) + 1)), "y": _l(r), "name": bar_name,
                  "marker": {"color": "#bab0ac"}},
                 {"type": "scatter", "x": list(range(1, len(r) + 1)), "y": _l(cum), "name": "tích luỹ",
                  "yaxis": "y2", "line": {"color": "#e15759"}}],
                title=title, height=320, shapes=shapes, annotations=ann,
                yaxis={"title": {"text": "tỉ lệ"}},
                yaxis2={"overlaying": "y", "side": "right", "range": [0, 1.02], "title": {"text": "tích luỹ"}},
                xaxis={"title": {"text": "thành phần"}}, margin=_m(50, 50, 40, 40),
                legend={"orientation": "h", "y": -0.3})


def accuracy_surface_3d(res, stream):
    Z = np.asarray(res["acc"])
    best = np.unravel_index(np.argmax(Z), Z.shape)
    data = [{"type": "surface", "x": res["dims"], "y": res["ks"], "z": _l(Z), "colorscale": "Viridis",
             "cmin": float(Z.min()), "cmax": 1.0, "colorbar": {"title": {"text": "accuracy"}, "len": 0.7},
             "hovertemplate": "số chiều %{x}<br>k = %{y}<br>accuracy %{z:.3f}<extra></extra>"},
            {"type": "scatter3d", "mode": "markers+text", "x": [res["dims"][best[1]]], "y": [res["ks"][best[0]]],
             "z": [float(Z[best]) + 0.01], "text": [f"tốt nhất {Z[best]:.3f}"], "name": "tốt nhất",
             "marker": {"size": 7, "color": QUERY, "symbol": "diamond"}}]
    return _fig(data, title=f"Accuracy k-NN ({stream}) theo số chiều và k", height=520,
                scene=_scene("số chiều", "k của k-NN", "accuracy", aspect="manual",
                             aspectratio={"x": 1.3, "y": 0.8, "z": 0.6}, eye=(1.6, -1.6, 0.9),
                             xaxis={"title": {"text": "số chiều"}, "type": "log"}))


def metrics_vs_k(rows, method="K-Means"):
    K = [r["K"] for r in rows]
    data = [{"type": "scatter", "mode": "lines+markers", "x": K, "y": [r[m] for r in rows], "name": n}
            for m, n in (("silhouette", "Silhouette"), ("adjusted_rand_index", "ARI"), ("purity", "Purity"),
                         ("rand_index", "Rand Index"))]
    return _fig(data, title=f"Độ đo phân cụm {method} theo số cụm K (đường dọc: 40 người thật)", height=360,
                shapes=[{"type": "line", "x0": 40, "x1": 40, "yref": "paper", "y0": 0, "y1": 1,
                         "line": {"dash": "dot", "color": "#888"}}],
                xaxis={"title": {"text": "K"}}, yaxis={"range": [0, 1.02]}, margin=_m(50, 10, 40, 40),
                legend={"orientation": "h", "y": -0.25})


# ======================================================== Mắt · mũi · miệng
PART_HEX = {"mắt trái": "#e8112d", "mắt phải": "#f28e2b", "mũi": "#59a14f", "miệng": "#4e79a7"}


def part_score_surface(res, name, alone=None):
    """Bản đồ điểm eigen-part (DFFS/ρ + DIFS) trên vùng tìm kiếm, dạng thung lũng 3D:
    đáy thung lũng = vị trí giống bộ phận nhất. Điểm đỏ = vị trí được chọn sau ràng buộc hình học."""
    Z = np.asarray(res["map"], float)
    Zc = np.clip(Z, None, np.percentile(Z, 95))                   # cắt đỉnh để thung lũng rõ hơn
    xs, ys = [int(v) for v in res["xs"]], [int(v) for v in res["ys"]]
    cx, cy = res["center"]
    zsel = float(Zc[ys.index(cy), xs.index(cx)]) if (cy in ys and cx in xs) else float(Zc.min())
    data = [{"type": "surface", "x": xs, "y": ys, "z": _l(Zc), "colorscale": "Viridis", "reversescale": True,
             "colorbar": {"title": {"text": "điểm"}, "len": 0.7},
             "hovertemplate": "x=%{x}, y=%{y}<br>điểm %{z:.1f}<extra></extra>"},
            {"type": "scatter3d", "mode": "markers+text", "x": [cx], "y": [cy], "z": [zsel],
             "text": ["chọn"], "name": "vị trí chọn", "marker": {"size": 7, "color": QUERY, "symbol": "diamond"}}]
    if alone is not None and tuple(alone) != (cx, cy) and alone[0] in xs and alone[1] in ys:
        za = float(Zc[ys.index(alone[1]), xs.index(alone[0])])
        data.append({"type": "scatter3d", "mode": "markers+text", "x": [alone[0]], "y": [alone[1]], "z": [za],
                     "text": ["điểm thấp nhất"], "name": "thấp nhất nếu tìm riêng",
                     "marker": {"size": 5, "color": "#000000", "symbol": "x"}})
    sc = _scene("x (cột)", "y (hàng)", "điểm", aspect="manual", aspectratio={"x": 1, "y": 1, "z": 0.6},
                eye=(1.4, -1.6, 1.0))
    sc["yaxis"] = {**sc["yaxis"], "autorange": "reversed"}
    return _fig(data, title=f"Bản đồ điểm của {name} (thấp = giống)", height=420, scene=sc)


def part_hists(feats):
    """Histogram LBP uniform 59 bin của từng bộ phận (đường), so sánh kết cấu các vùng."""
    data = [{"type": "scatter", "mode": "lines", "x": list(range(59)), "y": _l(f["hist"]), "name": n,
             "line": {"color": PART_HEX[n], "width": 2}} for n, f in feats.items()]
    return _fig(data, height=280, xaxis={"title": {"text": "bin LBP uniform (58 = không uniform)"}},
                yaxis={"title": {"text": "tần suất"}}, margin={"l": 50, "r": 10, "t": 10, "b": 40},
                legend={"orientation": "h", "y": 1.15})


def part_accuracy_bars(acc):
    names = list(acc)
    cols = [PART_HEX.get(n, "#333333") for n in names]
    return _fig([{"type": "bar", "x": names, "y": [acc[n] for n in names], "marker": {"color": cols},
                  "text": [f"{acc[n] * 100:.1f}%" for n in names], "textposition": "outside"}],
                height=280, yaxis={"title": {"text": "accuracy (80 ảnh giữ lại)"}, "range": [0, 1.1]},
                margin={"l": 50, "r": 10, "t": 10, "b": 40})


def part_geometry_3d(found, img):
    """Khuôn mặt như bề mặt 3D (mức xám) với 4 bộ phận nổi lên thành điểm và tam giác mắt–mắt–miệng."""
    z = np.asarray(img, float)[::2, ::2]
    data = [{"type": "surface", "z": _l(z), "x": list(range(0, z.shape[1] * 2, 2)), "y": list(range(0, z.shape[0] * 2, 2)),
             "colorscale": "Gray", "showscale": False, "opacity": 0.95, "hoverinfo": "skip"}]
    pts = {n: found[n]["center"] for n in PART_HEX}
    top = 270
    for n, (x, y) in pts.items():
        data.append({"type": "scatter3d", "mode": "markers+text", "x": [x], "y": [y], "z": [top], "text": [n],
                     "name": n, "marker": {"size": 7, "color": PART_HEX[n]}})
        data.append({"type": "scatter3d", "mode": "lines", "x": [x, x], "y": [y, y], "z": [float(img[y, x]), top],
                     "line": {"color": PART_HEX[n], "width": 4}, "showlegend": False, "hoverinfo": "skip"})
    tri = [pts["mắt trái"], pts["mắt phải"], pts["miệng"], pts["mắt trái"]]
    data.append({"type": "scatter3d", "mode": "lines", "x": [p[0] for p in tri], "y": [p[1] for p in tri],
                 "z": [top] * 4, "line": {"color": "#000000", "width": 3, "dash": "dash"}, "name": "tam giác mắt–miệng"})
    sc = _scene("x", "y", "mức xám", aspect="manual", aspectratio={"x": 0.82, "y": 1, "z": 0.5}, eye=(0.2, -1.4, 1.6))
    sc["yaxis"] = {**sc["yaxis"], "autorange": "reversed"}
    return _fig(data, title="Vị trí 4 bộ phận trên địa hình khuôn mặt", height=460, scene=sc)


# ======================================================== Không gian đặc trưng (4.2)
def embedding_fig(Z, labels, title, axis_prefix="trục"):
    """Kết quả chiếu 2D (scatter thường) hoặc 3D (xoay được), mỗi người một màu."""
    Z, labels = np.asarray(Z, float), np.asarray(labels)
    if Z.shape[1] >= 3:
        return _fig(_people_traces(Z[:, :3], labels, size=5), title=title, height=560,
                    scene=_scene(f"{axis_prefix} 1", f"{axis_prefix} 2", f"{axis_prefix} 3"))
    data = []
    for c in np.unique(labels):
        m = labels == c
        data.append({"type": "scatter", "mode": "markers", "x": _l(Z[m, 0]), "y": _l(Z[m, 1]),
                     "name": f"Người {int(c) + 1}", "marker": {"size": 8, "color": person_color(int(c))},
                     "hovertemplate": f"Người {int(c) + 1}<extra></extra>"})
    return _fig(data, title=title, height=520, xaxis={"title": {"text": f"{axis_prefix} 1"}, "zeroline": False},
                yaxis={"title": {"text": f"{axis_prefix} 2"}, "zeroline": False, "scaleanchor": "x"},
                legend={"itemsizing": "constant"})


def embedding_bars(rows, key):
    """Cột so sánh một độ đo giữa các phương pháp, nhóm theo đặc trưng."""
    data = []
    feats = list(dict.fromkeys(r["Đặc trưng"] for r in rows))
    methods = list(dict.fromkeys(r["Phương pháp"] for r in rows))
    for i, m in enumerate(methods):
        ys = [next((r[key] for r in rows if r["Đặc trưng"] == f and r["Phương pháp"] == m), None) for f in feats]
        data.append({"type": "bar", "name": m, "x": feats, "y": ys, "marker": {"color": QUAL[i]},
                     "text": ["" if v is None else f"{v:.2f}" for v in ys], "textposition": "outside"})
    return _fig(data, height=320, barmode="group", yaxis={"title": {"text": key}},
                margin={"l": 50, "r": 10, "t": 20, "b": 40}, legend={"orientation": "h", "y": 1.15})
