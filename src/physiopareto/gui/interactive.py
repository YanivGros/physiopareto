"""Plotly versions of the figures, for the app's screen only. No streamlit here.

    fig, caption = interactive.draw("polytope", cfg, res)

Each function gets (cfg, res) and `m`, the matplotlib figure of the same name, and returns a Plotly
figure and a note for the caption. Captions, titles, axis labels and, for the heatmaps, histograms
and line plots, the drawn values are read from `m`, so the two versions cannot disagree. The
matplotlib figures are the ones exported: a Plotly figure of the rows carries one record per person
and is never written to a file. Hover shows a row's position in the loaded table and the plotted
values, nothing else.
"""

import html
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.colors import to_hex
from matplotlib.patches import Rectangle
from plotly.subplots import make_subplots

import physiopareto as pp
from physiopareto.gui import figures as fg
from physiopareto.gui import pipeline as pl

# More rows than this: a random subsample is drawn, and the caption says so. WebGL draws more points
# but always on top of lines and labels, so only the plain scatter, with nothing over it, uses it.
MAX_POINTS = 10_000
MAX_WEBGL = 50_000
GL_POINTS = 2_000          # a plain scatter of more points than this uses WebGL
PX = 170                   # screen pixels per inch of the matplotlib figure
# no "Share chart" button: it uploads the chart, with every row in it, to Plotly's cloud
CONFIG = {"displaylogo": False, "showSendToCloud": False, "plotlyServerURL": "",
          "modeBarButtonsToRemove": ["select2d", "lasso2d", "sendChartToCloud"]}
CLOUD, MUTED = to_hex(pp.plot.CLOUD), to_hex(pp.plot.MUTED)
DASH = {"--": "dash", ":": "dot", "-.": "dashdot"}
ONE = dict(row=1, col=1)


# ---- shared pieces --------------------------------------------------------------------------


def _t(s) -> str:
    """Text for Plotly, which reads HTML: names escaped, the figures' few math labels translated."""
    s = html.escape(str(s), quote=False)
    return s.replace("$^2$", "<sup>2</sup>").replace("$-\\log_{10}$", "\u2212log<sub>10</sub>").replace("\n", "<br>")


def _style(fig, width: float, height: float, legend: str | None = None):
    """The shared look. `legend`: None, "right", or "bottom" (a row under the figure)."""
    fig.update_layout(template="simple_white", width=int(width), height=int(height + 45 * (legend == "bottom")),
                      margin=dict(l=60, r=20, t=50, b=55 + 45 * (legend == "bottom")), hovermode="closest",
                      font=dict(family="Helvetica, Arial, sans-serif", size=13, color="#222"),
                      showlegend=legend is not None, legend=dict(itemsizing="constant"))
    if legend == "bottom":
        fig.update_layout(legend=dict(orientation="h", yref="container", y=0, yanchor="bottom",
                                      x=0.5, xanchor="center"))
    fig.update_annotations(font_size=15)
    return fig


def _panels(m, axs, legend: str | None = None, **kw):
    """One row of panels with the titles, axis labels and size of matplotlib axes."""
    fig = make_subplots(1, len(axs), subplot_titles=[_t(a.get_title()) for a in axs], **kw)
    for j, a in enumerate(axs):
        fig.update_xaxes(title_text=_t(a.get_xlabel()), row=1, col=j + 1)
        fig.update_yaxes(title_text=_t(a.get_ylabel()), row=1, col=j + 1)
    w, h = m.get_size_inches() * PX
    return _style(fig, w, h, legend)


def _integer_x(fig, axs):
    """Ticks at the whole numbers matplotlib ticks (k, bins, components)."""
    for j, a in enumerate(axs):
        fig.update_xaxes(tickvals=list(a.get_xticks()), row=1, col=j + 1)


def _lines(fig, ax, hover: str, col: int = 1, row: int = 1):
    """The lines of a matplotlib axes as traces: colour, dash, markers and legend label. Lines
    with neither markers nor a label carry no hover; one name in several panels is one legend entry."""
    seen = {t.name for t in fig.data}
    for ln in ax.lines:
        x, y = (np.asarray(v, dtype=float) for v in (ln.get_xdata(), ln.get_ydata()))
        look = dict(color=to_hex(ln.get_color()), width=2.5 * ln.get_linewidth(), dash=DASH.get(ln.get_linestyle(), "solid"))
        if ln.get_transform() != ax.transData:                 # axvline, axhline
            fig.add_vline(x=x[0], line=look, row=row, col=col) if x[0] == x[1] else \
                fig.add_hline(y=y[0], line=look, row=row, col=col)
            if not ln.get_label().startswith("_"):
                fig.add_trace(_legend_entry(_t(ln.get_label()), "", mode="lines", line=look), row=row, col=col)
            continue
        label = ln.get_label()
        named = not label.startswith("_")
        marked = ln.get_marker() not in ("None", None, "", " ")
        drawn = ln.get_linestyle() not in ("None", None, "", " ")
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="+".join(["lines"] * drawn + ["markers"] * marked), line=look,
            name=_t(label) if named else None, showlegend=named and _t(label) not in seen,
            legendgroup=_t(label) if named else None,
            marker=dict(color=to_hex(ln.get_markerfacecolor()), size=2.2 * ln.get_markersize(),
                        line=dict(color=to_hex(ln.get_markeredgecolor()), width=1)) if marked else None,
            hovertemplate=hover + "<extra></extra>" if named or marked else None,
            hoverinfo=None if named or marked else "skip"), row=row, col=col)
        seen.add(_t(label))


def _bars(ax, name: str, what: str = "rows") -> go.Bar:
    """The bars of a matplotlib histogram."""
    r = np.array([(p.get_x(), p.get_width(), p.get_height()) for p in ax.patches if isinstance(p, Rectangle)])
    return go.Bar(x=r[:, 0] + r[:, 1] / 2, y=r[:, 2], width=r[:, 1], name=name, customdata=np.c_[r[:, 0], r[:, :2].sum(1)],
                  marker=dict(color=to_hex(ax.patches[0].get_facecolor()), line=dict(color="white", width=0.5)),
                  hovertemplate="%{customdata[0]:.3g} to %{customdata[1]:.3g}<br>%{y} " + what + "<extra></extra>")


def _heatmap(m, hover: str):
    """A matplotlib heatmap (imshow with a text per cell) with the same order, values and labels."""
    ax = m.axes[0]
    im = ax.images[0]
    z = np.ma.filled(np.ma.asarray(im.get_array(), dtype=float), np.nan)
    cols = [_t(t.get_text()) for t in ax.get_xticklabels()]
    rows = [_t(t.get_text()) for t in ax.get_yticklabels()]
    text = np.full(z.shape, "", dtype=object)
    for t in ax.texts:
        j, i = (round(v) for v in t.get_position())
        text[i, j] = "<b>%s</b>" % t.get_text() if t.get_fontweight() == "bold" else t.get_text()
    where = [["%s, %s" % (r, c.replace("<br>", " ")) for c in cols] for r in rows]
    fig = _panels(m, [ax])
    fig.add_trace(go.Heatmap(
        z=z, text=text, texttemplate="%{text}", customdata=where, colorscale="RdBu_r", hoverongaps=False,
        zmin=im.norm.vmin, zmax=im.norm.vmax,
        colorbar=dict(title=dict(text=_t(m.axes[1].get_ylabel()), side="right"), outlinewidth=0, thickness=14),
        hovertemplate="%{customdata}<br>" + hover + "<extra></extra>"), **ONE)
    top = ax.xaxis.get_ticks_position() == "top"
    fig.update_xaxes(tickvals=list(range(len(cols))), ticktext=cols, side="top" if top else "bottom", ticks="",
                     showline=False, tickangle=0 if top else -45)
    fig.update_yaxes(tickvals=list(range(len(rows))), ticktext=rows, autorange="reversed", ticks="",
                     showline=False, automargin=True)
    if top:                                   # the title clears the column labels
        fig.update_annotations(yshift=40)
        fig.update_layout(margin_t=90, height=fig.layout.height + 40)
    return fig


def _shown(n: int, most: int | None = None) -> tuple[np.ndarray, str]:
    """The rows to draw, and what to add to the caption when that is not all of them."""
    most = MAX_POINTS if most is None else most
    if n <= most:
        return np.arange(n), ""
    keep = np.sort(np.random.default_rng(0).choice(n, most, replace=False))
    return keep, " A random %d of the %d rows are drawn; every number uses all of them." % (most, n)


def _cloud(S: np.ndarray, rows: np.ndarray, names, color=CLOUD, name: str = "Rows", webgl: bool = False, **kw):
    """The rows as points: two columns of S, named `names` in the hover."""
    kind = go.Scattergl if webgl else go.Scatter
    marker = dict(color=color, size=4) | kw.pop("marker", {})
    return kind(x=S[:, 0], y=S[:, 1], mode="markers", name=name, customdata=rows, marker=marker,
                hovertemplate="row %%{customdata}<br>%s %%{x:.3g}<br>%s %%{y:.3g}<extra></extra>" % tuple(names), **kw)


def _values(v, label: str) -> dict:
    """Marker settings that colour points by a number, with a colour bar."""
    return dict(color=v, colorscale="Viridis", showscale=True,
                colorbar=dict(title=dict(text=label, side="right"), outlinewidth=0, thickness=14))


def _row_parts(rc, keep: np.ndarray) -> list:
    """The rows `keep`, split into the traces a `figures.RowColor` needs: (rows, name, marker, hover
    text or None). No colour: one grey trace. Rows without a value come first, under the others."""
    if rc is None:
        return [(keep, "Rows", dict(color=CLOUD), None)]
    label, gone = _t(rc.label), rc.missing[keep]
    parts = []
    if gone.any():
        name = "no value" if rc.values is not None else "other or missing"
        parts.append((keep[gone], name, dict(color=CLOUD), ["%s: %s" % (label, name)] * int(gone.sum())))
    if rc.values is not None:
        at = keep[~gone]
        marker = _values(rc.values[at], label) | dict(cmin=np.nanmin(rc.values), cmax=np.nanmax(rc.values))
        return parts + [(at, "Rows", marker, ["%s: %.4g" % (label, v) for v in rc.values[at]])]
    for i, (entry, color) in enumerate(rc.levels):
        at = keep[rc.codes[keep] == i]
        parts.append((at, _t(entry), dict(color=to_hex(color)), ["%s: %s" % (label, _t(entry.rsplit(" (", 1)[0]))] * len(at)))
    return parts


def _colored(trace, text):
    """The trace with one more hover line, the value a row is coloured by."""
    if text is None:
        return trace
    return trace.update(text=text, hovertemplate=trace.hovertemplate.replace("<extra>", "<br>%{text}<extra>"))


def _joined(segments) -> tuple[list, list]:
    """Several lines as one trace: x and y with a gap after each line."""
    x, y = [], []
    for s in segments:
        x += [*s[:, 0], None]
        y += [*s[:, 1], None]
    return x, y


def _ellipse(P: np.ndarray, level: float) -> np.ndarray:
    """Outline of the `level` coverage ellipse of a 2-D Gaussian fitted to P (as `plot._ellipse`)."""
    from scipy.stats import chi2

    w, U = np.linalg.eigh(np.cov(P.T))
    t = np.linspace(0, 2 * np.pi, 73)
    half = np.sqrt(chi2.ppf(level, 2) * np.clip(w, 0, None))
    return P.mean(0) + (np.c_[np.cos(t), np.sin(t)] * half) @ U.T


def _side(u) -> str:
    """Plotly's text position for a label pushed outwards along u."""
    v = "top" if u[1] > 0.4 else "bottom" if u[1] < -0.4 else "middle"
    h = "right" if u[0] > 0.4 else "left" if u[0] < -0.4 else "center"
    return "%s %s" % (v, h if (v, h) != ("middle", "center") else "right")


def _arrows(X, pc, pcs, S, features) -> list:
    """Feature directions: the arrows and their labels, hidden together by one legend entry. The
    labels are a trace of their own: on the gapped line trace the browser drops some of them."""
    T, groups = pp.plot.arrow_layout(X, pc, pcs, S)
    R = pp.plot.feature_correlations(X, pc)[:, list(pcs)]
    label = {max(g, key=lambda i: np.hypot(*T[i])): "<br>".join(_t(features[i]) for i in g) for g in groups}
    x, y, size, hover = [], [], [], []
    for i, tip in enumerate(T):
        x += [0, tip[0], None]
        y += [0, tip[1], None]
        size += [0, 10, 0]
        hover += ["", "%s<br>r = %.2f with PC%d<br>r = %.2f with PC%d"
                  % (_t(features[i]), R[i, 0], pcs[0] + 1, R[i, 1], pcs[1] + 1), ""]
    grey = to_hex(pp.plot.MUTED)
    tips = T[list(label)]
    return [
        go.Scatter(x=x, y=y, mode="lines+markers", name="Feature directions", legendgroup="arrows",
                   line=dict(color=grey, width=1), hovertext=hover, hovertemplate="%{hovertext}<extra></extra>",
                   marker=dict(symbol="arrow", angleref="previous", size=size, color=grey), cliponaxis=False),
        go.Scatter(x=tips[:, 0], y=tips[:, 1], mode="text", text=list(label.values()), legendgroup="arrows",
                   showlegend=False, textposition=[_side(t / max(np.hypot(*t), 1e-12)) for t in tips],
                   textfont=dict(color=grey, size=11), hoverinfo="skip", cliponaxis=False)]


def _add_arrows(fig, X, pc, pcs, S, features) -> None:
    """The arrows, and an x axis wide enough that their labels stay inside it in a narrow column."""
    arrows = _arrows(X, pc, pcs, S, features)
    fig.add_traces(arrows)
    labels = arrows[1]
    need = [6.5 * max(len(line) for line in t.split("<br>")) / 280 for t in labels.text]     # share of a 280 px axis
    lo, hi = np.nanmin(S[:, 0]), np.nanmax(S[:, 0])
    for _ in range(5):          # a wider axis makes the labels wider in its units
        span = hi - lo
        for x, w, side in zip(labels.x, need, labels.textposition):
            left, right = {"left": (1, 0), "right": (0, 1)}.get(side.split()[1], (0.5, 0.5))
            lo, hi = min(lo, x - left * w * span), max(hi, x + right * w * span)
    fig.update_xaxes(autorangeoptions_include=[lo, hi])


def _legend_entry(name: str, group: str, **kw) -> go.Scatter:
    """A neutral legend entry for a group of traces drawn in the archetypes' colours."""
    return go.Scatter(x=[None], y=[None], name=name, legendgroup=group, **kw)


def _outward(P: np.ndarray) -> np.ndarray:
    """Unit vectors from the centre of the corners P to each corner."""
    out = P - P.mean(axis=0)
    return out / np.maximum(np.hypot(*out.T), 1e-12)[:, None]


def polytope(cfg, res, m):
    prep, fit = res["prep"], res["fit"]
    Z, boot = fg._feature_Z(res)
    pcs = tuple(cfg["view"]["pcs"])
    names = ["PC%d" % (i + 1) for i in pcs]
    pc = pp.pca(prep.X)
    plane = pp.plot.pc_plane(prep.X, pc, pcs)
    S = pc.scores[:, list(pcs)]
    colors = [to_hex(c) for c in pp.plot._colors(None, fit.k)]
    keep, note = _shown(len(S))

    rc, rows = fg.row_color(cfg, res), np.asarray(prep.rows)
    fig = go.Figure([_colored(_cloud(S[at], rows[at], names, name=name, marker=marker), text)
                     for at, name, marker, text in _row_parts(rc, keep)])
    if len(prep.features) <= 12:
        _add_arrows(fig, prep.X, pc, pcs, S, prep.features)
    P = plane(Z)
    if boot is not None:
        boot = boot[np.isfinite(boot).all(axis=(1, 2))]
    if boot is not None and len(boot):
        B = [plane(boot[:, j]) for j in range(fit.k)]
        fig.add_trace(go.Scatter(
            x=np.concatenate(B)[:, 0], y=np.concatenate(B)[:, 1], mode="markers",
            legendgroup="refits", showlegend=False, text=np.repeat(["A%d" % j for j in range(fit.k)], len(boot)),
            marker=dict(color=np.repeat(colors, len(boot)), size=5, opacity=0.45),
            hovertemplate="%{text}, one refit<br>" + "%s %%{x:.2f}<br>%s %%{y:.2f}<extra></extra>" % tuple(names)))
        fig.add_trace(_legend_entry("Bootstrap refits (%d)" % len(boot), "refits", mode="markers",
                                    marker=dict(color="#737373", size=5, opacity=0.6)))
        if len(boot) > 2:
            for j in range(fit.k):
                E = _ellipse(B[j], 0.95)
                fig.add_trace(go.Scatter(x=E[:, 0], y=E[:, 1], mode="lines", line=dict(color=colors[j], width=1.5),
                                         legendgroup="ellipse", showlegend=False, hoverinfo="skip"))
            fig.add_trace(_legend_entry("95% ellipse of the refits", "ellipse", mode="lines",
                                        line=dict(color="#404040", width=1.5)))
    x, y = _joined([P[[i, j]] for i in range(fit.k) for j in range(i + 1, fit.k)])
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color="black", width=1.5), name="Polytope",
                             legendgroup="polytope", hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=P[:, 0], y=P[:, 1], mode="markers+text", legendgroup="polytope", showlegend=False, cliponaxis=False,
        text=["<b>A%d</b>" % j for j in range(fit.k)], textposition=[_side(u) for u in _outward(P)],
        textfont=dict(color=colors, size=15), marker=dict(color=colors, size=11, line=dict(color="black", width=1)),
        hovertemplate="%{text}<br>" + "%s %%{x:.2f}<br>%s %%{y:.2f}<extra></extra>" % tuple(names)))
    ax = m.axes[0]
    fig.update_layout(title=dict(text=ax.get_title(), font_size=15), xaxis_title=ax.get_xlabel(), yaxis_title=ax.get_ylabel())
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    # a colour bar takes the place of the legend on the right
    return _style(fig, 720, 560, "bottom" if rc is not None and rc.values is not None else "right"), note


def glance_pca(cfg, res, m):
    g, ax = res["glance"], m.axes[0]
    S = g["pca"].scores[:, :2]
    keep, note = _shown(len(S))
    fig = go.Figure(_cloud(S[keep], np.asarray(g["rows"])[keep], ["PC1", "PC2"]))
    if len(g["features"]) <= 12:
        _add_arrows(fig, g["X"], g["pca"], (0, 1), S, g["features"])
    fig.update_layout(title=dict(text=ax.get_title(), font_size=15), xaxis_title=ax.get_xlabel(), yaxis_title=ax.get_ylabel())
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    w, h = m.get_size_inches() * PX
    return _style(fig, w, h, "bottom"), note


def pc_grid(cfg, res, m):
    prep, fit = res["prep"], res["fit"]
    k = fit.k
    pc = pp.pca(prep.X)
    n = int(len(m.axes) ** 0.5)          # a colour bar can follow the panels
    axs = np.array(m.axes[:n * n]).reshape(n, n)
    rc = fg.row_color(cfg, res)
    Z, boot = fg._feature_Z(res)
    plane = pp.plot.pc_plane(prep.X, pc, tuple(range(n)))
    P, S = plane(Z), pc.scores[:, :n]
    B = None if boot is None else plane(boot[np.isfinite(boot).all(axis=(1, 2))])
    colors = [to_hex(c) for c in pp.plot._colors(None, k)]
    keep, note = _shown(len(S), 2 * MAX_POINTS // (n * (n - 1) // 2))      # each row is drawn in every panel
    rows, parts = np.asarray(prep.rows), _row_parts(rc, keep)
    fig = make_subplots(n, n, horizontal_spacing=0.03, vertical_spacing=0.03,
                        specs=[[{} if c <= r else None for c in range(n)] for r in range(n)])
    edges = [(i, j) for i in range(k) for j in range(i + 1, k)]
    for r in range(n):
        for c in range(r + 1):
            at, ax = dict(row=r + 1, col=c + 1), axs[r, c]
            fig.update_xaxes(range=ax.get_xlim(), matches=None if r == n - 1 else fig.get_subplot(n, c + 1).xaxis.plotly_name.replace("axis", ""),
                             showticklabels=r == n - 1, title_text=ax.get_xlabel(), **at)
            if r == c:
                fig.add_trace(_bars(ax, "Rows").update(legendgroup="Rows", showlegend=False), **at)
                top = 0.25 * ax.get_ylim()[1]
                for j in range(k):
                    fig.add_trace(go.Scatter(x=[P[j, c]] * 2, y=[0, top], mode="lines", line=dict(color=colors[j], width=3),
                                             legendgroup="polytope", showlegend=False, name="A%d" % j,
                                             hovertemplate="A%d<br>PC%d %%{x:.2f}<extra></extra>" % (j, c + 1)), **at)
                fig.update_yaxes(showticklabels=False, ticks="", showline=False, **at)
                continue
            fig.update_yaxes(range=ax.get_ylim(), showticklabels=c == 0, title_text=ax.get_ylabel(),
                             matches=None if c == 0 else fig.get_subplot(r + 1, 1).yaxis.plotly_name.replace("axis", ""), **at)
            names = ["PC%d" % (c + 1), "PC%d" % (r + 1)]
            first = (r, c) == (1, 0)
            for of, name, marker, text in parts:
                marker = marker | dict(size=3) | (dict(showscale=first) if "showscale" in marker else {})
                fig.add_trace(_colored(_cloud(S[of][:, [c, r]], rows[of], names, name=name, marker=marker,
                                              legendgroup=name, showlegend=first), text), **at)
            if B is not None and len(B):
                fig.add_trace(go.Scatter(x=B[:, :, c].T.ravel(), y=B[:, :, r].T.ravel(), mode="markers", legendgroup="refits",
                                         showlegend=False, hoverinfo="skip",
                                         marker=dict(color=np.repeat(colors, len(B)), size=4, opacity=0.45)), **at)
                if first:
                    fig.add_trace(_legend_entry("Bootstrap refits (%d)" % len(B), "refits", mode="markers",
                                                marker=dict(color="#737373", size=5, opacity=0.6)), **at)
            x, y = _joined([P[[i, j]][:, [c, r]] for i, j in edges])
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color="black", width=1.5), name="Polytope",
                                     legendgroup="polytope", showlegend=first, hoverinfo="skip"), **at)
            fig.add_trace(go.Scatter(
                x=P[:, c], y=P[:, r], mode="markers+text" if first else "markers", legendgroup="polytope", showlegend=False,
                text=["<b>A%d</b>" % j for j in range(k)], textposition=[_side(u) for u in _outward(P[:, [c, r]])],
                textfont=dict(color=colors, size=13), marker=dict(color=colors, size=8, line=dict(color="black", width=1)),
                hovertemplate="%{text}<br>" + "%s %%{x:.2f}<br>%s %%{y:.2f}<extra></extra>" % tuple(names)), **at)
    w, h = m.get_size_inches() * PX
    return _style(fig, w * 1.15, h, "bottom"), note


def correlations(cfg, res, m):
    fig = _heatmap(m, "r = %{z:.3f}")
    for p in m.axes[0].patches:                               # the outlined pairs
        x, y = p.get_xy()
        fig.add_shape(type="rect", x0=x, x1=x + 1, y0=y, y1=y + 1, line=dict(color="black", width=2), **ONE)
    return fig, ""


def loadings(cfg, res, m):
    return _heatmap(m, "r = %{z:.3f}"), ""


def enrichment_heatmap(cfg, res, m):
    stats = res["enrich"]["stats"]
    fig = _heatmap(m, "effect %{text}<br>signed −log<sub>10</sub> adjusted P %{z:.2f}")
    n_ctrl = len(stats.loc[stats["is_control"], ["variable", "level"]].drop_duplicates())
    if n_ctrl:
        fig.add_hline(y=len(m.axes[0].get_yticks()) - n_ctrl - 0.5, line=dict(color="black", width=1))
    return fig, ""


def scree(cfg, res, m):
    fig = _panels(m, m.axes, "bottom")
    _lines(fig, m.axes[0], "PC%{x}<br>%{y:.1f}% of variance")
    _integer_x(fig, m.axes)
    fig.update_yaxes(rangemode="tozero")
    return fig, ""


def pursuit_path(cfg, res, m):
    ax = m.axes[0]
    fig = _panels(m, [ax])
    _lines(fig, ax, "outside %{x:.2f}%<br>kept %{y:.1f}%")
    at = np.array([t.xy for t in ax.texts])
    fig.add_trace(go.Scatter(x=at[:, 0], y=at[:, 1], mode="text", text=["\u2002" + t.get_text() for t in ax.texts],
                             textposition="top right", textfont=dict(color=MUTED), hoverinfo="skip"), **ONE)
    fig.update_xaxes(range=ax.get_xlim())
    fig.update_yaxes(range=ax.get_ylim())
    return fig, ""


def k_diagnostics(cfg, res, m):
    fig = _panels(m, m.axes, "bottom", horizontal_spacing=0.08)
    for j, ax in enumerate(m.axes):
        _lines(fig, ax, "k = %{x}<br>%{y:.4g}", j + 1)
    _integer_x(fig, m.axes)
    return fig, ""


def t_ratio(cfg, res, m):
    ax = m.axes[0]
    fig = _panels(m, [ax], "bottom")
    bars = _bars(ax, next(_t(s) for s in ax.get_legend_handles_labels()[1] if s != "Data"), "shuffles")
    fig.add_trace(bars, **ONE)
    obs = [ln.get_xdata()[0] for ln in ax.lines]
    x, y = _joined([np.array([[t, 0], [t, 1.05 * max(bars.y)]]) for t in obs])
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="Data" if len(obs) == 1 else "Data (%d draws)" % len(obs),
                             line=dict(color=to_hex("C1"), width=3), hovertemplate="data: t-ratio %{x:.3f}<extra></extra>"), **ONE)
    return fig, ""


def archetype_bars(cfg, res, m):
    t = pl.tables(res)
    k = res["fit"].k
    axs = m.axes[:k]
    names = [_t(f) for f in t["z"].columns]
    fig = _panels(m, axs, shared_yaxes=True, horizontal_spacing=0.04)
    for j in range(k):
        at, c = dict(row=1, col=j + 1), to_hex("C%d" % (j % 10))
        fig.layout.annotations[j].update(text="<b>A%d</b>" % j, font_color=c)
        v = t["z"].to_numpy(dtype=float)[j]
        hover = "%{y}<br>%{x:.2f} SD"
        extra = None
        if "lo" in t:
            lo, hi = np.asarray(t["lo"], dtype=float)[j], np.asarray(t["hi"], dtype=float)[j]
            extra = np.c_[lo, hi]
            hover += "<br>95% of refits: %{customdata[0]:.2f} to %{customdata[1]:.2f}"
        fig.add_trace(go.Bar(x=v, y=names, orientation="h", marker_color=c, width=0.7, customdata=extra,
                             hovertemplate=hover + "<extra>A%d</extra>" % j), **at)
        if extra is not None:                  # drawn where it lies, also when the bar's end is outside it
            fig.add_trace(go.Scatter(x=(lo + hi) / 2, y=names, mode="markers", marker=dict(size=1, color="black"), hoverinfo="skip",
                                     error_x=dict(array=(hi - lo) / 2, color="black", thickness=1.2, width=3)), **at)
        fig.add_vline(x=0, line=dict(color="black", width=1), **at)
        fig.update_xaxes(range=axs[j].get_xlim(), **at)
    fig.update_yaxes(autorange="reversed", ticks="", showline=False, automargin=True)
    return fig, ""


def archetype_units(cfg, res, m):
    t, cohort = pl.tables(res), pl.cohort_of(res)
    units = t["units"]
    feats, k = list(units.columns), len(units)
    d = len(feats)
    height = 62 * d + 110
    fig = make_subplots(d, 1, vertical_spacing=min(34 / (height - 150), 0.9 / max(d - 1, 1)))
    y = np.zeros(k) if "ulo" not in t or k == 1 else np.linspace(0.22, -0.22, k)
    for i, f in enumerate(feats):
        at, first = dict(row=i + 1, col=1), i == 0
        v = pd.to_numeric(cohort[f], errors="coerce").dropna().to_numpy()
        q = np.percentile(v, [5, 25, 50, 75, 95])
        for x, w in ((q[[0, 4]], 2), (q[[1, 3]], 10)):
            fig.add_trace(go.Scatter(x=x, y=[0, 0], mode="lines", line=dict(color=CLOUD, width=w), hoverinfo="skip",
                                     legendgroup="cohort", showlegend=first and w == 10,
                                     name="Cohort: 25-75th (box), 5-95th percentile"), **at)
        fig.add_trace(go.Scatter(x=[q[2]], y=[0], mode="markers", legendgroup="cohort", showlegend=False, customdata=[q],
                                 marker=dict(symbol="line-ns", size=12, line=dict(color="#737373", width=2)),
                                 hovertemplate="cohort<br>median %{x:.4g}<br>25-75th: %{customdata[1]:.4g} to %{customdata[3]:.4g}"
                                 "<br>5-95th: %{customdata[0]:.4g} to %{customdata[4]:.4g}<extra></extra>"), **at)
        for j in range(k):
            c, a = to_hex("C%d" % (j % 10)), float(units[f].iloc[j])
            hover = "A%d<br>%%{x:.4g}" % j
            if "ulo" in t:
                lo, hi = float(t["ulo"][f].iloc[j]), float(t["uhi"][f].iloc[j])
                hover += "<br>95%% of refits: %.4g to %.4g" % (lo, hi)
                fig.add_trace(go.Scatter(x=[lo, hi], y=[y[j]] * 2, mode="lines", line=dict(color=c, width=3), hoverinfo="skip",
                                         legendgroup="A%d" % j, showlegend=False), **at)
            fig.add_trace(go.Scatter(x=[a], y=[y[j]], mode="markers", name="A%d" % j, legendgroup="A%d" % j, showlegend=first,
                                     marker=dict(color=c, size=10, line=dict(color="black", width=1)),
                                     hovertemplate=hover + "<extra></extra>"), **at)
        fig.update_yaxes(range=[-0.6, 0.6], tickvals=[0], ticktext=[_t(f)], ticks="", showline=False, automargin=True, **at)
    fig.update_layout(title=dict(text=m.axes[0].get_title(), font_size=15))
    fig.update_xaxes(nticks=6)
    return _style(fig, m.get_size_inches()[0] * PX, height, "bottom"), ""


def _simplex(fig, corners: np.ndarray, colors, col: int = 1):
    """Outline and corner labels of the simplex, on equal axes that are not drawn."""
    at = dict(row=1, col=col)
    ring = np.vstack([corners, corners[:1]])
    fig.add_trace(go.Scatter(x=ring[:, 0], y=ring[:, 1], mode="lines", line=dict(color="black", width=1), hoverinfo="skip",
                             showlegend=False), **at)
    fig.add_trace(go.Scatter(x=corners[:, 0], y=corners[:, 1], mode="text", text=["<b>A%d</b>" % j for j in range(len(corners))],
                             textposition=[_side(u) for u in corners], textfont=dict(color=colors, size=15),
                             hoverinfo="skip", showlegend=False, cliponaxis=False), **at)
    fig.update_xaxes(visible=False, range=[-1.15, 1.15], **at)
    fig.update_yaxes(visible=False, range=[-1.0, 1.2], scaleanchor="x" if col == 1 else "x%d" % col, scaleratio=1, **at)


def _weights(P: np.ndarray, A: np.ndarray, rows, color, name: str = "Rows", **marker):
    """Rows on the simplex; hover gives the weights."""
    data = [np.asarray(rows)] + list(A.T)
    hover = "row %{customdata[0]}<br>" + "<br>".join("A%d %%{customdata[%d]:.0%%}" % (j, j + 1) for j in range(A.shape[1]))
    return go.Scatter(x=P[:, 0], y=P[:, 1], mode="markers", name=name, customdata=np.column_stack(data),
                marker=dict(color=color, size=4) | marker, hovertemplate=hover + "<extra></extra>")


def simplex(cfg, res, m):
    A = res["fit"].A
    P, corners = pp.read.simplex_layout(A)
    keep, note = _shown(len(A))
    rows, rc = np.asarray(res["prep"].rows), fg.row_color(cfg, res)
    fig = _panels(m, m.axes[:1], "bottom" if rc is not None and rc.values is None else None)
    for at, name, marker, text in _row_parts(rc, keep):
        fig.add_trace(_colored(_weights(P[at], A[at], rows[at], name=name, **marker), text), **ONE)
    _simplex(fig, corners, [to_hex("C%d" % (j % 10)) for j in range(len(corners))])
    fig.update_layout(height=fig.layout.height + 90)
    return fig, note


def projection(cfg, res, m):
    p = res["project"]
    placed, groups = p["placed"], np.asarray(p["groups"]).astype(str)
    fig = _panels(m, m.axes[:2], "bottom", horizontal_spacing=0.08)
    P, corners = pp.read.simplex_layout(p["A_ref"])
    keep, note = _shown(len(P))
    fig.add_trace(_weights(P[keep], p["A_ref"][keep], np.asarray(res["prep"].rows)[keep], CLOUD, "reference")
                  .update(legendgroup="reference", showlegend=False), **ONE)
    levels = sorted(pd.unique(groups))
    edges = np.array([(b.get_x(), b.get_x() + b.get_width()) for b in m.axes[1].patches if isinstance(b, Rectangle)])
    edges = np.append(edges[:, 0], edges[-1, 1])
    parts = [("reference", p["out_ref"], CLOUD)]
    for i, g in enumerate(levels):
        at, c = np.flatnonzero(groups == g), to_hex("C%d" % (i % 10))
        keep, more = _shown(len(at))
        note = note or more
        at = at[keep]
        fig.add_trace(_weights(placed["A"][at] @ corners, placed["A"][at], np.asarray(placed["rows"])[at], c, _t(g), opacity=0.6)
                      .update(legendgroup=g, showlegend=False), **ONE)
        parts.append((g, placed["outside"][groups == g], c))
    _simplex(fig, corners, "black")
    for name, o, c in parts:
        o = np.asarray(o, dtype=float)
        if not len(o):
            continue
        share = np.histogram(np.clip(o, 0, edges[-1]), edges)[0] / len(o)
        ref = name == "reference"
        fig.add_trace(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=share, width=np.diff(edges), legendgroup=name,
                             name="%s, n = %d" % (_t(name), len(o)), customdata=np.c_[edges[:-1], edges[1:]],
                             marker=dict(color=c if ref else "rgba(0,0,0,0)", line=dict(color="white" if ref else c, width=0.5 if ref else 1.5)),
                             hovertemplate="%{customdata[0]:.2f} to %{customdata[1]:.2f} SD<br>%{y:.1%} of "
                             + _t(name) + "<extra></extra>"), row=1, col=2)
    _lines(fig, m.axes[1], "", 2)
    fig.update_layout(barmode="overlay")
    return fig, note


def groups(cfg, res, m):
    r, A = res["compare"], res["fit"].A
    lab = pl.labels_of(cfg, res).astype("string")
    P, corners = pp.read.simplex_layout(A)
    levels, k = list(r["means"].index), A.shape[1]
    keep, note = _shown(len(A))
    fig = _panels(m, m.axes[:2], "bottom", horizontal_spacing=0.08)
    column = _t(cfg["compare"]["label"])
    for i, (lev, bars) in enumerate(zip(levels, m.axes[1].containers)):
        at = keep[(lab == lev).fillna(False).to_numpy()[keep]]
        c, name = to_hex(fg.matplotlib_cmap("tab10")(i % 10)), "%s %s" % (column, _t(lev))
        fig.add_trace(_weights(P[at], A[at], np.asarray(res["prep"].rows)[at], c, name, opacity=0.6)
                      .update(legendgroup=lev, showlegend=False), **ONE)
        fig.add_trace(go.Bar(x=np.arange(k), y=[b.get_height() for b in bars], name=name, legendgroup=lev,
                             marker_color=c, customdata=["A%d" % j for j in range(k)],
                             hovertemplate="%{customdata}<br>mean weight %{y:.3f}<extra>" + name + "</extra>"),
                      row=1, col=2)
    _simplex(fig, corners, "black")
    _lines(fig, m.axes[1], "", 2)
    fig.update_xaxes(tickvals=list(range(k)), ticktext=["A%d" % j for j in range(k)], row=1, col=2)
    fig.update_layout(barmode="group", bargap=0.2)
    return fig, note


def distance_trends(cfg, res, m):
    axs = m.axes
    ncols = min(len(axs), 3)
    nrows = -(-len(axs) // ncols)
    fig = make_subplots(nrows, ncols, subplot_titles=[_t(a.get_title()) for a in axs],
                        horizontal_spacing=0.25 / max(ncols, 2), vertical_spacing=0.2)
    for i, ax in enumerate(axs):
        at = dict(row=i // ncols + 1, col=i % ncols + 1)
        fig.update_xaxes(title_text=_t(ax.get_xlabel()), **at)
        fig.update_yaxes(title_text=_t(ax.get_ylabel()), **at)
        _lines(fig, ax, "%{fullData.name}, distance %{x:.3g}<br>%{y:.4g}", **at)
    w, h = m.get_size_inches() * PX
    return _style(fig, w, h, "bottom"), ""


def distance_profiles(cfg, res, m):
    fig = _panels(m, m.axes, "bottom", horizontal_spacing=0.25 / max(len(m.axes), 2))
    for j, ax in enumerate(m.axes):
        _lines(fig, ax, "%{fullData.name}, bin %{x}<br>%{y:.4g}", j + 1)
    _integer_x(fig, m.axes)
    return fig, ""


def enrichment_curves(cfg, res, m):
    fig = _panels(m, m.axes, "bottom", shared_yaxes=True, horizontal_spacing=0.15 / max(len(m.axes), 2))
    for j, ax in enumerate(m.axes):
        _lines(fig, ax, "%{fullData.name}, bin %{x}<br>%{y:.2f} times the overall share", j + 1)
    _integer_x(fig, m.axes)
    fig.update_yaxes(range=m.axes[0].get_ylim())
    return fig, ""


def floors(cfg, res, m):
    prep, ax = res["prep"], m.axes[0]
    S = pp.pca(prep.X).scores[:, :2]
    keep, note = _shown(len(S))
    fig = _panels(m, [ax], "bottom")
    fig.add_trace(_cloud(S[keep], np.asarray(prep.rows)[keep], ["PC1", "PC2"]), **ONE)
    fits = []                      # each polytope is one line per edge, the first of them labelled
    for ln in ax.lines:
        if not ln.get_label().startswith("_"):
            fits.append((ln, []))
        fits[-1][1].append(ln.get_xydata())
    for ln, segments in reversed(fits):                        # the fit to all rows on top
        x, y = _joined(segments)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=_t(ln.get_label()), hoverinfo="skip",
                                 line=dict(color=to_hex(ln.get_color()), width=2, dash=DASH.get(ln.get_linestyle(), "solid"))), **ONE)
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    fig.update_layout(legend_traceorder="reversed", legend_orientation="v", height=fig.layout.height + 20 * len(fits),
                      margin_b=100 + 20 * len(fits))
    return fig, note


def _errorbar(container, color: str, hover: str, mode: str) -> go.Scatter:
    """A matplotlib errorbar: its points and the half-length of each vertical bar."""
    x, y = (np.asarray(v, dtype=float) for v in container.lines[0].get_data())
    half = np.array([np.ptp(s[:, 1]) / 2 for s in container.lines[2][0].get_segments()])
    return go.Scatter(x=x, y=y, mode=mode, name=_t(container.get_label()), customdata=half,
                      marker=dict(color=color, size=8), line=dict(color=color, width=2),
                      error_y=dict(array=half, color=color, thickness=1.5, width=4), hovertemplate=hover + "<extra></extra>")


def noise(cfg, res, m):
    ax = m.axes[0]
    fig = _panels(m, [ax], "bottom")
    bars = ax.containers[0]
    own = {id(a) for a in (bars.lines[0], *bars.lines[1])}
    fig.add_trace(_errorbar(bars, MUTED, "added noise %{x:.3g}<br>radius %{y:.3f} ± %{customdata:.3f}", "markers"), **ONE)
    for ln in [ln for ln in ax.lines if id(ln) in own]:
        ln.remove()                                            # what is left: the fit, the curve, the extrapolation
    _lines(fig, ax, "%{fullData.name}<br>radius %{y:.3f}")
    return fig, ""


def _hexagons(fig, hb, names):
    """Filled hexagons in the data's units, so they scale with a zoom; one trace per colour step."""
    from matplotlib import colormaps

    centres, counts = hb.get_offsets(), np.asarray(hb.get_array(), dtype=float)
    shape = hb.get_paths()[0].vertices
    span = max(np.ptp(counts), 1)
    step = np.round(30 * (counts - counts.min()) / span).astype(int)
    for s in np.unique(step):
        x, y = _joined([shape + c for c in centres[step == s]])
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", fill="toself", fillcolor=to_hex(colormaps["viridis"](s / 30)),
                                 line=dict(width=0), hoverinfo="skip", showlegend=False), **ONE)
    fig.add_trace(go.Scatter(x=centres[:, 0], y=centres[:, 1], mode="markers", customdata=counts,
                             marker=_values(counts, "Rows per hexagon") | dict(size=8, opacity=0),
                             hovertemplate="%%{customdata} rows<br>%s %%{x:.3g}<br>%s %%{y:.3g}<extra></extra>" % tuple(names)), **ONE)


def scatter(cfg, res, m):
    v, ax = cfg["view"], m.axes[0]
    cols = pl.vis_columns(cfg, res)
    names = list(cols)
    xl, xv = cols[v["scatter_x"] if v["scatter_x"] in cols else names[0]]
    yl, yv = cols[v["scatter_y"] if v["scatter_y"] in cols else names[1]]
    labels = [_t(xl), _t(yl)]
    if v["scatter_style"] == "hexagons":
        fig = _panels(m, [ax])
        _hexagons(fig, ax.collections[0], labels)
        return fig, ""
    ok = np.isfinite(xv) & np.isfinite(yv)
    colour = v["scatter_color"] if v["scatter_style"] != "mean" else None
    meta = pl.meta_of(cfg, res)
    by_value = colour in cols and cols[colour][0] not in (xl, yl)
    if by_value:
        ok &= np.isfinite(cols[colour][1])
    at = np.flatnonzero(ok)
    mean = v["scatter_style"] == "mean"
    keep, note = _shown(len(at), MAX_POINTS if mean else MAX_WEBGL)
    at = at[keep]
    webgl = not mean and len(at) > GL_POINTS
    S, rows = np.c_[xv, yv], np.asarray(res["prep"].rows)
    if mean:
        fig = _panels(m, [ax], "bottom")
        fig.add_trace(_cloud(S[at], rows[at], labels), **ONE)
        fig.add_trace(_errorbar(ax.containers[0], "black", "mean %{y:.4g} ± %{customdata:.2g}<br>at x = %{x:.4g}", "lines+markers"), **ONE)
    elif by_value:
        fig = _panels(m, [ax])
        c = cols[colour][1][at]
        fig.add_trace(_cloud(S[at], rows[at], labels, marker=_values(c, _t(cols[colour][0])), text=c, webgl=webgl), **ONE)
        fig.update_traces(hovertemplate="row %%{customdata}<br>%s %%{x:.3g}<br>%s %%{y:.3g}<br>%s %%{text:.3g}<extra></extra>"
                          % (*labels, _t(cols[colour][0])))
    elif colour in meta.columns:
        fig = _panels(m, [ax], "bottom")
        level = meta[colour].astype("string").fillna("").to_numpy(dtype=object)[at]
        entries = [t.rsplit(" (", 1)[0] for t in ax.get_legend_handles_labels()[1]]        # "level (n)"
        other = ~np.isin(level.astype(str), entries)
        if other.any():
            fig.add_trace(_cloud(S[at][other], rows[at][other], labels, name="other or missing", webgl=webgl), **ONE)
        for i, (lev, entry) in enumerate(zip(entries, ax.get_legend_handles_labels()[1])):
            of = level.astype(str) == lev
            tr = _cloud(S[at][of], rows[at][of], labels, to_hex("C%d" % (i % 10)), _t(entry), webgl)
            fig.add_trace(tr.update(hovertemplate=tr.hovertemplate.replace("<extra>", "<br>%s %s<extra>" % (_t(colour), _t(lev)))), **ONE)
        fig.update_layout(legend_title_text=_t(colour))
    else:
        fig = _panels(m, [ax])
        fig.add_trace(_cloud(S[at], rows[at], labels, MUTED, webgl=webgl), **ONE)
    return fig, note


def histogram(cfg, res, m):
    ax = m.axes[0]
    fig = _panels(m, [ax])
    fig.add_trace(_bars(ax, "Rows"), **ONE)
    _lines(fig, ax, "")
    return fig, ""


FIGURES = {f.__name__: f for f in (
    glance_pca, correlations, scatter, histogram, scree, loadings, pursuit_path, k_diagnostics, polytope, pc_grid,
    archetype_bars, archetype_units, simplex, distance_trends, t_ratio, enrichment_heatmap, distance_profiles, enrichment_curves,
    groups, floors, noise, projection)}


def draw(name: str, cfg: dict, res: dict):
    """(Plotly figure, caption). Raises `figures.Unavailable` as `figures.draw` does."""
    m, caption = fg.build(name, cfg, res)
    fig, note = FIGURES[name](cfg, res, m)
    # zoom and hidden traces survive a redraw until a display setting or k changes
    fig.update_layout(uirevision=json.dumps([name, cfg["view"], cfg["fit"]["k"]], default=str))
    return fig, caption + note
