"""Quality-control views of saved MS1 lock mass results."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import qualitative

from scMM.i18n import tr


def lockmass_coverage(records):
    """Compare the outcomes of all retained MS1 frames across files."""
    states = [np.asarray(record["status"]) for record in records]
    names = [record["source_file"] for record in records]
    totals = np.asarray([len(status) for status in states])
    summary = {"来源文件": names, "MS1": totals}
    position = np.arange(len(records))[::-1]
    left = np.zeros(len(records))
    figure = go.Figure()
    for state, label, color in (
        ("calibrated", "已校正", "#258677"),
        ("insufficient", "命中不足", "#d09638"),
        ("conflict", "锁离子冲突", "#ba5863"),
    ):
        count = np.asarray([np.count_nonzero(status == state) for status in states])
        rate = np.divide(100 * count, totals, out=np.zeros_like(left), where=totals > 0)
        summary[label] = count
        if state == "calibrated":
            summary["校正比例（%）"] = rate.round(2)
        figure.add_bar(
            x=rate, y=position, base=left.tolist(), orientation="h", width=.68,
            marker_color=color, name=label,
            customdata=list(zip([record["path"] for record in records], count, totals)),
            hovertemplate="%{customdata[0]}<br>%{x:.1f}% · %{customdata[1]}/%{customdata[2]} MS1<extra>%{fullData.name}</extra>",
        )
        left = left + rate
    figure.update_layout(title="各文件校正覆盖率", barmode="overlay", height=min(800, max(260, 150 + 28 * len(records))))
    figure.update_xaxes(title_text="MS1 帧比例（%）", range=[0, 100], minallowed=0, maxallowed=100)
    figure.update_yaxes(tickmode="array", tickvals=position, ticktext=names)
    return figure, pd.DataFrame(summary)


def lockmass_drift(record):
    """Plot observed lock errors and the applied shift for each frame."""
    errors = np.asarray(record["error_ppm"], dtype=float)
    finite_errors = errors[np.isfinite(errors)]
    if not finite_errors.size:
        return None
    frames = np.asarray(record["frame_id"])
    seconds = np.asarray(record["rt_seconds"], dtype=float)
    has_time = (np.isfinite(seconds) & (seconds >= 0)).all()
    x = seconds / 60 if has_time else frames
    x_title = "采集时间（min）" if has_time else "原始帧号"
    frame_label = tr("原始帧号")
    time = "%{x:.3f} min<br>" if has_time else ""
    hover = time + frame_label + " %{customdata}<br>%{y:.3g} ppm<extra>%{fullData.name}</extra>"
    figure = go.Figure()
    for col, mass in enumerate(record["target_mz"]):
        hits = np.isfinite(errors[:, col])
        if hits.any():
            figure.add_scattergl(x=x[hits], y=errors[hits, col], customdata=frames[hits], mode="markers",
                                 name=f"m/z {mass:.7f}", hovertemplate=hover,
                                 marker=dict(color=qualitative.Dark24[col % len(qualitative.Dark24)], size=5, opacity=.65))
    shift = np.asarray(record["shift_ppm"], dtype=float)
    if np.isfinite(shift).any():
        figure.add_scattergl(x=x, y=shift, customdata=frames, mode="lines+markers", name="采用的质量偏差",
                             hovertemplate=hover, line=dict(color="#263546", width=1.5), marker_size=3)
    figure.add_hline(y=0, line_width=1, line_dash="dot", line_color="#9ca9b4")
    low, high = min(0., finite_errors.min()), max(0., finite_errors.max())
    pad = .04 * (high - low) or .5
    figure.update_layout(title=f"锁离子质量偏差 · {record['source_file']}", xaxis_title=x_title,
                         yaxis_title="质量偏差（ppm）", height=390)
    figure.update_yaxes(range=[low - pad, high + pad])
    return figure


def lockmass_error_distribution(record):
    """Compare the same matched locks before and after their frame's correction."""
    shift = np.asarray(record["shift_ppm"], dtype=float)
    errors = np.asarray(record["error_ppm"], dtype=float)
    rows, cols = np.nonzero(np.isfinite(errors) & np.isfinite(shift[:, None]))
    if not len(rows):
        return None
    before = errors[rows, cols]
    after = (before - shift[rows]) / (1 + shift[rows] * 1e-6)
    edges = np.histogram_bin_edges(np.r_[before, after, 0.], bins=40)
    centers = (edges[:-1] + edges[1:]) / 2
    figure = go.Figure()
    for label, values, color in (("校正前", before, "#4277ae"), ("校正后", after, "#258677")):
        counts, _ = np.histogram(values, bins=edges)
        figure.add_bar(x=centers, y=counts, width=np.diff(edges), name=label, marker_color=color, opacity=.65,
                       hovertemplate="%{x:.3g} ppm · %{y}<extra>%{fullData.name}</extra>")
    figure.add_vline(x=0, line_width=1, line_dash="dot", line_color="#9ca9b4")
    figure.update_layout(title=f"校正前后锁离子偏差分布 · {record['source_file']}",
                         xaxis_title="质量偏差（ppm）", yaxis_title="匹配峰数", barmode="overlay", height=360)
    return figure
