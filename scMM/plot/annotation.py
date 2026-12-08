"""Annotation mirror spectra with a common mass axis."""
import numpy as np
import plotly.graph_objects as go


def mirror_spectrum(observed, reference, title="MS/MS mirror spectrum"):
    figure = go.Figure()
    for peaks, sign, name, color in [(observed, 1, "Observed MS/MS", "#2676b8"),
                                      (reference, -1, "Library MS/MS", "#df8130")]:
        peaks = np.asarray(peaks, dtype=float).reshape(-1, 2)
        if not len(peaks):
            continue
        intensities = peaks[:, 1] / max(peaks[:, 1].max(), 1e-30) * 100 * sign
        x = np.column_stack([peaks[:, 0], peaks[:, 0], np.full(len(peaks), np.nan)]).ravel()
        y = np.column_stack([np.zeros(len(peaks)), intensities, np.full(len(peaks), np.nan)]).ravel()
        figure.add_trace(go.Scatter(x=x, y=y, mode="lines", name=name, line=dict(color=color, width=1.3)))
    figure.add_hline(y=0, line_color="gray", line_width=.6)
    figure.update_layout(title=title, xaxis_title="m/z", yaxis_title="Relative intensity (%)",
                         template="plotly_white", height=430, yaxis=dict(range=[-110, 110]))
    return figure


def isotope_family(data, feature):
    parent = str(data.var.at[feature, "isotope_parent"]) if "isotope_parent" in data.var else feature
    parent = parent if parent in data.var_names else feature
    related = [parent]
    if "isotope_parent" in data.var:
        children = data.var_names[data.var["isotope_parent"].astype(str).eq(parent)]
        related.extend(children.tolist())
    return list(dict.fromkeys([feature, *related]))


def spectrum_focus(data, feature, half_window, related):
    center = float(data.var.at[feature, "mz"])
    masses = data.var.loc[related, "mz"].to_numpy(dtype=float)
    return min(center - half_window, masses.min() - .2), max(center + half_window, masses.max() + .2)


def cell_spectrum_figure(data, spectrum, feature, *, half_window=2., max_points=30000,
                         overlap_features=(), saved=False):
    from scMM.plot.diagnostics import spectrum_curve

    mz = np.asarray(spectrum["mz"], float)
    intensity = np.asarray(spectrum["intensity"], float)
    center = float(data.var.at[feature, "mz"])
    related = list(dict.fromkeys([*isotope_family(data, feature), *overlap_features]))
    resolution_200 = spectrum.get("resolution_200", data.uns.get("processing", {}).get("resolution", 35000.))
    markers = []
    for key in related:
        target = float(data.var.at[key, "mz"])
        if target < mz[0] or target > mz[-1]:
            continue
        resolution = resolution_200 * np.sqrt(200. / target)
        tolerance = max(target * 5e-6, target / resolution)
        left, right = np.searchsorted(mz, [target - tolerance, target + tolerance])
        if right <= left:
            continue
        apex = left + int(np.argmax(intensity[left:right]))
        markers.append((key, mz[apex], intensity[apex], left, right))
    plot_mz, plot_intensity = spectrum_curve(mz, intensity, max_points, [item[1] for item in markers])
    figure = go.Figure(go.Scattergl(x=plot_mz, y=plot_intensity, mode="lines",
                                   name="Summed spectrum" if saved else "Summed cell-frame MS1",
                                   line=dict(color="#728295", width=1.)))
    for key, peak_mz, peak_intensity, left, right in markers:
        color = "#d62728" if key == feature else "#7154a8" if key in overlap_features else "#ef8a16"
        figure.add_trace(go.Scatter(x=mz[left:right], y=intensity[left:right], mode="lines",
                                    line=dict(color=color, width=2.5), showlegend=False))
        figure.add_trace(go.Scatter(x=[peak_mz], y=[peak_intensity], mode="markers+text", name=str(key),
                                    meta={"feature_id": str(key)},
                                    text=[str(key)], textposition="top center",
                                    marker=dict(color=color, size=9), cliponaxis=True,
                                    hovertemplate=f"{key}<br>m/z=%{{x:.6f}}<br>intensity=%{{y:.6g}}<extra></extra>"))
    lower, upper = spectrum_focus(data, feature, half_window, related)
    lower, upper = max(mz[0], lower), min(mz[-1], upper)
    if lower >= upper:
        lower, upper = mz[0], mz[-1]
    visible = intensity[(mz >= lower) & (mz <= upper)]
    maximum = float(visible.max()) if len(visible) else 0.
    title = "Summed spectrum" if saved else "Cell-frame MS1 spectrum"
    figure.update_layout(title=f"{title} · {feature} · m/z {center:.6f}", template="plotly_white", height=560,
                         xaxis=dict(title="m/z", range=[lower, upper]),
                         yaxis=dict(title="Summed intensity", range=[0., maximum * 1.15 or 1.]),
                         uirevision=f"{id(spectrum)}:{feature}:{half_window}")
    return figure


def spectrum_feature_at(data, mz, feature_id=None):
    """Resolve a labeled marker or a nearby measured mass to a retained feature."""
    if feature_id in data.var_names:
        return feature_id
    masses = data.var["mz"].to_numpy(dtype=float)
    if not np.isfinite(mz) or mz <= 0 or not len(masses):
        return None
    error = np.abs(masses - mz) / mz * 1e6
    index = np.argmin(np.where(np.isfinite(error), error, np.inf))
    tolerance = data.uns.get("processing", {}).get("ppm_tol", 10.)
    if error[index] <= tolerance:
        return data.var_names[index]
    return None


def _sum_features(matrix, columns):
    from scipy import sparse

    values = matrix[:, columns]
    if sparse.issparse(values):
        values.data[np.isnan(values.data)] = 0
        return np.asarray(values.sum(axis=0, dtype=np.float64)).ravel()
    return np.nansum(values, axis=0, dtype=np.float64)


def isotope_deconvolution_figure(data, layer, feature, bounds):
    """Compare integrated feature intensities on a separate scale from a profile spectrum."""
    source_key = data.uns.get("matrix_layers", {}).get(layer, {}).get("source", "raw")
    source = data.layers[source_key] if source_key in data.layers else data.X
    mass = data.var["mz"].to_numpy(dtype=float)
    columns = np.flatnonzero((mass >= bounds[0]) & (mass <= bounds[1]))
    columns = columns[np.argsort(mass[columns])]
    mz = mass[columns]
    features = data.var_names[columns].to_numpy(dtype=str)
    before = _sum_features(source, columns)
    after = _sum_features(data.layers[layer], columns)
    values = list(zip(features, before, after))

    figure = go.Figure()
    stems = np.column_stack([mz, mz, np.full(len(mz), np.nan)]).ravel()
    for sign, heights, name, color in [(1, before, "Before deconvolution", "#71869c"),
                                       (-1, after, "After deconvolution", "#7154a8")]:
        intensity = np.column_stack([np.zeros(len(mz)), sign * heights, np.full(len(mz), np.nan)]).ravel()
        figure.add_trace(go.Scatter(x=stems, y=intensity, mode="lines", name=name, legendgroup=name,
                                    line=dict(color=color, width=1.5), hoverinfo="skip"))
        figure.add_trace(go.Scatter(
            x=mz, y=sign * heights, customdata=values, mode="markers", name=name, legendgroup=name, showlegend=False,
            marker=dict(color=color, size=np.where(features == feature, 9, 5)),
            hovertemplate="%{customdata[0]}<br>m/z %{x:.6f}<br>Before: %{customdata[1]:.6g}"
                          "<br>After: %{customdata[2]:.6g}<extra></extra>",
        ))
    maximum = max(before.max(initial=0), after.max(initial=0)) * 1.12 or 1.
    figure.add_hline(y=0, line_color="#8994a1", line_width=.7)
    figure.update_layout(title="Isotope deconvolution · " + str(feature), template="plotly_white", height=385,
                         xaxis=dict(title="m/z", range=list(bounds)),
                         yaxis=dict(title="Summed feature intensity", range=[-maximum, maximum]),
                         legend=dict(orientation="h"),
                         uirevision=f"{layer}:{feature}:{bounds}")
    return figure
