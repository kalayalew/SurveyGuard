"""Researcher-selected local matplotlib figures with explicit disclosure controls."""

from io import BytesIO
import math
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd


COLORS = ("#326495", "#D47A27", "#238577", "#8758A1", "#666666")


def _numbers(series):
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        raise ValueError("Choose a confirmed numerical measurement, with numerical storage.")
    values = series.to_numpy(dtype=float, na_value=np.nan)
    return values, np.isfinite(values)


def _label(config, key, fallback):
    return str(config.get(key, fallback))


def create_figure(data, kind, config, *, mode="internal", metadata=None):
    """Return PNG/SVG bytes plus the exact plotted denominator and exclusion note."""
    if mode not in ("internal", "public") or not isinstance(config, dict):
        raise ValueError("Specify internal or public mode and a figure configuration.")
    if kind not in ("histogram", "weighted_histogram", "box", "scatter", "bar", "missingness", "heatmap", "grouped", "coefficient"):
        raise ValueError("Unsupported visualization kind.")
    if mode == "public" and kind in ("scatter", "box") and config.get("authorize_individual") is not True:
        raise ValueError("Individual-level public figure requires explicit authorization.")
    if mode == "public" and kind not in ("scatter", "box", "histogram", "weighted_histogram") and config.get("reviewed_aggregate") is not True:
        raise ValueError("Public aggregate figures require explicit researcher review.")
    figure = Figure(figsize=(8, 4.8), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    caption = ""
    unit = config.get("unit_label", "records")
    n = len(data)
    used = 0
    if kind in ("histogram", "weighted_histogram", "box", "scatter"):
        columns = [config["x"]] + ([config["y"]] if kind == "scatter" else [])
        if not set(columns) <= set(config.get("numerical", [])):
            raise ValueError("Explicitly confirm the selected numerical measurement columns.")
        for column in columns:
            definition = (metadata or {}).get("variables", {}).get(column, {})
            if definition.get("analytical_type") in ("categorical", "boolean", "temporal") and definition.get("field_sources", {}).get("analytical_type") != "inferred":
                raise ValueError(f"{column}: explicit metadata is incompatible with numerical plotting.")
        x, valid = _numbers(data[columns[0]])
        weights = None
        if kind == "weighted_histogram":
            weights, keep = _numbers(data[config["weight"]])
            if np.any(keep & (weights <= 0)):
                raise ValueError("Observed weights must be positive.")
            valid &= keep
        if kind == "scatter":
            y, keep = _numbers(data[columns[1]])
            valid &= keep
        used = int(valid.sum())
        caption = f"{used} of {n} {unit} plotted; {n-used} excluded for missing or nonfinite plotted values or weights."
        if used:
            if kind in ("histogram", "weighted_histogram"):
                bins = config.get("bins", 10)
                if mode == "public" and (not isinstance(bins, list) or len(bins) < 2 or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in bins) or any(a >= b for a,b in zip(bins,bins[1:]))):
                    raise ValueError("Public histograms require explicit finite increasing bin boundaries.")
                counts, edges = np.histogram(x[valid], bins=bins)
                heights = np.histogram(x[valid], bins=edges, weights=weights[valid] if weights is not None else None)[0].astype(float)
                if mode == "public":
                    minimum = config.get("min_bin_records", 5)
                    if type(minimum) is not int or minimum < 2:
                        raise ValueError("Public bin threshold must be at least two records.")
                    suppressed = (counts > 0) & (counts < minimum)
                    heights[suppressed] = np.nan
                    caption += f" Bins with fewer than {minimum} observed records withheld ({int(suppressed.sum())} bins)."
                in_bins = int(counts.sum())
                caption += f" {in_bins} records fall within displayed bin boundaries; {used-in_bins} outside."
                if weights is not None:
                    caption += f" Weighted denominator {float(weights[valid].sum()):.10g}; weighted frequency totals, no design-based variance."
                ax.bar(edges[:-1], heights, width=np.diff(edges), align="edge", color=COLORS[0], edgecolor="white")
                ax.set_ylabel(_label(config, "ylabel", "Weighted frequency" if weights is not None else "Records"))
            elif kind == "box":
                ax.boxplot(x[valid], orientation="horizontal", patch_artist=True, boxprops={"facecolor": COLORS[0]}, showfliers=mode == "internal")
                ax.set_yticks([])
            else:
                ax.scatter(x[valid], y[valid], alpha=.55, color=COLORS[0], s=18)
                ax.set_ylabel(_label(config, "ylabel", columns[1]))
                caption += " Descriptive association only."
        ax.set_xlabel(_label(config, "xlabel", columns[0]))
    elif kind == "heatmap":
        columns = config.get("columns", list(data.columns))
        matrix = data.loc[:, columns].to_numpy(dtype=float, na_value=np.nan)
        if matrix.shape != (len(columns), len(columns)):
            raise ValueError("Correlation heatmap requires a square matrix with aligned labels.")
        if len(columns):
            image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
            figure.colorbar(image, ax=ax, label="Correlation")
            ax.set_xticks(range(len(columns)), columns, rotation=35, ha="right")
            ax.set_yticks(range(len(columns)), columns)
        used = int(np.isfinite(matrix).sum())
        caption = f"{used} of {matrix.size} correlation cells available; pairwise sample counts are in the associated table."
    else:
        labels = config.get("category", "variable")
        value_col = config.get("value", "missing_count" if kind == "missingness" else "estimate")
        table = data.copy()
        if config.get("order") is not None:
            order = config["order"]
            if len(set(order)) != len(order) or not set(table[labels].dropna()) <= set(order):
                raise ValueError("Category order must cover observed categories uniquely.")
            table = table.assign(_order=table[labels].map({value: i for i, value in enumerate(order)})).sort_values("_order", kind="stable")
        values, valid = _numbers(table[value_col])
        used = int(valid.sum())
        category_labels = [_label(config.get("labels", {}), str(item), item) for item in table[labels]]
        if kind == "coefficient":
            low, low_ok = _numbers(table[config.get("lower", "ci_lower")])
            high, high_ok = _numbers(table[config.get("upper", "ci_upper")])
            intervals = valid & low_ok & high_ok & (low <= values) & (high >= values)
            positions = np.arange(len(table))
            ax.scatter(values[valid], positions[valid], color=COLORS[0], zorder=3)
            ax.errorbar(values[intervals], positions[intervals], xerr=[values[intervals]-low[intervals], high[intervals]-values[intervals]], fmt="none", color=COLORS[0], capsize=3)
            ax.axvline(0, color="#777777", linewidth=.8)
            ax.set_yticks(positions, category_labels)
            ax.set_xlabel(_label(config, "xlabel", "Coefficient"))
            caption = f"{used} of {n} estimates available; {int(intervals.sum())} reported confidence intervals plotted. No interval substituted for unavailable uncertainty."
        elif kind == "grouped":
            group = config["group"]
            if table.duplicated([labels, group]).any():
                raise ValueError("Grouped figures require one estimate per category/group.")
            levels = list(dict.fromkeys(table[labels]))
            groups = list(dict.fromkeys(table[group]))
            width = .8 / max(1, len(groups))
            for i, level in enumerate(groups):
                selected = table.loc[table[group].eq(level)].set_index(labels)[value_col].reindex(levels)
                ax.bar(np.arange(len(levels)) + (i-(len(groups)-1)/2)*width, selected.to_numpy(dtype=float, na_value=np.nan), width, label=str(level), color=COLORS[i % len(COLORS)])
            ax.set_xticks(range(len(levels)), [str(level) for level in levels], rotation=30, ha="right")
            if groups:
                ax.legend()
            ax.set_ylabel(_label(config, "ylabel", value_col))
            caption = f"{used} of {n} requested estimates available; missing estimates omitted, not set to zero."
        else:
            ax.bar(np.arange(len(table))[valid], values[valid], color=COLORS[0])
            ax.set_xticks(range(len(table)), category_labels, rotation=30, ha="right")
            ax.set_ylabel(_label(config, "ylabel", value_col))
            caption = f"{used} of {n} table entries available; missing entries omitted."
        ax.set_xlabel(_label(config, "xlabel", labels))
    if not used:
        ax.text(.5, .5, "No assessable observations or estimates", ha="center", va="center", transform=ax.transAxes)
    ax.set_title(_label(config, "title", kind.replace("_", " ").title()))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)
    png, svg = BytesIO(), BytesIO()
    with mpl.rc_context({"svg.hashsalt": "surveyguard", "svg.fonttype": "none"}):
        figure.savefig(png, format="png", dpi=130, metadata={"Software": "SurveyGuard"})
        figure.savefig(svg, format="svg", metadata={"Date": None, "Creator": "SurveyGuard"})
    return {"png": png.getvalue(), "svg": svg.getvalue(), "caption": caption, "available": used, "input_count": n}


def export_figure(result, path, *, overwrite=False):
    path = Path(path)
    kind = path.suffix.lower().lstrip(".")
    if "://" in str(path) or kind not in ("png", "svg"):
        raise ValueError("Select a local PNG or SVG path.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb" if overwrite else "xb") as stream:
        stream.write(result[kind])
    return path
