"""Figure data: the small anchor-level frame a figure is drawn from, plus its drawing options.

Every plot reduces its selected rows to one value per (rm_seed, anchor, facet, hue, x) before drawing
(`reduce_rows`); everything drawn (means, bootstrap CIs, per-anchor lines, n annotations) is computed from
that reduced frame alone. So a figure can be:
- drawn directly (the plot functions do this by default),
- collected instead of drawn (`with collect(): fd = plot_a1(results)` returns a FigureData),
- saved per RM seed (`save`) and redrawn for any set of seeds by concatenating the seeds' frames (`combine`,
  then `draw`). This is how per-seed studies are aggregated without loading every seed's rows at once.
"""
import contextlib
import contextvars
import json
import os
from dataclasses import dataclass, field

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

_COLLECT = contextvars.ContextVar("collect_figure_data", default=False)
META_KEY = b"xplain_rm_figure"


@dataclass
class FigureData:
    kind: str                      # "curve", "bar", "d1" or "empty"
    data: pd.DataFrame
    options: dict = field(default_factory=dict)


@contextlib.contextmanager
def collect():
    """Inside this block the plot functions return FigureData instead of drawing."""
    token = _COLLECT.set(True)
    try:
        yield
    finally:
        _COLLECT.reset(token)


def collecting():
    return _COLLECT.get()


def _unique(keys):
    return list(dict.fromkeys(k for k in keys if k is not None))


def reduce_rows(df, x, values, hue=None, facet=None):
    """Mean of each value column per (rm_seed, anchor_id, facet, hue, x), NaN keys kept (they still count
    towards the per-facet anchor numbers)."""
    keys = _unique(["rm_seed", "anchor_id", facet, hue, x])
    values = _unique(values)
    if len(df) == 0:
        return pd.DataFrame(columns=keys + values)
    frame = df[keys + values].copy()
    for v in values:
        frame[v] = frame[v].astype("float64")
    return frame.groupby(keys, dropna=False, observed=True, sort=False)[values].mean().reset_index()


def combine(parts):
    """One FigureData from several (e.g. one per RM seed): the frames concatenated, the first non-empty
    part's kind and options."""
    parts = [p for p in parts if p is not None]
    full = [p for p in parts if p.kind != "empty" and len(p.data)]
    if not full:
        return parts[0] if parts else FigureData("empty", pd.DataFrame(), {"title": ""})
    data = pd.concat([p.data for p in full], ignore_index=True)
    return FigureData(full[0].kind, data, full[0].options)


def draw(fd, **overrides):
    """The matplotlib figure of `fd` (overrides replace drawing options, e.g. n_boot)."""
    from tools.xplain_rm.semantic_ablation.plots import curves, memory, summary
    options = {**fd.options, **overrides}
    if fd.kind == "empty" or len(fd.data) == 0:
        return curves.empty_figure(options.get("title", ""))
    if fd.kind == "curve":
        return curves.draw_curves(fd.data, **options)
    if fd.kind == "bar":
        return summary.draw_bars(fd.data, **options)
    if fd.kind == "d1":
        return memory.draw_d1(fd.data, **options)
    raise ValueError(f"unknown figure kind {fd.kind!r}")


def save(fd, path):
    """Write `fd` as parquet (options in the schema metadata)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    table = pa.Table.from_pandas(fd.data.reset_index(drop=True), preserve_index=False)
    meta = dict(table.schema.metadata or {})
    meta[META_KEY] = json.dumps({"kind": fd.kind, "options": fd.options}).encode()
    pq.write_table(table.replace_schema_metadata(meta), path)


def load(path):
    table = pq.read_table(path)
    meta = json.loads(table.schema.metadata[META_KEY])
    return FigureData(meta["kind"], table.to_pandas(), meta["options"])
