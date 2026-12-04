"""Plotly figure for price + overlays + trades, indicator panels and equity."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

OVERLAY_COLORS = ["#2563eb", "#f59e0b", "#a855f7", "#14b8a6", "#ef4444", "#64748b"]
UP, DOWN = "#16a34a", "#dc2626"


def _x(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    # Plot in New York wall-clock time so overnight/weekend gaps can be hidden.
    return index.tz_localize(None) if index.tz is not None else index


def build_figure(df: pd.DataFrame, sig, trades: pd.DataFrame, equity: pd.Series | None,
                 stops: pd.Series | None = None, intraday: bool = False, title: str = "",
                 start_equity: float | None = None, height: int | None = None,
                 open_trade: dict | None = None, targets: pd.Series | None = None) -> go.Figure:
    panels = list(sig.panels.items()) if sig else []
    rows = 1 + len(panels) + (1 if equity is not None else 0)
    heights = [0.58] + [0.2] * len(panels) + ([0.22] if equity is not None else [])
    total = sum(heights)
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[h / total for h in heights],
                        subplot_titles=[title] + [p[0] for p in panels] + (["Equity"] if equity is not None else []))
    x = _x(df.index)

    if len(df) <= 4000:
        fig.add_trace(go.Candlestick(x=x, open=df.open, high=df.high, low=df.low, close=df.close,
                                     name="Price", increasing_line_color=UP, decreasing_line_color=DOWN,
                                     showlegend=False), row=1, col=1)
    else:
        fig.add_trace(go.Scattergl(x=x, y=df.close, name="Close", line=dict(color="#334155", width=1)), 1, 1)

    if sig:
        for k, (name, series) in enumerate(sig.overlays.items()):
            fig.add_trace(go.Scatter(x=x, y=series.reindex(df.index), name=name, mode="lines",
                                     line=dict(width=1.4, color=OVERLAY_COLORS[k % len(OVERLAY_COLORS)])), 1, 1)
    if stops is not None and stops.notna().any():
        fig.add_trace(go.Scatter(x=x, y=stops.reindex(df.index), name="Stop", mode="lines",
                                 line=dict(width=1, dash="dot", color=DOWN)), 1, 1)
    if targets is not None and targets.reindex(df.index).notna().any():
        fig.add_trace(go.Scatter(x=x, y=targets.reindex(df.index), name="Target", mode="lines",
                                 line=dict(width=1, dash="dot", color=UP)), 1, 1)

    if trades is not None and len(trades):
        t = trades if "side" in trades else trades.assign(side="long")
        for side, opener, closer, osym, csym, ocol in (("long", "Buy", "Sell", "triangle-up", "triangle-down", UP),
                                                       ("short", "Short", "Cover", "triangle-down", "triangle-up", DOWN)):
            ts = t[t.side == side]
            if not len(ts):
                continue
            fig.add_trace(go.Scatter(x=_x(pd.DatetimeIndex(ts.entry_time)), y=ts.entry_price, mode="markers",
                                     name=opener, marker=dict(symbol=osym, size=11, color=ocol, line=dict(width=1, color="white")),
                                     hovertemplate=opener + " %{y:.2f}<br>%{x}<extra></extra>"), 1, 1)
            colors = [UP if p > 0 else DOWN for p in ts.pnl]
            fig.add_trace(go.Scatter(x=_x(pd.DatetimeIndex(ts.exit_time)), y=ts.exit_price, mode="markers", name=closer,
                                     marker=dict(symbol=csym, size=11, color=colors, line=dict(width=1, color="#111827")),
                                     customdata=ts[["pnl", "exit_reason"]].to_numpy(),
                                     hovertemplate=closer + " %{y:.2f}<br>P&L %{customdata[0]:,.2f}<br>%{customdata[1]}<extra></extra>"), 1, 1)
    if open_trade:
        is_long = open_trade.get("side", "long") == "long"
        fig.add_trace(go.Scatter(x=_x(pd.DatetimeIndex([open_trade["entry_time"]])), y=[open_trade["entry_price"]],
                                 mode="markers", name=f"Open {'long' if is_long else 'short'}",
                                 marker=dict(symbol="triangle-up" if is_long else "triangle-down", size=14,
                                             color="#f59e0b", line=dict(width=1, color="white"))), 1, 1)

    for r, (pname, lines) in enumerate(panels, start=2):
        for k, (name, series) in enumerate(lines.items()):
            s = series.reindex(df.index)
            if name.endswith("(markers)"):
                fig.add_trace(go.Scatter(x=x, y=s, mode="markers", name=name.replace(" (markers)", ""),
                                         marker=dict(size=4, color="#111827")), r, 1)
            elif name.lower().startswith("hist"):
                fig.add_trace(go.Bar(x=x, y=s, name=name, marker_color=[UP if v >= 0 else DOWN for v in s.fillna(0)],
                                     opacity=0.5), r, 1)
            else:
                fig.add_trace(go.Scatter(x=x, y=s, name=name, mode="lines",
                                         line=dict(width=1.3, color=OVERLAY_COLORS[k % len(OVERLAY_COLORS)])), r, 1)
        for lvl in sig.levels.get(pname, []):
            fig.add_hline(y=lvl, line=dict(color="#94a3b8", dash="dash", width=1), row=r, col=1)

    if equity is not None:
        r = rows
        fig.add_trace(go.Scatter(x=x, y=equity.reindex(df.index), name="Strategy equity",
                                 line=dict(color="#2563eb", width=1.6)), r, 1)
        if start_equity:
            first = df.close.iloc[0]
            fig.add_trace(go.Scatter(x=x, y=df.close / first * start_equity, name="Buy & hold",
                                     line=dict(color="#94a3b8", width=1.2, dash="dot")), r, 1)

    breaks = [dict(bounds=["sat", "mon"])]
    if intraday and len(df) > 2:
        # Hide the overnight gap, sized from the bars actually present (RTH or extended hours).
        tod = x.hour + x.minute / 60.0
        step = pd.Series(x).diff().dt.total_seconds().div(3600).loc[lambda d: d > 0].min()
        lo, hi = float(tod.min()), float(tod.max()) + float(step or 0)
        if 0 < lo < hi < 24:
            breaks.append(dict(bounds=[hi, lo], pattern="hour"))
    fig.update_xaxes(rangebreaks=breaks, showspikes=True, spikemode="across", spikethickness=1)
    fig.update_xaxes(rangeslider_visible=False)
    fig.update_layout(height=height or (520 + 170 * (rows - 1)), margin=dict(l=10, r=10, t=40, b=10),
                      hovermode="x unified", legend=dict(orientation="h", y=1.04, x=0),
                      template="plotly_white")
    return fig
