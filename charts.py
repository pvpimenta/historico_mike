import datetime
import pandas as pd
import plotly.graph_objects as go

from core.config import FORMATO_DATA_BR, _hoje_br, _s, parse_data
from core.exams import (
    ROTULO_STATUS,
    _COR_STATUS,
    _reta_tendencia,
    classificar_valor,
    ref_valida,
)


def config_eixo_data(datas, formato="%d/%m/%Y"):
    unicas = sorted({pd.Timestamp(d).normalize() for d in datas if pd.notna(d)})
    cfg = dict(title="Data", showgrid=True, gridcolor="rgba(128,128,128,0.18)")
    if not unicas:
        return cfg
    if len(unicas) <= 6:
        cfg.update(tickmode="array", tickvals=unicas, ticktext=[d.strftime(formato) for d in unicas])
    else:
        cfg["tickformat"] = formato
    if len(unicas) == 1:
        cfg["range"] = [unicas[0] - pd.Timedelta(days=1), unicas[0] + pd.Timedelta(days=1)]
    elif (unicas[-1] - unicas[0]).days < 3:
        cfg["range"] = [unicas[0] - pd.Timedelta(hours=12), unicas[-1] + pd.Timedelta(hours=12)]
    return cfg


def construir_fig_evolucao(g, parametro, rmin, rmax, mostrar_tendencia=True, marcos=None, altura=420):
    g = g.sort_values("data").reset_index(drop=True)
    unid = g["unidade"].iloc[-1] or ""
    tem_ref = ref_valida(rmin, rmax)
    multiplos = g["data"].duplicated(keep=False).any()
    diario = g.groupby("data", as_index=False)["valor"].median().sort_values("data") if multiplos else g
    cores = [_COR_STATUS[classificar_valor(v, rmin, rmax)] for v in g["valor"]]
    rotulos = [ROTULO_STATUS[classificar_valor(v, rmin, rmax)] for v in g["valor"]]
    fig = go.Figure()

    if tem_ref:
        fig.add_hrect(y0=rmin, y1=rmax, fillcolor="rgba(46, 139, 87, 0.13)", line_width=0)
        for y, txt in ((rmin, f"Mín: {rmin:g}"), (rmax, f"Máx: {rmax:g}")):
            fig.add_hline(y=y, line_dash="dot", line_color="rgba(46, 139, 87, 0.7)",
                          annotation_text=txt, annotation_position="top right", annotation_font_size=11)

    if len(diario) > 1:
        fig.add_trace(go.Scatter(
            x=diario["data"], y=diario["valor"], mode="lines",
            name="Mediana diária" if multiplos else "Evolução",
            line=dict(color="#1B4F72", width=2.5),
            hovertemplate=("<b>%{x|%d/%m/%Y}</b><br>Mediana: %{y:g}" + (f" {unid}" if unid else "") + "<extra></extra>") if multiplos else None,
            hoverinfo="skip" if not multiplos else None,
        ))
    fig.add_trace(go.Scatter(
        x=g["data"], y=g["valor"],
        mode="markers" if multiplos else "markers+text",
        text=[f"{v:g}" for v in g["valor"]] if not multiplos else None,
        textposition="top center", textfont=dict(size=12),
        name="Aferições" if multiplos else "Resultado",
        marker=dict(size=9 if multiplos else 12, color=cores, line=dict(width=2, color="white")),
        customdata=list(zip(rotulos, g["documento"].tolist() if "documento" in g.columns else [""] * len(g))),
        hovertemplate="<b>%{x|%d/%m/%Y}</b><br>Valor: %{y:g}" + (f" {unid}" if unid else "") + "<br>%{customdata[0]}<br><i>%{customdata[1]}</i><extra></extra>",
    ))

    if mostrar_tendencia:
        reta = _reta_tendencia(diario["data"], diario["valor"])
        if reta:
            x0, x1, y0, y1 = reta
            fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", name="Tendência",
                                     line=dict(color="#7F8C8D", width=1.8, dash="dash"), hoverinfo="skip"))

    if marcos is not None and not marcos.empty:
        d0, d1 = g["data"].min() - pd.Timedelta(days=15), g["data"].max() + pd.Timedelta(days=15)
        for _, m in marcos.iterrows():
            dm = pd.Timestamp(m["inicio"])
            if d0 <= dm <= d1:
                fig.add_vline(x=dm, line_dash="dot", line_color="rgba(142, 68, 173, 0.55)", line_width=1.5)
                fig.add_annotation(x=dm, y=1.0, yref="paper", text=f"💊 {m['medicamento'][:16]}",
                                   showarrow=False, yanchor="bottom", font=dict(size=10, color="#6C3483"))

    vals = list(g["valor"]) + ([rmin, rmax] if tem_ref else [])
    vmin, vmax = min(vals), max(vals)
    margem = (vmax - vmin) * 0.22 if vmax > vmin else (abs(vmax) * 0.25 or 1.0)
    fig.update_layout(
        title=dict(text=f"{parametro} ({unid})" if unid else parametro, font=dict(size=16)),
        xaxis=config_eixo_data(g["data"]),
        yaxis=dict(title=unid or "Valor", range=[max(0, vmin - margem) if vmin >= 0 else vmin - margem, vmax + margem],
                   showgrid=True, gridcolor="rgba(128,128,128,0.18)"),
        height=altura, hovermode="x unified", margin=dict(l=45, r=25, t=65, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def construir_fig_mini(g, parametro, rmin, rmax, altura=230):
    g = g.sort_values("data").reset_index(drop=True)
    unid = g["unidade"].iloc[-1] or ""
    tem_ref = ref_valida(rmin, rmax)
    multiplos = g["data"].duplicated(keep=False).any()
    diario = g.groupby("data", as_index=False)["valor"].median().sort_values("data") if multiplos else g
    cores = [_COR_STATUS[classificar_valor(v, rmin, rmax)] for v in g["valor"]]
    fig = go.Figure()
    if tem_ref:
        fig.add_hrect(y0=rmin, y1=rmax, fillcolor="rgba(46, 139, 87, 0.14)", line_width=0)
    if len(diario) > 1:
        fig.add_trace(go.Scatter(x=diario["data"], y=diario["valor"], mode="lines",
                                 line=dict(color="#1B4F72", width=2), hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=g["data"], y=g["valor"], mode="markers",
        marker=dict(size=7 if multiplos else 9, color=cores, line=dict(width=1.5, color="white")),
        hovertemplate="<b>%{x|%d/%m/%Y}</b><br>%{y:g}" + (f" {unid}" if unid else "") + "<extra></extra>",
    ))
    vals = list(g["valor"]) + ([rmin, rmax] if tem_ref else [])
    vmin, vmax = min(vals), max(vals)
    m = (vmax - vmin) * 0.2 if vmax > vmin else (abs(vmax) * 0.25 or 1.0)
    ult = g.iloc[-1]["valor"]
    fig.update_layout(
        title=dict(text=f"<b>{parametro}</b> · {ult:g}{' ' + unid if unid else ''}", font=dict(size=13)),
        xaxis=config_eixo_data(g["data"], formato="%d/%m/%y"),
        yaxis=dict(range=[max(0, vmin - m) if vmin >= 0 else vmin - m, vmax + m], showgrid=True, gridcolor="rgba(128,128,128,0.15)"),
        height=altura, showlegend=False, margin=dict(l=35, r=12, t=38, b=30),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def construir_fig_serie(df_ex, nomes, titulo, unidade_y, altura=300):
    paleta = ["#1B4F72", "#C0392B", "#2E8B57", "#8E44AD", "#D68910"]
    fig = go.Figure()
    todas_datas = []
    for i, nome in enumerate(nomes):
        g = df_ex[df_ex["parametro"] == nome].sort_values("data")
        if g.empty:
            continue
        todas_datas.extend(g["data"].tolist())
        cor = paleta[i % len(paleta)]
        multiplos = g["data"].duplicated(keep=False).any()
        diario = g.groupby("data", as_index=False)["valor"].median().sort_values("data")
        if len(diario) > 1:
            fig.add_trace(go.Scatter(
                x=diario["data"], y=diario["valor"], mode="lines",
                name=f"{nome} (mediana)" if multiplos else nome,
                line=dict(color=cor, width=2.4), legendgroup=nome,
                hovertemplate=f"<b>{nome}</b> (mediana)<br>%{{x|%d/%m/%Y}}: %{{y:g}} {unidade_y}<extra></extra>",
            ))
        fig.add_trace(go.Scatter(
            x=g["data"], y=g["valor"], mode="markers",
            name=f"{nome} (aferições)" if multiplos else nome,
            showlegend=multiplos or len(diario) <= 1, legendgroup=nome,
            marker=dict(size=8 if multiplos else 10, color=cor, opacity=0.75 if multiplos else 1.0,
                        line=dict(width=1.5, color="white")),
            hovertemplate=f"<b>{nome}</b><br>%{{x|%d/%m/%Y}}: %{{y:g}} {unidade_y}<extra></extra>",
        ))
    fig.update_layout(
        title=dict(text=titulo, font=dict(size=15)),
        xaxis=config_eixo_data(todas_datas),
        yaxis=dict(title=unidade_y, showgrid=True, gridcolor="rgba(128,128,128,0.18)"),
        height=altura, hovermode="x unified", margin=dict(l=45, r=20, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def construir_fig_tratamentos(trat, altura_por_med=54):
    cores = ["#1B4F72", "#2E8B57", "#8E44AD", "#D68910", "#C0392B", "#16A085", "#2980B9"]
    fig = go.Figure()
    ordem = trat.sort_values("inicio").reset_index(drop=True)
    hoje = _hoje_br()
    todas_datas = [hoje]
    for i, t in ordem.iterrows():
        cor = cores[i % len(cores)]
        rotulo = f"{t['medicamento']} ({t['dose']})" if t["dose"] else t["medicamento"]
        for seg in t["segmentos"]:
            todas_datas.extend([seg["ini"], seg["fim"]])
            dur = max(1, (seg["fim"] - seg["ini"]).days)
            meio = seg["ini"] + datetime.timedelta(days=dur / 2)
            fig.add_trace(go.Scatter(
                x=[seg["ini"], seg["fim"]], y=[rotulo, rotulo], mode="lines+markers",
                line=dict(color=cor, width=16 if seg["definido"] else 12, dash="solid" if seg["definido"] else "dot"),
                marker=dict(size=9, color=cor), showlegend=False,
                hovertemplate=(
                    f"<b>{t['medicamento']}</b> {t['dose']}<br>{seg['fase']['frequencia'] or '—'}<br>"
                    f"De {seg['ini'].strftime(FORMATO_DATA_BR)} até {seg['fim'].strftime(FORMATO_DATA_BR)}"
                    + ("" if seg["definido"] else " (estimado — até a reavaliação / uso contínuo)")
                    + "<extra></extra>"
                ),
            ))
            if seg["fase"]["frequencia"]:
                fig.add_annotation(
                    x=meio, y=rotulo, text=seg["fase"]["frequencia"][:26],
                    showarrow=False, yshift=16, font=dict(size=10, color="#333"),
                )
    fig.add_vline(x=pd.Timestamp(hoje), line_dash="dash", line_color="#C0392B", line_width=1.8)
    fig.add_annotation(x=pd.Timestamp(hoje), y=1.02, yref="paper", text="Hoje", showarrow=False,
                       font=dict(size=11, color="#C0392B"))
    fig.update_layout(
        xaxis=config_eixo_data(todas_datas, formato="%d/%m"),
        yaxis=dict(autorange="reversed", showgrid=True, gridcolor="rgba(128,128,128,0.12)"),
        height=max(240, len(ordem) * altura_por_med + 90),
        margin=dict(l=20, r=20, t=35, b=40),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def construir_fig_timeline(df_hist, df_ex, trat, df_eventos=None):
    cores = {
        "Exame": "#1B4F72", "Consulta": "#2E8B57", "Medicamento": "#8E44AD",
        "Nutrição": "#D68910", "Comportamento": "#E67E22", "Outro": "#7F8C8D",
    }
    simbolos = {
        "Exame": "circle", "Consulta": "diamond", "Medicamento": "square",
        "Nutrição": "triangle-up", "Comportamento": "star", "Outro": "circle-open",
    }
    eventos = []
    if df_ex is not None and not df_ex.empty:
        for data, g in df_ex.groupby("data"):
            fora = sum(classificar_valor(r["valor"], r["ref_min"], r["ref_max"]) in ("abaixo", "acima") for _, r in g.iterrows())
            eventos.append({
                "data": data, "cat": "Exame",
                "texto": f"{len(g)} parâmetro(s)" + (f" · {fora} fora da faixa" if fora else " · todos na faixa"),
            })
    if df_hist is not None and not df_hist.empty:
        for _, r in df_hist.iterrows():
            d = parse_data(r.get("data"))
            if not d:
                continue
            tipo = _s(r.get("tipo_documento"))
            if "consulta" in tipo.lower():
                cat = "Consulta"
            elif "nutri" in tipo.lower():
                cat = "Nutrição"
            elif any(w in tipo.lower() for w in ("faixa", "lembrete", "exame", "hemograma")):
                continue
            else:
                cat = "Outro"
            eventos.append({"data": pd.Timestamp(d), "cat": cat, "texto": f"{tipo}: {_s(r.get('resumo'))[:90]}"})
    if trat is not None and not trat.empty:
        for _, t in trat.iterrows():
            eventos.append({
                "data": pd.Timestamp(t["inicio"]), "cat": "Medicamento",
                "texto": f"Início: {t['medicamento']} {t['dose']} ({t['esquema']})".strip(),
            })
    if df_eventos is not None and not df_eventos.empty:
        for _, ev in df_eventos.iterrows():
            d = parse_data(ev.get("data_hora"))
            if not d:
                continue
            cats = ", ".join(ev.get("categorias") or []) or "Ocorrência"
            eventos.append({
                "data": pd.Timestamp(d), "cat": "Comportamento",
                "texto": f"[{ev.get('gravidade', 'Leve')}] {cats}: {_s(ev.get('descricao'))[:80]}",
            })

    fig = go.Figure()
    if not eventos:
        return fig
    df_ev = pd.DataFrame(eventos)
    for cat, g in df_ev.groupby("cat"):
        fig.add_trace(go.Scatter(
            x=g["data"], y=[cat] * len(g), mode="markers", name=cat,
            marker=dict(size=13, color=cores.get(cat, "#7F8C8D"), symbol=simbolos.get(cat, "circle"),
                        line=dict(width=1.5, color="white")),
            customdata=g["texto"],
            hovertemplate="<b>%{y}</b> · %{x|%d/%m/%Y}<br>%{customdata}<extra></extra>",
        ))
    fig.update_layout(
        xaxis=config_eixo_data(df_ev["data"]),
        yaxis=dict(title="", showgrid=True, gridcolor="rgba(128,128,128,0.12)"),
        height=310, margin=dict(l=20, r=20, t=25, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def construir_fig_parametro(df_ex, nome, rmin, rmax):
    g = df_ex[df_ex["parametro"] == nome].sort_values("data").reset_index(drop=True)
    unid = g["unidade"].iloc[-1] or ""
    tem_ref = ref_valida(rmin, rmax)
    multiplos = g["data"].duplicated(keep=False).any()
    diario = g.groupby("data", as_index=False)["valor"].median().sort_values("data") if multiplos else g
    cores = [_COR_STATUS[classificar_valor(v, rmin, rmax)] for v in g["valor"]]
    fig = go.Figure()
    if tem_ref:
        fig.add_hrect(y0=rmin, y1=rmax, fillcolor="rgba(46, 139, 87, 0.14)", line_width=0)
        for y, txt in ((rmin, f"Mín: {rmin:g}"), (rmax, f"Máx: {rmax:g}")):
            fig.add_hline(y=y, line_dash="dot", line_color="rgba(46, 139, 87, 0.7)",
                          annotation_text=txt, annotation_position="top right", annotation_font_size=11)
    if len(diario) > 1:
        fig.add_trace(go.Scatter(
            x=diario["data"], y=diario["valor"], mode="lines",
            name="Mediana diária" if multiplos else "Evolução",
            line=dict(color="#1B4F72", width=2.4),
            hoverinfo="skip" if not multiplos else None,
            hovertemplate=("<b>%{x|%d/%m/%Y}</b><br>Mediana: %{y:g}" + (f" {unid}" if unid else "") + "<extra></extra>") if multiplos else None,
        ))
    fig.add_trace(go.Scatter(
        x=g["data"], y=g["valor"],
        mode="markers" if multiplos else "markers+text",
        text=[f"{v:g}" for v in g["valor"]] if not multiplos else None,
        textposition="top center", textfont=dict(size=12),
        name="Aferições" if multiplos else "Resultado",
        marker=dict(size=9 if multiplos else 12, color=cores, line=dict(width=2, color="white")),
        customdata=g["documento"].tolist() if "documento" in g.columns else [""] * len(g),
        hovertemplate="<b>%{x|%d/%m/%Y}</b><br>Valor: %{y:g}" + (f" {unid}" if unid else "") + "<br><i>%{customdata}</i><extra></extra>",
    ))
    vals = list(g["valor"]) + ([rmin, rmax] if tem_ref else [])
    vmin, vmax = min(vals), max(vals)
    margem = (vmax - vmin) * 0.22 if vmax > vmin else (abs(vmax) * 0.25 or 1.0)
    fig.update_layout(
        title=dict(text=f"{nome} ({unid})" if unid else nome, font=dict(size=15)),
        xaxis=config_eixo_data(g["data"]),
        yaxis=dict(title=unid or "Valor", range=[max(0, vmin - margem) if vmin >= 0 else vmin - margem, vmax + margem],
                   showgrid=True, gridcolor="rgba(128,128,128,0.18)"),
        height=320, hovermode="x unified", margin=dict(l=45, r=20, t=50, b=40),
        showlegend=multiplos, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def construir_fig_dietas(df_long, nutrientes):
    paleta = ["#1B4F72", "#C0392B", "#2E8B57", "#8E44AD", "#D68910"]
    fig = go.Figure()
    sub = df_long[df_long["param"].isin(nutrientes)].sort_values("data")
    for i, nome in enumerate(nutrientes):
        g = sub[sub["param"] == nome]
        if g.empty:
            continue
        fig.add_trace(go.Scatter(
            x=g["data"], y=g["valor"], mode="lines+markers", name=nome,
            line=dict(color=paleta[i % len(paleta)], width=2.4), marker=dict(size=9),
            customdata=g["marca"],
            hovertemplate=f"<b>{nome}</b><br>%{{x|%d/%m/%Y}}: %{{y:g}}%<br><i>%{{customdata}}</i><extra></extra>",
        ))
    fig.update_layout(
        xaxis=config_eixo_data(sub["data"]),
        yaxis=dict(title="Teor (%)", showgrid=True, gridcolor="rgba(128,128,128,0.18)"),
        height=340, hovermode="x unified", margin=dict(l=45, r=20, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def construir_fig_frr(df_eventos):
    fig = go.Figure()
    if df_eventos is None or df_eventos.empty or "freq_respiratoria" not in df_eventos.columns:
        return fig
    d = df_eventos.copy()
    d["frr"] = pd.to_numeric(d["freq_respiratoria"], errors="coerce")
    d = d.dropna(subset=["frr"])
    if d.empty:
        return fig
    d["dt"] = pd.to_datetime(d["data_hora"], utc=True, errors="coerce")
    d = d.dropna(subset=["dt"]).sort_values("dt")
    if d.empty:
        return fig
    fig.add_hrect(y0=10, y1=30, fillcolor="rgba(46, 139, 87, 0.12)", line_width=0)
    fig.add_hline(y=35, line_dash="dash", line_color="#C0392B",
                  annotation_text="Alerta repouso (> 35 mpm)", annotation_position="top right")
    cores = ["#C0392B" if v > 35 else ("#D68910" if v > 30 else "#2E8B57") for v in d["frr"]]
    fig.add_trace(go.Scatter(
        x=d["dt"], y=d["frr"], mode="lines+markers+text",
        text=[f"{v:g}" for v in d["frr"]], textposition="top center",
        line=dict(color="#1B4F72", width=2.2),
        marker=dict(size=10, color=cores, line=dict(width=1.5, color="white")),
        hovertemplate="<b>%{x|%d/%m/%Y %H:%M}</b><br>FRR: %{y:g} mpm<extra></extra>",
        name="FRR (mpm)",
    ))
    fig.update_layout(
        title=dict(text="Frequência Respiratória em Repouso (mpm)", font=dict(size=15)),
        xaxis=dict(title="Data/Hora", showgrid=True, gridcolor="rgba(128,128,128,0.18)"),
        yaxis=dict(title="Movimentos/min (mpm)", showgrid=True, gridcolor="rgba(128,128,128,0.18)"),
        height=300, margin=dict(l=45, r=20, t=50, b=40),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig
