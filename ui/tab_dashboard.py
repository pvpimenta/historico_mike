import pandas as pd
import streamlit as st

from core.charts import (
    construir_fig_evolucao,
    construir_fig_mini,
    construir_fig_serie,
    construir_fig_timeline,
)
from core.config import CONFIG_PLOTLY, FORMATO_DATA_BR, TIPO_FAIXA, _hoje_br
from core.db import registrar_parametro_personalizado, remover_parametro_personalizado, salvar_registro
from core.exams import (
    ROTULO_EVOLUCAO,
    ROTULO_ORIGEM,
    _GRUPOS_PARAMETROS_CATALOGO,
    _ORDEM_GRUPOS,
    alertas_dashboard,
    comparar_datas,
    estatisticas_parametro,
    filtrar_parametros,
    montar_tratamentos,
    nomes_pressao_presentes,
    ref_valida,
    resumo_ultimos_exames,
    tabela_medidas_diarias,
)


def render_tab_dashboard(paciente, especie, df_pac, df_ex, tend, catalogo, df_eventos=None):
    st.subheader("📈 Dashboard de Exames e Sinais Vitais")
    if df_ex is None or df_ex.empty:
        st.info("Ainda não há parâmetros numéricos extraídos de exames. Registre um laudo na aba **Registrar**.")
        return

    trat = montar_tratamentos(df_pac)
    alertas = alertas_dashboard(tend)

    if alertas["piorando"]:
        st.error("**🔴 Parâmetros piorando:**\n" + "\n".join(f"- {a}" for a in alertas["piorando"]))
    if alertas["persistente"]:
        st.warning("**🟠 Fora da faixa em medições seguidas:**\n" + "\n".join(f"- {a}" for a in alertas["persistente"]))
    if alertas["melhorando"]:
        st.success("**🟢 Parâmetros melhorando:**\n" + "\n".join(f"- {a}" for a in alertas["melhorando"]))

    sub1, sub2, sub3, sub4, sub5 = st.tabs([
        "📊 Evolução Detalhada", "🗂️ Panorama Geral", "⚖️ Comparar Datas", "📅 Linha do Tempo", "⚙️ Catálogo & Faixas",
    ])

    with sub1:
        grupos_disp = ["Todos"] + [g for g in _ORDEM_GRUPOS if (df_ex["grupo"] == g).any()]
        c1, c2, c3 = st.columns([1.2, 1.5, 2])
        grupo_sel = c1.selectbox("Grupo", grupos_disp, key="dash_grupo")
        busca = c2.text_input("Filtrar parâmetro", placeholder="Ex: creatinina, peso...", key="dash_busca")

        sub_df = df_ex if grupo_sel == "Todos" else df_ex[df_ex["grupo"] == grupo_sel]
        params_lista = sorted(sub_df["parametro"].unique().tolist())
        if busca.strip():
            params_lista = filtrar_parametros(params_lista, busca)

        if not params_lista:
            st.warning("Nenhum parâmetro encontrado com esse filtro.")
        else:
            param_sel = c3.selectbox("Parâmetro", params_lista, key="dash_param")
            g = df_ex[df_ex["parametro"] == param_sel].sort_values("data")
            rmin, rmax, origem = g["ref_min"].iloc[-1], g["ref_max"].iloc[-1], g["origem_ref"].iloc[-1]
            mostrar_tend = st.checkbox("Mostrar linha de tendência", value=True, key="dash_show_tend")
            mostrar_meds = st.checkbox("Marcar início de medicamentos no gráfico", value=True, key="dash_show_meds")

            fig = construir_fig_evolucao(
                g, param_sel, rmin, rmax,
                mostrar_tendencia=mostrar_tend,
                marcos=trat if mostrar_meds else None,
            )
            st.plotly_chart(fig, use_container_width=True, config=CONFIG_PLOTLY)
            st.caption(f"Referência: **{ROTULO_ORIGEM.get(origem, origem)}**" + (f" ({rmin:g} – {rmax:g})" if ref_valida(rmin, rmax) else ""))

            est = estatisticas_parametro(g, rmin, rmax)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Medições", est["n"])
            m2.metric("Média / Mediana", f"{est['media']:g} / {est['mediana']:g}")
            m3.metric("Mín / Máx", f"{est['min'][0]:g} / {est['max'][0]:g}")
            m4.metric("Variação total", f"{est['var_total']:+g}" + (f" ({est['var_pct']:+.1f}%)" if est["var_pct"] is not None else ""))

            # Painel especial de Pressão Arterial
            pressoes = nomes_pressao_presentes(df_ex)
            if pressoes and param_sel in pressoes:
                st.plotly_chart(construir_fig_serie(df_ex, pressoes, "Pressão Arterial (todas as séries)", "mmHg"), use_container_width=True, config=CONFIG_PLOTLY)
                st.dataframe(tabela_medidas_diarias(df_ex, pressoes), use_container_width=True, hide_index=True)

    with sub2:
        st.markdown("**Resumo dos últimos resultados**")
        res_df = resumo_ultimos_exames(df_ex)
        st.dataframe(res_df.drop(columns=["status"]), use_container_width=True, hide_index=True)

        st.markdown("**Mini-gráficos (parâmetros com 2+ medições)**")
        multi = [p for p, g in df_ex.groupby("parametro") if len(g) >= 2]
        if multi:
            cols = st.columns(3)
            for idx, p in enumerate(multi[:12]):
                g = df_ex[df_ex["parametro"] == p].sort_values("data")
                fig_m = construir_fig_mini(g, p, g["ref_min"].iloc[-1], g["ref_max"].iloc[-1])
                cols[idx % 3].plotly_chart(fig_m, use_container_width=True, config={"displayModeBar": False})
        else:
            st.caption("Registre ao menos duas datas de exames para visualizar os mini-gráficos evolutivos.")

    with sub3:
        datas_unicas = sorted(df_ex["data"].dt.date.unique().tolist())
        if len(datas_unicas) < 2:
            st.info("É preciso ter exames em pelo menos duas datas diferentes para comparar.")
        else:
            ca, cb = st.columns(2)
            d_a = ca.selectbox("Data A (anterior)", datas_unicas, index=0, format_func=lambda d: d.strftime(FORMATO_DATA_BR), key="cmp_da")
            d_b = cb.selectbox("Data B (posterior)", datas_unicas, index=len(datas_unicas) - 1, format_func=lambda d: d.strftime(FORMATO_DATA_BR), key="cmp_db")
            df_cmp, so_a, so_b = comparar_datas(df_ex, d_a, d_b)
            if df_cmp.empty:
                st.warning("Não há parâmetros em comum entre essas duas datas.")
            else:
                st.dataframe(df_cmp, use_container_width=True, hide_index=True)
            if so_a:
                st.caption(f"Somente em {d_a.strftime(FORMATO_DATA_BR)}: {', '.join(so_a)}")
            if so_b:
                st.caption(f"Somente em {d_b.strftime(FORMATO_DATA_BR)}: {', '.join(so_b)}")

    with sub4:
        fig_tl = construir_fig_timeline(df_pac, df_ex, trat, df_eventos=df_eventos)
        if fig_tl.data:
            st.plotly_chart(fig_tl, use_container_width=True, config=CONFIG_PLOTLY)
        else:
            st.info("Sem eventos suficientes para linha do tempo.")

    with sub5:
        st.markdown("### ✏️ Faixa de Referência Personalizada")
        p_all = sorted(df_ex["parametro"].unique().tolist())
        cf1, cf2, cf3, cf4 = st.columns([2, 1, 1, 1])
        p_faixa = cf1.selectbox("Parâmetro", p_all, key="fx_param")
        f_min = cf2.number_input("Mín", value=0.0, format="%.3f", key="fx_min")
        f_max = cf3.number_input("Máx", value=10.0, format="%.3f", key="fx_max")
        f_unid = cf4.text_input("Unidade", value="", key="fx_unid")
        if st.button("Salvar faixa personalizada", key="btn_save_fx"):
            if f_max <= f_min:
                st.warning("O valor máximo deve ser maior que o mínimo.")
            else:
                salvar_registro(
                    paciente, _hoje_br().isoformat(), TIPO_FAIXA, "", f"Faixa personalizada para {p_faixa}",
                    {p_faixa: {"ref_min": f_min, "ref_max": f_max, "unidade": f_unid.strip()}}, {},
                )
                st.success("Faixa personalizada salva!")
                st.rerun()

        st.divider()
        st.markdown("### 🧩 Catálogo de Parâmetros / Apelidos Personalizados")
        cc1, cc2, cc3 = st.columns([2, 1, 1])
        cat_nome = cc1.text_input("Nome padrão", placeholder="Ex: Relação A/G", key="cat_nome")
        cat_unid = cc2.text_input("Unidade padrão", placeholder="Ex: g/dL", key="cat_unid")
        cat_grp = cc3.selectbox("Grupo", _GRUPOS_PARAMETROS_CATALOGO, key="cat_grp")
        cat_aliases = st.text_input("Apelidos separados por vírgula", placeholder="Ex: albumina/globulina, relacao a g", key="cat_aliases")
        if st.button("Salvar no catálogo", key="btn_save_cat"):
            if cat_nome.strip():
                registrar_parametro_personalizado(
                    paciente, cat_nome.strip(), cat_unid.strip(), cat_grp,
                    [a.strip() for a in cat_aliases.split(",") if a.strip()],
                )
                st.success("Catálogo atualizado!")
                st.rerun()
        if catalogo:
            for item in catalogo:
                ca, cb = st.columns([4, 1])
                ca.caption(f"**{item['nome_padrao']}** ({item['grupo']} · {item['unidade_padrao'] or '—'}) — apelidos: {', '.join(item['aliases']) or '—'}")
                if cb.button("Remover", key=f"rm_cat_{item['nome_padrao']}"):
                    remover_parametro_personalizado(paciente, item["nome_padrao"])
                    st.rerun()
