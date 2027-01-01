import streamlit as st

from core.db import (
    carregar_eventos_comportamento,
    carregar_exames_solicitados,
    carregar_historico,
)
from core.debug_report import mostrar_painel_debug
from core.exams import analisar_tendencias, montar_df_exames
from ui.painel_hoje import render_painel_hoje
from ui.sidebar import render_sidebar
from ui.tab_comportamento import render_tab_comportamento
from ui.tab_consultas import render_tab_consultas
from ui.tab_dashboard import render_tab_dashboard
from ui.tab_exames_solicitar import render_tab_exames_solicitar
from ui.tab_historico import render_tab_historico
from ui.tab_investigacao import render_tab_investigacao
from ui.tab_lembretes import render_tab_lembretes
from ui.tab_medicamentos import render_tab_medicamentos
from ui.tab_nutricao import render_tab_nutricao
from ui.tab_registro import render_tab_registro

st.set_page_config(
    page_title="Relatório Pet — Prontuário & Investigação Clínica",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main():
    try:
        df_hist = carregar_historico()
    except Exception as e:
        st.error(
            "Não foi possível conectar ao Supabase. Verifique `SUPABASE_URL` e `SUPABASE_KEY` nos secrets.\n\n"
            f"Detalhe técnico: `{e}`"
        )
        return

    ctx = render_sidebar(df_hist)
    paciente = ctx["paciente"]
    df_pac = ctx["df_pac"]
    especie = ctx["especie"]
    raca = ctx["raca"]
    idade_texto = ctx["idade_texto"]
    catalogo = ctx["catalogo"]

    df_ex = montar_df_exames(df_pac, especie=especie)
    tend = analisar_tendencias(df_ex) if not df_ex.empty else None
    df_eventos, ok_ev = carregar_eventos_comportamento(paciente)
    df_ex_sol, ok_ex = carregar_exames_solicitados(paciente)

    st.title(f"🐾 Prontuário Clínico — {paciente}")
    render_painel_hoje(paciente, df_pac, df_ex, tend, df_eventos, df_ex_sol)

    tabs = st.tabs([
        "📥 Registrar",
        "📈 Dashboard",
        "🐾 Comportamento",
        "📋 Exames a Solicitar",
        "🔬 Investigação",
        "💊 Medicamentos",
        "🥣 Nutrição",
        "🩺 Consultas",
        "🔔 Lembretes",
        "📚 Histórico",
        "🛠️ Admin",
    ])

    with tabs[0]:
        render_tab_registro(paciente, especie, df_pac)
    with tabs[1]:
        render_tab_dashboard(paciente, especie, df_pac, df_ex, tend, catalogo, df_eventos=df_eventos)
    with tabs[2]:
        render_tab_comportamento(paciente, df_eventos, ok_ev)
    with tabs[3]:
        render_tab_exames_solicitar(paciente, df_ex_sol, ok_ex)
    with tabs[4]:
        render_tab_investigacao(paciente, especie, raca, idade_texto, df_pac, df_ex, tend, df_eventos, df_ex_sol, ok_ex)
    with tabs[5]:
        render_tab_medicamentos(paciente, df_pac)
    with tabs[6]:
        render_tab_nutricao(paciente, df_pac)
    with tabs[7]:
        render_tab_consultas(paciente, df_pac)
    with tabs[8]:
        render_tab_lembretes(paciente, df_pac)
    with tabs[9]:
        render_tab_historico(paciente, especie, raca, idade_texto, df_pac)
    with tabs[10]:
        mostrar_painel_debug(df_hist, paciente, especie, df_eventos, ok_ev, df_ex_sol, ok_ex)


if __name__ == "__main__":
    main()
