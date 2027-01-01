import datetime
import streamlit as st

from core.clinical_engine import detectar_sinais_alerta_local
from core.config import FORMATO_DATA_BR, _hoje_br, _s, formatar_data_hora_br, parse_data
from core.db import lembretes_do_paciente
from core.exams import alertas_dashboard, doses_do_dia, montar_tratamentos


def render_painel_hoje(paciente, df_pac, df_ex, tend, df_eventos, df_ex_sol):
    hoje = _hoje_br()
    trat = montar_tratamentos(df_pac)
    doses_hoje = doses_do_dia(trat, hoje) if not trat.empty else []

    lembretes = lembretes_do_paciente(df_pac)
    proximos = [l for l in lembretes if l["data"] >= hoje and (l["data"] - hoje).days <= 14]
    atrasados = [l for l in lembretes if l["data"] < hoje]

    ex_pendentes = 0
    if df_ex_sol is not None and not df_ex_sol.empty:
        ex_pendentes = int((~df_ex_sol["status"].isin(["Realizado", "Descartado"])).sum())

    alertas_ex = alertas_dashboard(tend) if (tend is not None and not tend.empty) else {"piorando": [], "persistente": []}
    n_alertas_ex = len(alertas_ex.get("piorando", [])) + len(alertas_ex.get("persistente", []))

    eventos_7d = 0
    alertas_ev = []
    if df_eventos is not None and not df_eventos.empty:
        limite = hoje - datetime.timedelta(days=7)
        for _, ev in df_eventos.iterrows():
            d = parse_data(ev.get("data_hora"))
            if d and d >= limite:
                eventos_7d += 1
                al = detectar_sinais_alerta_local(
                    ev.get("categorias"), ev.get("gravidade"), ev.get("freq_respiratoria"), ev.get("energia")
                )
                for msg in al:
                    alertas_ev.append(f"[{formatar_data_hora_br(ev.get('data_hora'))}] {msg}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("💊 Doses hoje", len(doses_hoje))
    c2.metric("🔔 Lembretes (14d)", len(proximos), delta=f"{len(atrasados)} atrasado(s)" if atrasados else None, delta_color="inverse")
    c3.metric("📋 Exames a solicitar", ex_pendentes)
    c4.metric("🐾 Eventos (7 dias)", eventos_7d, delta=f"{n_alertas_ex} alerta(s) exames" if n_alertas_ex else None, delta_color="inverse")

    if alertas_ev:
        st.error("**🚨 Sinais de atenção nos últimos 7 dias:**\n" + "\n".join(f"- {a}" for a in alertas_ev[:4]))

    with st.expander("📅 Resumo rápido do dia", expanded=bool(doses_hoje or proximos or atrasados)):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**💊 Medicações previstas para hoje**")
            if doses_hoje:
                for med, n in doses_hoje:
                    st.markdown(f"- **{med}** — {n}× hoje")
            else:
                st.caption("Nenhuma dose ativa prevista para hoje.")
        with col_b:
            st.markdown("**🔔 Próximos lembretes / retornos**")
            if atrasados:
                for l in atrasados[:3]:
                    st.markdown(f"- 🔴 **{l['data'].strftime(FORMATO_DATA_BR)}**: {l['titulo']} *(atrasado)*")
            if proximos:
                for l in proximos[:5]:
                    dias = (l["data"] - hoje).days
                    quando = "hoje" if dias == 0 else f"em {dias}d"
                    st.markdown(f"- 🗓️ **{l['data'].strftime(FORMATO_DATA_BR)}** ({quando}): {l['titulo']}")
            if not atrasados and not proximos:
                st.caption("Nenhum lembrete para os próximos 14 dias.")
