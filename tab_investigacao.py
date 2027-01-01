import pandas as pd
import streamlit as st

from core.clinical_engine import (
    construir_dossie_clinico_completo,
    gerar_investigacao_integrada,
    pre_triar_dossie_com_llm_free,
)
from core.config import _hoje_br, _s
from core.db import salvar_exame_solicitado
from core.exams import (
    cruzar_medicamentos_parametros,
    medicamentos_para_cruzamento,
    montar_tratamentos,
    perfil_parametros,
)
from core.literature import (
    buscar_artigos_europepmc,
    buscar_literatura_cruzada,
    buscar_literatura_integrada,
    gerar_sintese_causas_literatura,
    gerar_sintese_cruzada_literatura,
    termos_busca_veterinaria,
)


def _render_bloco_exames_sugeridos(paciente, ok_ex, exames_sug, prefixo_key):
    if not exames_sug:
        return
    st.markdown("### 📋 Exames complementares sugeridos para discutir com o veterinário")
    if not ok_ex:
        st.caption("Crie a tabela `exames_solicitados` na aba **Exames a Solicitar** para salvar com 1 clique.")
    for idx, ex in enumerate(exames_sug):
        nome = _s(ex.get("nome_exame"))
        if not nome:
            continue
        prio = _s(ex.get("prioridade")) or "Rotina"
        just = _s(ex.get("justificativa"))
        prep = _s(ex.get("preparo"))
        c1, c2 = st.columns([4, 1.3])
        c1.markdown(f"- **{nome}** (`{prio}`): {just}" + (f"  \n  *Preparo:* {prep}" if prep else ""))
        if ok_ex and c2.button("➕ Enviar para Exames", key=f"{prefixo_key}_add_ex_{idx}", use_container_width=True):
            salvou = salvar_exame_solicitado(
                paciente, nome, just, prio if prio in ("Alta", "Média", "Rotina") else "Rotina",
                prep, origem="Investigação IA",
            )
            if salvou:
                st.success(f"'{nome}' enviado para Exames a Solicitar!")
            else:
                st.info(f"'{nome}' já está em aberto na lista de exames.")


def render_tab_investigacao(paciente, especie, raca, idade_texto, df_pac, df_ex, tend, df_eventos, df_ex_sol, ok_ex):
    st.subheader("🔬 Investigação Clínica Integrada (Literatura Científica + 4 Pilares)")
    st.info(
        "**Aviso importante:** Esta ferramenta organiza hipóteses baseadas nos seus dados e em artigos veterinários "
        "(Europe PMC / PubMed) para preparar perguntas ao médico-veterinário. **Não substitui consulta, diagnóstico nem prescrição veterinária.**"
    )

    tab_4p, tab_cruz, tab_param = st.tabs([
        "🧠 Investigação Completa (4 Pilares)",
        "🔗 Cruzamento Exames × Medicamentos",
        "🔍 Analisar 1 Parâmetro",
    ])

    # ==================== ABA 1: INVESTIGAÇÃO COMPLETA (4 PILARES) ====================
    with tab_4p:
        st.caption(
            "Cruza simultaneamente **Exames + Eventos Comportamentais/FRR + Dieta + Medicamentos** "
            "com pré-triagem em LLM econômico (Groq/free), busca em literatura veterinária (Europe PMC/PubMed) "
            "e síntese final com hipóteses diferenciais e exames sugeridos."
        )
        c1, c2 = st.columns([1, 2.5])
        janela = c1.slider("Janela de eventos comportamentais (dias)", 15, 180, 60, step=15, key="inv_janela")
        foco = c2.text_input(
            "Dúvida ou foco principal do tutor (opcional)",
            placeholder="Ex: Por que está mais sonolento e com respiração acelerada à noite?",
            key="inv_foco",
        )

        dossie = construir_dossie_clinico_completo(
            paciente, especie, raca, idade_texto, df_pac, df_ex, tend,
            df_eventos=df_eventos, df_exames_sol=df_ex_sol, janela_eventos_dias=janela,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Exames alterados/piorando", len(dossie["exames_alterados_ou_piorando"]))
        m2.metric(f"Eventos ({janela}d)", dossie["comportamento_e_eventos"]["total_eventos"])
        m3.metric("Medicamentos no dossiê", len(dossie["medicamentos"]))
        m4.metric("Dietas registradas", len(dossie["dietas"]))

        if dossie["alertas_locais_detectados"]:
            st.warning("**Achados rápidos locais:**\n" + "\n".join(f"- {a}" for a in dossie["alertas_locais_detectados"]))

        with st.expander("📄 Ver dossiê consolidado que será enviado à IA"):
            st.json(dossie)

        if st.button("🚀 Executar Investigação Completa (4 Pilares + PubMed/Europe PMC)", type="primary", use_container_width=True, key="btn_inv_4p"):
            with st.spinner("1/3 Pré-triando dossiê com LLM econômico..."):
                triagem, prov_tri = pre_triar_dossie_com_llm_free(dossie)
            with st.spinner("2/3 Buscando artigos científicos veterinários (Europe PMC / PubMed)..."):
                artigos = buscar_literatura_integrada(especie, triagem.get("queries_pubmed_en") or [], limite_total=10)
            with st.spinner("3/3 Gerando hipóteses diferenciais e lista de exames sugeridos..."):
                resultado, prov_final = gerar_investigacao_integrada(dossie, triagem, artigos, foco_tutor=foco)
            if resultado:
                st.session_state["inv_4p_res"] = {
                    "triagem": triagem, "prov_tri": prov_tri,
                    "artigos": artigos, "resultado": resultado, "prov_final": prov_final,
                }

        pack = st.session_state.get("inv_4p_res")
        if pack:
            res = pack["resultado"]
            st.caption(f"Pré-triagem: **{pack['prov_tri']}** · Síntese final: **{pack['prov_final']}** · Artigos encontrados: **{len(pack['artigos'])}**")
            st.markdown("### 🧩 Síntese Clínica Integrada")
            st.write(res.get("sintese_clinica_integrada", ""))

            if res.get("sinais_de_alerta_para_urgencia"):
                st.error("**🚨 Quando procurar atendimento de urgência:**\n" + "\n".join(f"- {s}" for s in res["sinais_de_alerta_para_urgencia"]))

            st.markdown("### 🔎 Hipóteses Diagnósticas Possíveis (para discutir com o veterinário)")
            for h in res.get("hipoteses_possiveis") or []:
                prob = _s(h.get("probabilidade_relativa"))
                with st.expander(f"**{h.get('hipotese', 'Hipótese')}** — `{prob}`", expanded=True):
                    if h.get("evidencias_a_favor"):
                        st.markdown("**Evidências a favor nos seus dados:**")
                        for ev_a in h["evidencias_a_favor"]:
                            st.markdown(f"- {ev_a}")
                    if _s(h.get("o_que_nao_explica")):
                        st.markdown(f"**O que não explica totalmente:** {h['o_que_nao_explica']}")
                    if _s(h.get("relacao_dieta_medicamentos")):
                        st.markdown(f"**Relação com dieta/medicamentos:** {h['relacao_dieta_medicamentos']}")
                    if _s(h.get("o_que_diferenciar")):
                        st.markdown(f"**Como diferenciar clinicamente:** {h['o_que_diferenciar']}")
                    if h.get("fontes"):
                        st.caption(f"Fontes citadas: {', '.join(f'[{f}]' for f in h['fontes'])}")

            if res.get("impacto_dieta_e_medicamentos"):
                st.markdown("### 💊🥣 Impacto da Dieta e Medicamentos")
                for imp in res["impacto_dieta_e_medicamentos"]:
                    st.markdown(f"- **[{imp.get('tipo', '')}] {imp.get('item', '')}:** {imp.get('observacao', '')}")

            _render_bloco_exames_sugeridos(paciente, ok_ex, res.get("exames_sugeridos") or [], "inv4p")

            if res.get("perguntas_para_o_veterinario"):
                st.markdown("### ❓ Perguntas sugeridas para levar ao veterinário")
                for p in res["perguntas_para_o_veterinario"]:
                    st.markdown(f"- {p}")

            if pack["artigos"]:
                with st.expander(f"📚 Artigos científicos consultados ({len(pack['artigos'])})"):
                    for i, a in enumerate(pack["artigos"], 1):
                        link = f" ([abrir]({a['url']}))" if a.get("url") else ""
                        st.markdown(f"**[{i}] {a['titulo']}** — *{a['revista']}*, {a['ano']} · `{a['id']}`{link}")

            if _s(res.get("limites_da_analise")):
                st.caption(f"ℹ️ {res['limites_da_analise']}")

    # ==================== ABA 2: CRUZAMENTO EXAMES x MEDICAMENTOS ====================
    with tab_cruz:
        if df_ex is None or df_ex.empty:
            st.info("Registre exames numéricos para usar o cruzamento com medicamentos.")
        else:
            perfis = perfil_parametros(df_ex, tend)
            padrao_sel = [p["parametro"] for p in perfis if p["alterado"]][:6] or [p["parametro"] for p in perfis[:3]]
            todos_p = [p["parametro"] for p in perfis]
            sel_p = st.multiselect("Parâmetros a cruzar", todos_p, default=padrao_sel, key="cruz_params")
            trat = montar_tratamentos(df_pac)
            meds = medicamentos_para_cruzamento(trat, df_ex["data"].max())

            if sel_p and meds:
                df_cruz = cruzar_medicamentos_parametros(df_ex, meds, sel_p)
                if not df_cruz.empty:
                    st.markdown("**📊 Comparação Antes × Depois do início dos medicamentos**")
                    st.dataframe(df_cruz, use_container_width=True, hide_index=True)
                else:
                    st.caption("Sem exames antes e depois do início dos mesmos medicamentos para os parâmetros selecionados.")
            else:
                df_cruz = pd.DataFrame()

            if sel_p and st.button("🔎 Pesquisar literatura cruzada (Exames + Remédios)", key="btn_cruz_lit"):
                perfis_sel = [p for p in perfis if p["parametro"] in sel_p]
                with st.spinner("Consultando Europe PMC / PubMed e sintetizando..."):
                    arts = buscar_literatura_cruzada(especie, perfis_sel, meds)
                    res_c, prov_c = gerar_sintese_cruzada_literatura(especie, perfis_sel, meds, df_cruz, arts)
                if res_c:
                    st.session_state["inv_cruz_res"] = (res_c, arts, prov_c)

            if "inv_cruz_res" in st.session_state:
                res_c, arts_c, prov_c = st.session_state["inv_cruz_res"]
                st.caption(f"Gerado por **{prov_c}** · {len(arts_c)} artigo(s)")
                st.write(res_c.get("visao_conjunta", ""))
                for hc in res_c.get("hipoteses_comuns") or []:
                    st.markdown(f"- **{hc.get('hipotese', '')}** ({', '.join(hc.get('parametros_relacionados') or [])}): {hc.get('explicacao', '')}")
                for rm in res_c.get("possivel_relacao_medicamentos") or []:
                    st.markdown(f"- 💊 **{rm.get('medicamento', '')} × {rm.get('parametro', '')}:** {rm.get('relacao', '')}")
                _render_bloco_exames_sugeridos(paciente, ok_ex, res_c.get("exames_sugeridos") or [], "cruz")

    # ==================== ABA 3: ANALISAR 1 PARÂMETRO ====================
    with tab_param:
        if df_ex is None or df_ex.empty:
            st.info("Registre exames numéricos para investigar parâmetros individuais.")
        else:
            params = sorted(df_ex["parametro"].unique().tolist())
            p_sel = st.selectbox("Escolha o parâmetro", params, key="inv1_param")
            g = df_ex[df_ex["parametro"] == p_sel].sort_values("data")
            ult = g.iloc[-1]
            rmin, rmax = ult["ref_min"], ult["ref_max"]
            from core.exams import classificar_valor
            sit = classificar_valor(ult["valor"], rmin, rmax)
            st.caption(f"Último valor: **{ult['valor']:g} {ult['unidade']}** · Situação: **{sit}**")

            if st.button("📚 Buscar causas na literatura veterinária", key="btn_inv1"):
                consulta = termos_busca_veterinaria(p_sel, sit, especie)
                with st.spinner("Consultando artigos veterinários..."):
                    arts = buscar_artigos_europepmc(consulta, limite=6)
                    res1, prov1 = gerar_sintese_causas_literatura(p_sel, especie, ult["valor"], rmin, rmax, sit, arts)
                if res1:
                    st.session_state["inv1_res"] = (res1, arts, prov1)

            if "inv1_res" in st.session_state:
                res1, arts1, prov1 = st.session_state["inv1_res"]
                st.caption(f"Gerado por **{prov1}** · {len(arts1)} artigo(s)")
                st.write(res1.get("resumo_geral", ""))
                for c in res1.get("causas_possiveis") or []:
                    st.markdown(f"- **{c.get('causa', '')}**: {c.get('como_explica', '')}  \n  *Observar:* {c.get('o_que_observar', '')} | *Exames:* {c.get('exames_complementares', '')}")
                if res1.get("perguntas_para_veterinario"):
                    st.markdown("**Perguntas para o veterinário:**")
                    for q in res1["perguntas_para_veterinario"]:
                        st.markdown(f"- {q}")
                if arts1:
                    with st.expander("Artigos consultados"):
                        for i, a in enumerate(arts1, 1):
                            link = f" ([abrir]({a['url']}))" if a.get("url") else ""
                            st.markdown(f"[{i}] {a['titulo']} — *{a['revista']}*, {a['ano']}{link}")
