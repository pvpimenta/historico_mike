import json
import pandas as pd
import streamlit as st

from core.ai_client import executar_ia_com_fallback, _chamar_gemini, _chamar_groq
from core.config import _hoje_br, _s, formatar_data_br, parse_data
from core.db import atualizar_registro, excluir_registro
from core.exams import _como_dict, grupos_duplicados, normalizar_itens, normalizar_parametros, resumir_parametros, tabelas_itens
from core.reports import construir_texto_relatorio, gerar_pdf_bytes


def render_tab_historico(paciente, especie, raca, idade_texto, df_pac):
    st.subheader("📚 Histórico Clínico e Exportação PDF")
    if df_pac is None or df_pac.empty:
        st.info("Nenhum registro salvo para este paciente ainda.")
        return

    df_ord = df_pac.copy()
    df_ord["_dt"] = df_ord["data"].map(parse_data)
    df_ord = df_ord.sort_values("_dt", ascending=False, na_position="last")

    # Busca e filtro
    c_f1, c_f2 = st.columns([2, 1])
    termo = c_f1.text_input("🔎 Buscar no histórico", placeholder="Ex: creatinina, receita, Dr. João...", key="hist_busca").strip().lower()
    tipos = ["Todos"] + sorted(df_ord["tipo_documento"].dropna().astype(str).unique().tolist())
    tipo_sel = c_f2.selectbox("Tipo de documento", tipos, key="hist_tipo")

    df_f = df_ord.copy()
    if tipo_sel != "Todos":
        df_f = df_f[df_f["tipo_documento"].astype(str) == tipo_sel]
    if termo:
        mask = (
            df_f["resumo"].fillna("").astype(str).str.lower().str.contains(termo, regex=False)
            | df_f["medico"].fillna("").astype(str).str.lower().str.contains(termo, regex=False)
            | df_f["tipo_documento"].fillna("").astype(str).str.lower().str.contains(termo, regex=False)
            | df_f["parametros"].fillna("").astype(str).str.lower().str.contains(termo, regex=False)
        )
        df_f = df_f[mask]

    # Detector de duplicados
    dups = grupos_duplicados(df_pac, paciente)
    if dups:
        with st.expander(f"🧹 {len(dups)} grupo(s) de registros possivelmente duplicados"):
            for i, grupo in enumerate(dups, 1):
                st.markdown(f"**Grupo {i}** — mantido sugerido: `#{grupo[0].get('id')}` ({formatar_data_br(grupo[0].get('data'))})")
                for m in grupo[1:]:
                    c_d1, c_d2 = st.columns([4, 1])
                    c_d1.caption(f"Duplicado #{m.get('id')} · {m.get('tipo_documento')} · {_s(m.get('resumo'))[:90]}")
                    if c_d2.button("Excluir", key=f"del_dup_{m.get('id')}"):
                        excluir_registro(m.get("id"))
                        st.rerun()

    # Exportação PDF / Resumo IA
    with st.expander("📄 Gerar Relatório Clínico / Exportar PDF para o Veterinário"):
        if st.button("✨ Gerar resumo executivo com IA", key="btn_resumo_ia_hist"):
            linhas = [
                f"[{formatar_data_br(r.get('data'))}] {r.get('tipo_documento')}: {_s(r.get('resumo'))} | {resumir_parametros(r.get('parametros'))}"
                for _, r in df_f.head(40).iterrows()
            ]
            prompt = (
                f"Crie um resumo clínico veterinário objetivo e cronológico para o paciente {paciente} "
                f"({raca or 'raça não informada'}, {idade_texto or 'idade não informada'}), destacando evoluções, "
                f"diagnósticos/achados e tratamentos em curso:\n\n" + "\n".join(linhas)
            )
            with st.spinner("Gerando resumo clínico..."):
                txt, prov = executar_ia_com_fallback(lambda: _chamar_gemini(prompt), lambda: _chamar_groq(prompt), "resumo clínico")
            if txt:
                st.session_state["hist_resumo_ia"] = txt
                st.success(f"Resumo gerado ({prov}).")

        resumo_ia = st.session_state.get("hist_resumo_ia", "")
        if resumo_ia:
            st.markdown(resumo_ia)

        texto_rel = construir_texto_relatorio(paciente, idade_texto, raca, resumo_ia, df_f)
        pdf_bytes = gerar_pdf_bytes(f"Relatorio Clinico - {paciente}", texto_rel)
        st.download_button(
            "⬇️ Baixar Relatório em PDF",
            data=pdf_bytes,
            file_name=f"relatorio_{paciente}_{_hoje_br().isoformat()}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    st.caption(f"Exibindo **{len(df_f)}** registro(s).")
    for _, row in df_f.iterrows():
        rid = row.get("id")
        titulo = f"📅 {formatar_data_br(row.get('data'))} · **{row.get('tipo_documento', 'Registro')}** — {_s(row.get('medico')) or 'Sem vet/lab'}"
        with st.expander(titulo):
            st.write(_s(row.get("resumo")) or "_Sem resumo textual._")
            p_res = resumir_parametros(row.get("parametros"))
            if p_res:
                st.caption(f"**Parâmetros:** {p_res}")
            for t_it, df_it in tabelas_itens(row.get("itens")).items():
                st.markdown(f"**{t_it}**")
                st.dataframe(df_it, use_container_width=True, hide_index=True)

            c_e1, c_e2 = st.columns([3, 1])
            with c_e1:
                if st.checkbox("Editar este registro", key=f"chk_edit_{rid}"):
                    ed_data = st.date_input("Data", value=parse_data(row.get("data")) or _hoje_br(), format="DD/MM/YYYY", key=f"ed_d_{rid}")
                    ed_tipo = st.text_input("Tipo", value=_s(row.get("tipo_documento")), key=f"ed_t_{rid}")
                    ed_med = st.text_input("Vet/Lab", value=_s(row.get("medico")), key=f"ed_m_{rid}")
                    ed_res = st.text_area("Resumo", value=_s(row.get("resumo")), key=f"ed_r_{rid}")
                    ed_par = st.text_area("Parâmetros (JSON)", value=json.dumps(_como_dict(row.get("parametros")), ensure_ascii=False, indent=2), height=120, key=f"ed_p_{rid}")
                    ed_it = st.text_area("Itens (JSON)", value=json.dumps(normalizar_itens(row.get("itens")), ensure_ascii=False, indent=2), height=120, key=f"ed_i_{rid}")
                    if st.button("Salvar alterações", key=f"btn_save_{rid}", type="primary"):
                        try:
                            atualizar_registro(rid, ed_data.isoformat(), ed_tipo, ed_med, ed_res, normalizar_parametros(json.loads(ed_par)), normalizar_itens(json.loads(ed_it)))
                            st.success("Registro atualizado!")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Erro ao atualizar: {e}")
            with c_e2:
                if st.button("🗑️ Excluir", key=f"btn_del_{rid}"):
                    excluir_registro(rid)
                    st.rerun()
