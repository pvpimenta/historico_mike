import json
from PIL import Image
import streamlit as st

from core.ai_client import ler_exame_com_ia
from core.config import _hoje_br, _s, parse_data
from core.db import salvar_registro
from core.exams import (
    buscar_duplicados,
    detectar_duplicidades_parametros,
    normalizar_itens,
    normalizar_parametros,
    tabela_conferencia,
    tabelas_itens,
)
from core.ocr import extrair_texto_imagem, extrair_texto_pdf


def render_tab_registro(paciente, especie, df_pac):
    st.subheader("📥 Registrar Novo Exame, Receita ou Documento")
    st.caption("Envie fotos, PDFs ou cole o texto do laudo. A IA extrai data, parâmetros com faixa de referência, medicações e retornos.")

    col_up1, col_up2 = st.columns([2, 1])
    with col_up1:
        arquivos = st.file_uploader(
            "Fotos do laudo/receita ou arquivo PDF",
            type=["pdf", "jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key="reg_uploader",
        )
    with col_up2:
        data_padrao = st.date_input("Data padrão (se não constar no laudo)", value=_hoje_br(), format="DD/MM/YYYY", key="reg_data_padrao")

    texto_manual = st.text_area(
        "Ou cole o texto do documento / anotações da consulta",
        height=110,
        placeholder="Cole aqui resultados de exame, receita, ou observações...",
        key="reg_texto_manual",
    )

    if st.button("✨ Analisar com IA", type="primary", use_container_width=True, key="btn_analisar_doc"):
        imagens, textos = [], []
        if texto_manual.strip():
            textos.append(texto_manual.strip())
        for arq in arquivos or []:
            if arq.name.lower().endswith(".pdf"):
                t_pdf = extrair_texto_pdf(arq)
                if t_pdf.strip():
                    textos.append(t_pdf.strip())
            else:
                img = Image.open(arq)
                imagens.append(img)
        texto_total = "\n\n".join(textos)
        if not texto_total.strip() and not imagens:
            st.warning("Envie pelo menos um arquivo (PDF/imagem) ou cole o texto do documento.")
        else:
            with st.spinner("Lendo documento com IA..."):
                dados, prov = ler_exame_com_ia(texto_total, imagens=imagens, data_fallback=data_padrao.isoformat())
            if dados:
                st.session_state["reg_rascunho"] = dados
                st.session_state["reg_provedor"] = prov
                st.success(f"Documento analisado com **{prov}**! Revise abaixo antes de salvar.")

    rasc = st.session_state.get("reg_rascunho")
    st.divider()
    st.markdown("### 📝 Conferência e Salvamento")

    data_init = parse_data((rasc or {}).get("data")) or _hoje_br()
    c1, c2, c3 = st.columns(3)
    data_doc = c1.date_input("Data do documento", value=data_init, format="DD/MM/YYYY", key="reg_conf_data")
    tipo_doc = c2.text_input("Tipo de documento", value=_s((rasc or {}).get("tipo_documento")) or "Exame", key="reg_conf_tipo")
    medico = c3.text_input("Veterinário / Clínica / Lab", value=_s((rasc or {}).get("medico")), key="reg_conf_medico")
    resumo = st.text_area("Resumo clínico", value=_s((rasc or {}).get("resumo")), height=90, key="reg_conf_resumo")

    params_brutos = (rasc or {}).get("parametros") or {}
    itens_brutos = (rasc or {}).get("itens") or {}

    if params_brutos:
        dups_p = detectar_duplicidades_parametros(params_brutos)
        if dups_p:
            st.warning("Alguns nomes de parâmetros apontaram para o mesmo exame padrão (mantido o primeiro):")
            st.dataframe(dups_p, use_container_width=True, hide_index=True)
        st.markdown("**📊 Parâmetros detectados (confira antes de salvar)**")
        df_conf = tabela_conferencia(params_brutos, especie=especie)
        if not df_conf.empty:
            st.dataframe(df_conf, use_container_width=True, hide_index=True)

    tabs_it = tabelas_itens(itens_brutos)
    for titulo_it, df_it in tabs_it.items():
        st.markdown(f"**{titulo_it}**")
        st.dataframe(df_it, use_container_width=True, hide_index=True)

    with st.expander("⚙️ Editar JSON de parâmetros e itens (avançado)"):
        params_txt = st.text_area("Parâmetros (JSON)", value=json.dumps(params_brutos, ensure_ascii=False, indent=2), height=160, key="reg_json_params")
        itens_txt = st.text_area("Itens — medicamentos/achados/retornos (JSON)", value=json.dumps(itens_brutos, ensure_ascii=False, indent=2), height=160, key="reg_json_itens")

    params_finais, itens_finais, json_ok = params_brutos, itens_brutos, True
    try:
        params_finais = normalizar_parametros(json.loads(params_txt))
        itens_finais = normalizar_itens(json.loads(itens_txt))
    except Exception as e:
        json_ok = False
        st.error(f"JSON inválido na edição avançada: {e}")

    dups = buscar_duplicados(df_pac, paciente, data_doc, tipo_doc, params_finais, resumo, medico=medico) if json_ok else []
    if dups:
        st.warning("⚠️ Possível registro duplicado encontrado no histórico:")
        st.dataframe(dups, use_container_width=True, hide_index=True)

    col_b1, col_b2 = st.columns([2, 1])
    with col_b1:
        if st.button("💾 Salvar no Histórico", type="primary", disabled=not json_ok, use_container_width=True, key="btn_salvar_reg"):
            if not resumo.strip() and not params_finais and not itens_finais:
                st.warning("Preencha o resumo ou extraia ao menos um parâmetro/item.")
            else:
                salvou = salvar_registro(paciente, data_doc.isoformat(), tipo_doc.strip() or "Exame", medico.strip(), resumo.strip(), params_finais, itens_finais)
                if salvou:
                    st.session_state.pop("reg_rascunho", None)
                    st.success("Registro salvo com sucesso!")
                    st.rerun()
                else:
                    st.info("Um registro idêntico já existe no banco de dados.")
    with col_b2:
        if rasc and st.button("🗑️ Limpar rascunho", use_container_width=True, key="btn_limpar_rasc"):
            st.session_state.pop("reg_rascunho", None)
            st.rerun()
