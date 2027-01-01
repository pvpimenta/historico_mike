import datetime
import json
from PIL import Image
import pandas as pd
import streamlit as st

from core.config import VERSAO_APP, _hoje_br, calcular_idade
from core.crypto_media import criptografia_configurada
from core.db import (
    carregar_historico,
    carregar_perfil,
    especie_do_paciente,
    gerar_backup_json,
    registros_a_restaurar,
    restaurar_registros,
    salvar_perfil,
)
from core.exams import configurar_catalogo_parametros
from core.ocr import image_to_base64


def render_sidebar(df_hist):
    with st.sidebar:
        st.title("🐾 Relatório Pet")
        st.caption(f"v{VERSAO_APP.split(' - ')[0]}")

        pacientes = (
            sorted(df_hist["paciente"].dropna().astype(str).str.strip().unique().tolist())
            if (df_hist is not None and not df_hist.empty and "paciente" in df_hist.columns)
            else []
        )
        opcoes = pacientes + ["➕ Novo paciente..."]
        idx_padrao = 0 if pacientes else 0
        if "paciente_sel_cache" in st.session_state and st.session_state["paciente_sel_cache"] in pacientes:
            idx_padrao = pacientes.index(st.session_state["paciente_sel_cache"])

        escolha = st.selectbox("Paciente", opcoes, index=idx_padrao, key="sb_paciente_select")
        if escolha == "➕ Novo paciente...":
            paciente = st.text_input("Nome do pet", value="Meu Pet", key="sb_novo_paciente").strip() or "Meu Pet"
        else:
            paciente = escolha
        st.session_state["paciente_sel_cache"] = paciente

        df_pac = (
            df_hist[df_hist["paciente"] == paciente].copy()
            if (df_hist is not None and not df_hist.empty and "paciente" in df_hist.columns)
            else pd.DataFrame()
        )
        foto_b64, nasc_salva, raca_salva, catalogo = carregar_perfil(paciente)
        configurar_catalogo_parametros(catalogo)
        especie = especie_do_paciente(paciente, df_pac)
        idade_texto = calcular_idade(nasc_salva)

        if foto_b64:
            st.markdown(
                f'<div style="text-align:center;margin:8px 0;">'
                f'<img src="data:image/jpeg;base64,{foto_b64}" '
                f'style="width:128px;height:128px;object-fit:cover;border-radius:50%;'
                f'border:3px solid #1B4F72;box-shadow:0 2px 6px rgba(0,0,0,0.18);"></div>',
                unsafe_allow_html=True,
            )

        info_linha = " · ".join(x for x in [
            "🐱 Gato" if especie == "gato" else "🐶 Cão",
            raca_salva or None,
            idade_texto or None,
        ] if x)
        st.markdown(f"<div style='text-align:center;font-weight:600;margin-bottom:8px;'>{info_linha}</div>", unsafe_allow_html=True)

        with st.expander("✏️ Editar perfil do pet"):
            nova_raca = st.text_input("Raça / espécie", value=raca_salva, placeholder="Ex: SRD, Gato Persa, Golden Retriever")
            usar_nasc = st.checkbox("Informar data de nascimento", value=nasc_salva is not None)
            nova_nasc = (
                st.date_input(
                    "Data de nascimento",
                    value=nasc_salva or datetime.date(2020, 1, 1),
                    min_value=datetime.date(1990, 1, 1),
                    max_value=_hoje_br(),
                    format="DD/MM/YYYY",
                )
                if usar_nasc else None
            )
            foto_up = st.file_uploader("Foto do perfil", type=["jpg", "jpeg", "png", "webp"], key="sb_foto_perfil")
            if st.button("Salvar perfil", use_container_width=True):
                b64_novo = None
                if foto_up is not None:
                    img = Image.open(foto_up)
                    img.thumbnail((420, 420))
                    b64_novo = image_to_base64(img)
                salvar_perfil(paciente, foto_b64=b64_novo, data_nascimento=nova_nasc, raca=nova_raca.strip())
                st.success("Perfil atualizado!")
                st.rerun()

        st.divider()
        st.caption(
            f"🔐 Álbum criptografado (Fernet): {'**Ativo**' if criptografia_configurada() else '⚠️ Configure `MEDIA_ENCRYPTION_KEY`'}"
        )

        with st.expander("💾 Backup e Restauração"):
            backup_str = gerar_backup_json(df_hist, paciente)
            st.download_button(
                "⬇️ Baixar backup JSON",
                data=backup_str.encode("utf-8"),
                file_name=f"backup_{paciente}_{_hoje_br().isoformat()}.json",
                mime="application/json",
                use_container_width=True,
            )
            arq_rest = st.file_uploader("Restaurar backup (.json)", type=["json"], key="sb_restore_json")
            if arq_rest is not None:
                try:
                    payload = json.loads(arq_rest.getvalue().decode("utf-8"))
                    novos, pulados = registros_a_restaurar(payload, df_pac)
                    st.caption(f"Encontrados **{len(novos)}** registro(s) novo(s) ({pulados} já existentes).")
                    if novos and st.button("Importar registros novos", use_container_width=True):
                        qtd = restaurar_registros(paciente, novos)
                        st.success(f"{qtd} registro(s) importado(s)!")
                        st.rerun()
                except Exception as e:
                    st.error(f"Arquivo de backup inválido: {e}")

        if st.button("🔄 Atualizar dados", use_container_width=True):
            carregar_historico.clear()
            carregar_perfil.clear()
            st.rerun()

    return {
        "paciente": paciente,
        "df_pac": df_pac,
        "especie": especie,
        "raca": raca_salva,
        "nasc": nasc_salva,
        "idade_texto": idade_texto,
        "catalogo": catalogo,
    }
