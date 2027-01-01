"""Criptografia Fernet (AES-128-CBC + HMAC-SHA256) e Storage sob demanda (lazy loading)."""

from io import BytesIO
import re
import uuid
from cryptography.fernet import Fernet, InvalidToken
from PIL import Image, ImageOps
import streamlit as st

from core.db import get_supabase


def obter_bucket_midia():
    return str(st.secrets.get("MEDIA_BUCKET", "eventos-media")).strip() or "eventos-media"


def obter_fernet():
    chave = str(st.secrets.get("MEDIA_ENCRYPTION_KEY", "")).strip()
    if not chave:
        return None
    try:
        return Fernet(chave.encode("utf-8"))
    except Exception:
        return None


def criptografia_configurada():
    return obter_fernet() is not None


def gerar_nova_chave_fernet():
    return Fernet.generate_key().decode("utf-8")


def comprimir_e_criptografar_imagem(arquivo_ou_bytes, fernet=None, lado_max=1280, qualidade=78):
    f = fernet or obter_fernet()
    if f is None:
        raise ValueError("MEDIA_ENCRYPTION_KEY não configurada ou inválida em st.secrets.")
    if isinstance(arquivo_ou_bytes, Image.Image):
        img = arquivo_ou_bytes
        tamanho_orig = 0
    elif isinstance(arquivo_ou_bytes, (bytes, bytearray)):
        tamanho_orig = len(arquivo_ou_bytes)
        img = Image.open(BytesIO(arquivo_ou_bytes))
    else:
        raw = arquivo_ou_bytes.getvalue() if hasattr(arquivo_ou_bytes, "getvalue") else arquivo_ou_bytes.read()
        tamanho_orig = len(raw)
        img = Image.open(BytesIO(raw))

    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((lado_max, lado_max), Image.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="WEBP", quality=qualidade, method=4)
    webp_bytes = buf.getvalue()
    enc_bytes = f.encrypt(webp_bytes)
    meta = {
        "mime": "image/webp", "largura": img.width, "altura": img.height,
        "bytes_original": tamanho_orig, "bytes_comprimido": len(webp_bytes),
        "bytes_criptografado": len(enc_bytes),
    }
    return enc_bytes, meta


def descriptografar_imagem(enc_bytes, fernet=None):
    f = fernet or obter_fernet()
    if f is None:
        raise ValueError("MEDIA_ENCRYPTION_KEY não configurada ou inválida em st.secrets.")
    try:
        return f.decrypt(enc_bytes)
    except InvalidToken as e:
        raise ValueError("Chave MEDIA_ENCRYPTION_KEY incorreta ou arquivo corrompido.") from e


def _slug_seguro(texto):
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(texto or "pet").strip())
    return s.strip("_")[:40] or "pet"


def enviar_foto_evento(paciente, uploaded_file, legenda=""):
    enc_bytes, meta = comprimir_e_criptografar_imagem(uploaded_file)
    bucket = obter_bucket_midia()
    nome_arq = f"{_slug_seguro(paciente)}/{uuid.uuid4().hex}.webp.enc"
    get_supabase().storage.from_(bucket).upload(
        path=nome_arq,
        file=enc_bytes,
        file_options={"content-type": "application/octet-stream", "upsert": "false"},
    )
    return {
        "bucket": bucket, "path": nome_arq,
        "nome_original": getattr(uploaded_file, "name", "foto"),
        "legenda": str(legenda or "").strip(), "criptografado": True, **meta,
    }


def baixar_foto_evento(item_midia):
    bucket = item_midia.get("bucket") or obter_bucket_midia()
    path = item_midia.get("path")
    if not path:
        raise ValueError("Caminho da mídia ausente no registro.")
    enc_bytes = get_supabase().storage.from_(bucket).download(path)
    return descriptografar_imagem(enc_bytes)


def excluir_fotos_evento(lista_midias):
    if not lista_midias:
        return
    por_bucket = {}
    for m in lista_midias:
        if isinstance(m, dict) and m.get("path"):
            por_bucket.setdefault(m.get("bucket") or obter_bucket_midia(), []).append(m["path"])
    sb = get_supabase()
    for bucket, paths in por_bucket.items():
        try:
            sb.storage.from_(bucket).remove(paths)
        except Exception:
            pass
