"""Helper diskusi hasil model AI menggunakan Groq API + penyimpanan riwayat ke MongoDB."""

from groq import Groq
import streamlit as st

import db

DEFAULT_MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = (
    "Kamu adalah asisten pengajar Sains Data & Artificial Intelligence. "
    "Jawab selalu dalam Bahasa Indonesia yang jelas, ringkas, dan teknis namun mudah dipahami. "
    "Tugasmu membantu mahasiswa menganalisis metrik evaluasi model (Regresi/Klasifikasi/Klasterisasi), "
    "membandingkan kelebihan/kekurangan antar model, dan menyarankan perbaikan konkret."
)


def _get_api_key():
    try:
        key = st.secrets["groq"]["api_key"]
        return key.strip() if key else None
    except Exception:
        return None


def ask_groq(messages, summary_text=""):
    """Kirim riwayat pesan ke Groq Chat Completions API dan kembalikan teks balasan."""
    api_key = _get_api_key()
    if not api_key:
        raise RuntimeError(
            "API key Groq belum diatur di `st.secrets['groq']['api_key']`."
        )
    client = Groq(api_key=api_key)
    sys_content = SYSTEM_PROMPT
    if summary_text:
        sys_content += f"\n\nKonteks eksperimen aktif:\n{summary_text}"
    resp = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[{"role": "system", "content": sys_content}] + messages,
        temperature=0.4,
        max_tokens=700,
    )
    return resp.choices[0].message.content


def render_groq_discussion(context_key, summary_text):
    """Tampilkan tombol 'Diskusikan dengan AI' dan antarmuka chat persisten."""
    st.divider()
    st.subheader("Diskusi Hasil dengan Groq AI")

    if not _get_api_key():
        st.warning(
            "Groq API key belum terpasang. Tambahkan `[groq]` dengan `api_key = \"gsk_...\"` "
            "di `.streamlit/secrets.toml` (lokal) dan di menu **Secrets** Streamlit Cloud."
        )
        return

    state_key = f"groq_chat_{context_key}"
    err_key = f"groq_err_{context_key}"
    if state_key not in st.session_state:
        try:
            saved = db.load_chat_history(context_key, limit=20)
            st.session_state[state_key] = [
                {"role": m["role"], "content": m["content"]} for m in saved
            ]
        except Exception:
            st.session_state[state_key] = []

    col_btn, col_clr = st.columns([3, 1])
    with col_btn:
        trigger = st.button(
            "Diskusikan dengan AI",
            key=f"btn_groq_{context_key}",
            type="primary",
        )
    with col_clr:
        if st.button("Reset Chat", key=f"btn_clr_{context_key}"):
            st.session_state[state_key] = []
            st.session_state.pop(err_key, None)
            st.rerun()

    if trigger:
        st.session_state.pop(err_key, None)
        prompt = (
            "Berikut ringkasan hasil eksperimen model saya:\n\n"
            f"{summary_text}\n\n"
            "Tolong jelaskan arti metrik tersebut, bandingkan performa/karakteristiknya, "
            "dan berikan saran perbaikan yang praktis."
        )
        st.session_state[state_key].append({"role": "user", "content": prompt})
        try:
            db.insert_chat_message(context_key, "user", prompt)
        except Exception:
            pass
        with st.spinner("Menghubungi Groq LLM..."):
            try:
                reply = ask_groq(st.session_state[state_key], summary_text=summary_text)
                st.session_state[state_key].append({"role": "assistant", "content": reply})
                try:
                    db.insert_chat_message(context_key, "assistant", reply)
                except Exception:
                    pass
            except Exception as e:
                st.session_state[err_key] = f"Gagal memanggil Groq API: {e}"

    if st.session_state.get(err_key):
        st.error(st.session_state[err_key])

    for msg in st.session_state[state_key]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_msg = st.chat_input(
        "Tanyakan sesuatu tentang hasil model ini...",
        key=f"chat_in_{context_key}",
    )
    if user_msg:
        st.session_state.pop(err_key, None)
        st.session_state[state_key].append({"role": "user", "content": user_msg})
        try:
            db.insert_chat_message(context_key, "user", user_msg)
        except Exception:
            pass
        with st.spinner("Groq AI sedang mengetik..."):
            try:
                reply = ask_groq(st.session_state[state_key], summary_text=summary_text)
                st.session_state[state_key].append({"role": "assistant", "content": reply})
                try:
                    db.insert_chat_message(context_key, "assistant", reply)
                except Exception:
                    pass
            except Exception as e:
                st.session_state[err_key] = f"Gagal memanggil Groq API: {e}"
        st.rerun()
