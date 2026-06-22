
import streamlit as st
import os, re, glob, zipfile
import pandas as pd
import matplotlib.pyplot as plt
from sqlalchemy import create_engine, text
import google.generativeai as genai

# --- Configuration (from existing notebook cells) ---
GEMINI_API_KEY = "AQ.Ab8RN6IR76v1WQP4wbkaKAORsPpsudQBhO_gyfoA1W7kcASGKQ" # From TODO 1
SCHEMA_STR = """assets(asset_id, nama, jenis, lokasi)
outages(outage_id, asset_id, mulai, selesai, durasi_menit, penyebab)

Relasi:
- outages.asset_id -> assets.asset_id
Catatan: 'mulai' & 'selesai' berformat 'YYYY-MM-DD HH:MM'.
         durasi_menit = lama gangguan dalam menit.""" # From SCHEMA_STR cell
CONTOH = '''
Contoh:
Q: Jumlah gangguan per gardu
A: SELECT assets.nama, COUNT(*) AS jumlah FROM outages
   JOIN assets ON assets.asset_id=outages.asset_id
   GROUP BY assets.nama
''' # From CONTOH in build_prompt cell
FORBIDDEN = ["drop", "delete", "update", "insert", "alter", "truncate", "create", "grant"] # From FORBIDDEN in validate_sql cell

# --- LLM Setup (from TODO 1) ---
genai.configure(api_key=GEMINI_API_KEY)

def find_available_model():
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            if 'gemini-1.5' in m.name:
                return m.name
            elif 'gemini-pro' in m.name:
                return m.name
    return None

MODEL_NAME = find_available_model()
if MODEL_NAME is None:
    st.error("No suitable model found that supports 'generateContent'. Please check your API key and model availability.")
    st.stop()
model = genai.GenerativeModel(MODEL_NAME)

# --- Database Setup (from PostgreSQL setup cell) ---
# Note: This assumes the PostgreSQL server is already running and accessible.
# In a Colab environment, you would typically run the `!service postgresql start`
# commands first. For a production Streamlit app, you might use a managed DB service.
engine = create_engine("postgresql+psycopg2://postgres:postgres@localhost:5432/miniproject")

# --- Pipeline Functions (copied from existing cells) ---

def build_prompt(question: str) -> str:
    prompt = f"""
Anda ahli SQL. Gunakan HANYA tabel/kolom pada skema {SCHEMA_STR}.
Buat SATU query SELECT (tanpa perintah lain). Gunakan JOIN bila perlu.
Balas HANYA query SQL, tanpa penjelasan, tanpa pembungkus kode.
Gunakan skema database berikut:
{SCHEMA_STR}
{CONTOH}

Pertanyaan: {question}
SQL:"""
    return prompt

def generate_sql(question: str) -> str:
    resp = model.generate_content(build_prompt(question))
    sql = resp.text.strip()
    if sql.startswith('```sql') and sql.endswith('```'):
        sql = sql[6:-3].strip()
    elif sql.startswith('```') and sql.endswith('```'):
        sql = sql[3:-3].strip()
    return sql

def validate_sql(sql: str) -> bool:
    sql_stripped = sql.strip().lower()
    if not sql_stripped: return False
    if not sql_stripped.startswith("select"): return False
    for keyword in FORBIDDEN:
        if keyword in sql_stripped: return False
    if ';' in sql_stripped[:-1]: return False
    return True

def run_sql(sql: str) -> pd.DataFrame:
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn)

def visualize_streamlit(df: pd.DataFrame):
    """
    Creates and returns a Matplotlib figure for Streamlit display, if applicable.
    Returns:
        plt.Figure | None: A Matplotlib figure if a visualization is suitable, otherwise None.
    """
    if df.empty:
        return None

    num_cols = df.shape[1]
    col_names = df.columns.tolist()

    if num_cols == 2:
        try:
            category_col = col_names[0]
            value_col = col_names[1]

            if pd.api.types.is_numeric_dtype(df[value_col]):
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.bar(df[category_col], df[value_col], color='skyblue')
                ax.set_xlabel(category_col.replace('_', ' ').title())
                ax.set_ylabel(value_col.replace('_', ' ').title())
                ax.set_title(f'{value_col.replace("_", " ").title()} by {category_col.replace("_", " ").title()}')
                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()
                return fig
        except Exception as e:
            st.warning(f"Gagal membuat bar chart: {e}.")
            return None
    return None

# --- Streamlit Application ---
st.set_page_config(page_title="Conversational Analytics Chatbot", layout="wide")
st.title("Mini Project — Conversational Analytics")
st.subheader("Use Case C · Aset & Gangguan")

st.markdown("""
Halo! Saya adalah chatbot yang dapat membantu Anda menganalisis data aset dan gangguan menggunakan pertanyaan berbahasa natural.
""")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["type"] == "text":
            st.markdown(message["content"])
        elif message["type"] == "dataframe":
            st.dataframe(message["content"])
        elif message["type"] == "figure":
            st.pyplot(message["content"])
            plt.close(message["content"]) # Close the figure after displaying to prevent resource warnings

# React to user input
if prompt := st.chat_input("Tanyakan sesuatu tentang data aset & gangguan..."):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "type": "text", "content": prompt})

    with st.chat_message("assistant"):
        st.markdown(f"**Pertanyaan:** {prompt}")
        
        # 1) Generate SQL
        with st.spinner("Mencoba membuat query SQL..."):
            sql = generate_sql(prompt)
            st.code(f"Generated SQL:\n{sql}", language="sql")

        # 2) Validate SQL with retry
        if not validate_sql(sql):
            st.warning("SQL tidak valid, mencoba generate ulang...")
            sql = generate_sql(prompt) # Retry once
            st.code(f"Generated SQL (retry):\n{sql}", language="sql")
            if not validate_sql(sql):
                st.error("SQL masih tidak valid setelah percobaan ulang. Kembali ke fallback.")
                st.markdown("Maaf, saya tidak dapat membuat query SQL yang valid untuk pertanyaan ini.")
                st.session_state.messages.append({"role": "assistant", "type": "text", "content": f"**Pertanyaan:** {prompt}\n\nSQL masih tidak valid setelah percobaan ulang. Kembali ke fallback.\nMaaf, saya tidak dapat membuat query SQL yang valid untuk pertanyaan ini."})
                st.stop() # Stop execution if SQL is still invalid

        # 3) Run SQL with try/except
        try:
            with st.spinner("Menjalankan query SQL dan membuat visualisasi..."):
                df_result = run_sql(sql)
                
            st.success("SQL executed successfully.")
            st.markdown("Berikut adalah hasil dari query Anda:")
            st.dataframe(df_result)
            st.session_state.messages.append({"role": "assistant", "type": "dataframe", "content": df_result})

            # Visualize if possible
            fig = visualize_streamlit(df_result)
            if fig:
                st.markdown("Berikut adalah visualisasi dari data:")
                st.pyplot(fig)
                st.session_state.messages.append({"role": "assistant", "type": "figure", "content": fig})
                plt.close(fig) # Close the figure after displaying
            else:
                st.markdown("Tidak ada visualisasi otomatis yang cocok untuk data ini. Hanya menampilkan tabel.")
                st.session_state.messages.append({"role": "assistant", "type": "text", "content": "Tidak ada visualisasi otomatis yang cocok untuk data ini. Hanya menampilkan tabel."})

        except Exception as e:
            st.error(f"Terjadi kesalahan saat menjalankan SQL: {e}")
            st.markdown("Maaf, saya tidak dapat menjalankan query SQL ini. Silakan coba pertanyaan lain.")
            st.session_state.messages.append({"role": "assistant", "type": "text", "content": f"**Pertanyaan:** {prompt}\n\nTerjadi kesalahan: {e}. Maaf, saya tidak dapat menjalankan query SQL ini. Silakan coba pertanyaan lain."})
