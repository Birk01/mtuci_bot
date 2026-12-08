import streamlit as st
import os

st.set_page_config(page_title="MTUCI RAG Bot", layout="wide")
st.title("🤖 Бот-помощник МТУСИ")


@st.cache_resource
def load_bot():
    from rag import RAGBot
    return RAGBot()


bot = load_bot()

with st.expander("⚙️ Настройки"):
    top_k = st.slider("Количество источников", 1, 10, 3)
    threshold = st.slider("Порог сходства", 0.0, 1.0, 0.35, 0.05)
    if st.button("Сбросить", key="reset_btn"):
        st.rerun()


query = st.text_input("📝 Ваш вопрос о документах МТУСИ:",
                      placeholder="Например: как зачисляют студентов на 1 курс?")


if st.button("✨ Задать вопрос", key="ask_btn"):
    if not query.strip():
        st.warning("Введите вопрос!")
    else:
        try:
            with st.spinner("🤔 Ищу релевантные документы..."):
                sources = bot.retrieve(query, top_k=top_k, threshold=threshold)

            st.markdown("#### 📄 Ответ")
            with st.spinner("✍️ Генерирую ответ..."):
                st.write_stream(bot.stream_answer(query, sources))

            with st.expander("📚 Источники"):
                for i, source in enumerate(sources, 1):
                    st.subheader(f"Источник {i}")
                    st.info(f"Сходство: {source['score']:.0%}")
                    st.text(source['text'][:300] + "..." if len(source['text']) > 300 else source['text'])
        except Exception as e:
            st.error(f"Ошибка: {e}")


st.markdown("---")
st.caption("RAG-бот для документов МТУСИ | Студенческий ML-практикум")
