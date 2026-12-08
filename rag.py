import os
import json
import urllib.request
from sentence_transformers import SentenceTransformer
import faiss


SYSTEM_PROMPT = ("Ты — помощник по официальным документам МТУСИ. "
                 "Отвечай строго на основе предоставленных фрагментов документов, "
                 "не выдумывай факты. Если во фрагментах нет ответа, прямо скажи, "
                 "что в предоставленных документах ответ не найден. Отвечай на русском языке.")


class RAGBot:
    def __init__(self, chunks_path: str = "output/chunks.json",
                 index_path: str = "output/index.faiss",
                 embedding_model: str = "intfloat/multilingual-e5-base",
                 llm_model: str = "qwen3.5-abliterated-fixed",
                 ollama_url: str = "http://localhost:11434",
                 similarity_threshold: float = 0.35):
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.ollama_url = ollama_url.rstrip("/")
        self.similarity_threshold = similarity_threshold
        self.encoder = SentenceTransformer(embedding_model)

        self.chunks = None
        self.index = None

        if os.path.exists(index_path) and os.path.exists(chunks_path):
            dim = self.encoder.get_embedding_dimension()
            print(f"Размерность эмбеддингов модели: {dim}")

            self.index = faiss.read_index(index_path)

            with open(chunks_path, 'r', encoding='utf-8') as f:
                self.chunks = json.load(f)

            print(f"✓ Индекс загружен ({len(self.chunks)} чанков)")
        else:
            raise FileNotFoundError(
                f"Сначала создайте индекс через build_index.py\n"
                f"Проверьте наличие файлов: {index_path} и {chunks_path}"
            )

    def search(self, query: str, top_k: int = 3):
        """Ищет релевантные чанки по запросу (косинусная близость)."""
        if not self.index or not self.chunks:
            raise RuntimeError("Индекс или чанки не загружены")

        # e5-модель требует префикс для поискового запроса.
        query_emb = self.encoder.encode([f"query: {query}"], normalize_embeddings=True)

        D, I = self.index.search(query_emb, top_k)

        results = []
        for i in range(top_k):
            if I[0][i] != -1:
                score = float(D[0][i])
                idx = int(I[0][i])
                if idx < len(self.chunks):
                    results.append({
                        'text': self.chunks[idx],
                        'score': score,
                    })

        return results

    def retrieve(self, query: str, top_k: int = 3, threshold: float = None) -> list:
        """Поиск + отсечение по порогу сходства. Возвращает релевантные чанки."""
        results = self.search(query, top_k)
        cutoff = self.similarity_threshold if threshold is None else threshold
        return [r for r in results if r['score'] > cutoff]

    def _build_context(self, context_chunks: list) -> str:
        parts = []
        for i, item in enumerate(context_chunks, 1):
            parts.append(f"[{i}]\n{item['text']}")
        return "\n\n".join(parts)

    def _build_payload(self, query: str, context_chunks: list, stream: bool) -> bytes:
        context = self._build_context(context_chunks)
        return json.dumps({
            "model": self.llm_model,
            "system": SYSTEM_PROMPT,
            "prompt": f"Вопрос: {query}\n\nФрагменты документов:\n{context}\n\nОтвет:",
            "stream": stream,
        }).encode("utf-8")

    def _extractive_fallback(self, context_chunks: list) -> str:
        """Извлекающая выжимка, когда LLM недоступна."""
        texts = []
        for item in context_chunks:
            text = item['text'][:300] + '...' if len(item['text']) > 300 else item['text']
            texts.append(f"[Сходство: {item['score']:.2f}]\n{text}")
        return "На основе найденных документов:\n\n" + "\n---\n".join(texts)

    def _generate_with_ollama(self, query: str, context_chunks: list) -> str:
        req = urllib.request.Request(
            self.ollama_url + "/api/generate",
            data=self._build_payload(query, context_chunks, stream=False),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("response", "").strip()

    def _stream_ollama(self, query: str, context_chunks: list):
        """Генератор: отдаёт фрагменты ответа по мере генерации Ollama."""
        req = urllib.request.Request(
            self.ollama_url + "/api/generate",
            data=self._build_payload(query, context_chunks, stream=True),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("done"):
                    break
                piece = obj.get("response")
                if piece:
                    yield piece

    def generate_answer(self, query: str, context_chunks: list) -> str:
        """Генерирует ответ через Ollama; при недоступности — извлекающая выжимка."""
        if not context_chunks:
            return "Из предоставленных документов не найден ответ на ваш вопрос."

        try:
            answer = self._generate_with_ollama(query, context_chunks)
            if answer:
                return answer
        except Exception as e:
            print(f"[fallback] LLM недоступна ({e}); возвращаю выжимку контекста")

        return self._extractive_fallback(context_chunks)

    def stream_answer(self, query: str, context_chunks: list):
        """Потоковый вариант ответа: токены по мере генерации, fallback при сбое."""
        if not context_chunks:
            yield "Из предоставленных документов не найден ответ на ваш вопрос."
            return

        yielded_any = False
        try:
            for piece in self._stream_ollama(query, context_chunks):
                yielded_any = True
                yield piece
            return
        except Exception as e:
            if yielded_any:
                return  # частичный ответ уже показан
            print(f"[fallback] LLM недоступна ({e}); возвращаю выжимку контекста")

        yield self._extractive_fallback(context_chunks)

    def ask(self, query: str, top_k: int = 3, threshold: float = None) -> dict:
        """Полный RAG цикл (не потоковый)."""
        context_chunks = self.retrieve(query, top_k, threshold)
        answer = self.generate_answer(query, context_chunks)

        return {
            'query': query,
            'answer': answer,
            'sources': context_chunks,
            'relevance_scores': [r['score'] for r in context_chunks]
        }


if __name__ == "__main__":
    try:
        bot = RAGBot()
        test_query = "Как зачисляют студентов?"
        print(f"\nТестовый запрос: {test_query}")

        sources = bot.retrieve(test_query)
        print("=== ОТВЕТ (потоково) ===")
        for token in bot.stream_answer(test_query, sources):
            print(token, end="", flush=True)
        print()
    except Exception as e:
        print(f"Ошибка при запуске: {e}")
