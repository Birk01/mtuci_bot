import os
import json
from sentence_transformers import SentenceTransformer
import faiss


class RAGBot:
    def __init__(self, chunks_path: str = "output/chunks.json", 
                 index_path: str = "output/index.faiss",
                 embedding_model: str = "intfloat/multilingual-e5-base"):
        self.embedding_model = embedding_model
        self.encoder = SentenceTransformer(embedding_model)
        
        self.chunks = None
        self.index = None
        
        if os.path.exists(index_path) and os.path.exists(chunks_path):
            # 1. ИСПРАВЛЕНИЕ: Получаем размерность правильным методом
            # (переменная dim здесь на самом деле не нужна для загрузки индекса, 
            # но оставим для наглядности, что модель работает)
            dim = self.encoder.get_sentence_embedding_dimension()
            print(f"Размерность эмбеддингов модели: {dim}")
            
            # Загружаем FAISS-индекс
            self.index = faiss.read_index(index_path)
            
            # 2. ИСПРАВЛЕНИЕ: Загружаем чанки в память, иначе поиск упадет
            with open(chunks_path, 'r', encoding='utf-8') as f:
                self.chunks = json.load(f)
            
            print(f"✓ Индекс загружен ({len(self.chunks)} чанков)")
        else:
            raise FileNotFoundError(
                f"Сначала создайте индекс через build_index.py\n"
                f"Проверьте наличие файлов: {index_path} и {chunks_path}"
            )
    
    def search(self, query: str, top_k: int = 3):
        """Ищет релевантные чанки по запросу."""
        
        if not self.index or not self.chunks:
            raise RuntimeError("Индекс или чанки не загружены")
        
        # Генерируем эмбеддинг для поискового запроса
        query_emb = self.encoder.encode([query])
        
        # Ищем top_k ближайших соседей
        D, I = self.index.search(query_emb, top_k)
        
        results = []
        for i in range(top_k):
            # Проверяем, что FAISS вернул валидный индекс (-1 означает "не найдено")
            if I[0][i] != -1:
                score = float(D[0][i])
                idx = int(I[0][i])
                
                # Защита от выхода за границы массива
                if idx < len(self.chunks):
                    results.append({
                        'text': self.chunks[idx],
                        'score': score,
                        'distance': score  # для L2 расстояние совпадает с метрикой
                    })
        
        return results
    
    def generate_answer(self, query: str, context_chunks: list):
        """Генерирует ответ (placeholder - просто возвращает контекст)."""
        if not context_chunks:
            return "Из предоставленных документов не найден ответ на ваш вопрос."
        
        texts = []
        for item in context_chunks:
            # Берем первые 300 символов для краткости вывода
            text = item['text'][:300] + '...' if len(item['text']) > 300 else item['text']
            texts.append(f"[Расстояние: {item['distance']:.2f}]\n{text}")
        
        return "На основе найденных документов:\n\n" + "\n---\n".join(texts)
    
    def ask(self, query: str, top_k: int = 3) -> dict:
        """Полный RAG цикл."""
        results = self.search(query, top_k)
        
        # ВАЖНО: Для FAISS IndexFlatL2 меньшее значение = ближе (лучше).
        # Порог 4.0 может отсечь всё, если текст не совпадает. 
        # Для тестов можно увеличить порог или убрать его.
        context_chunks = [r for r in results if r['distance'] < 10.0] 
        
        answer = self.generate_answer(query, context_chunks)
        
        return {
            'query': query,
            'answer': answer,
            'sources': context_chunks,
            'relevance_scores': [r['distance'] for r in context_chunks]
        }


if __name__ == "__main__":
    # Этот блок выполнится только при прямом запуске файла: python rag.py
    try:
        bot = RAGBot()
        test_query = "Как зачисляют студентов?"
        print(f"\nТестовый запрос: {test_query}")
        result = bot.ask(test_query)
        print("\n=== ОТВЕТ ===")
        print(result['answer'])
    except Exception as e:
        print(f"Ошибка при запуске: {e}")