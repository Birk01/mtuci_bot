import os
import json
from sentence_transformers import SentenceTransformer
import faiss

def chunk_markdown(text: str, chunk_size: int = 500, overlap: int = 50) -> list:
    """
    Разбивает текст на чанки. 
    Сначала пытается разбить по заголовкам Markdown, 
    а если текст без заголовков или слишком большой - режет по размеру с перекрытием.
    """
    chunks = []
    
    # 1. Первичное разбиение по заголовкам
    sections = []
    current_section = ""
    for line in text.split('\n'):
        if line.strip().startswith('#'):
            if current_section.strip():
                sections.append(current_section.strip())
            current_section = line + '\n'
        else:
            current_section += line + '\n'
    if current_section.strip():
        sections.append(current_section.strip())

    # 2. Если текст вообще без заголовков, делаем из него один большой блок
    if not sections:
        sections = [text]

    # 3. Вторичное дробление блоков, если они превышают chunk_size
    for section in sections:
        if len(section) <= chunk_size:
            chunks.append(section)
        else:
            # Режем на куски с перекрытием (overlap)
            start = 0
            while start < len(section):
                end = start + chunk_size
                chunk = section[start:end]
                chunks.append(chunk.strip())
                # Сдвигаем начало, учитывая перекрытие
                start += (chunk_size - overlap)
                
    # Фильтруем пустые чанки
    return [c for c in chunks if c]


class IndexBuilder:
    def __init__(self, embedding_model: str = "intfloat/multilingual-e5-base"):
        self.embedding_model = embedding_model
        print(f"Загружаю модель эмбеддингов: {embedding_model}")
        
    def build_index(self, corpus_path: str, index_path: str = "output/index.faiss", 
                    chunks_path: str = "output/chunks.json"):
        """Строит FAISS индекс из markdown файла."""
        
        print("Инициализация модели...")
        encoder = SentenceTransformer(self.embedding_model)
        
        print(f"Чтение файла: {corpus_path}")
        with open(corpus_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Убрал опасный split('=== '), который мог обрезать текст.
        # Если в файле есть метаданные, лучше их парсить регуляркой.
        raw_text = text
        
        print("Нарезка на чанки...")
        chunks = chunk_markdown(raw_text, chunk_size=500, overlap=50)
        
        print(f"Найдено чанков: {len(chunks)}")
        for i, chunk in enumerate(chunks[:5]):  # Показываем первые 5 для проверки
            print(f"  Чанк {i+1}: {len(chunk)} символов (начинается с: {chunk[:40]!r})")
        
        if not chunks:
            print("❌ Ошибка: Чанки пусты! Проверьте файл.")
            return

        print("Создание эмбеддингов...")
        # e5-модель различает запросы и документы: к пассажам добавляется префикс.
        passage_inputs = [f"passage: {chunk}" for chunk in chunks]
        embeddings = encoder.encode(passage_inputs, batch_size=32,
                                    show_progress_bar=True, normalize_embeddings=True)
        
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)  # внутреннее произведение = косинус для нормализованных векторов
        index.add(embeddings)
        
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        faiss.write_index(index, index_path)
        
        with open(chunks_path, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        
        print(f"\n✓ Индекс сохранён в {index_path}")
        print(f"✓ Чанки ({len(chunks)} штук) сохранены в {chunks_path}")


if __name__ == "__main__":
    builder = IndexBuilder()
    builder.build_index("output/combined.md")