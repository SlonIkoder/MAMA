# ПРОДВИНУТЫЙ RAG DATABASE BUILDER
# pip install langchain langchain-openai langchain-community chromadb tiktoken scikit-learn numpy

import os
import glob
import json
import hashlib
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity

# Основные импорты
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.schema import Document
import openai
from dotenv import load_dotenv
load_dotenv()

class EnhancedRAGBuilder:
    """Продвинутый построитель RAG базы с оптимизациями"""
    
    EMBEDDING_MODEL = {
        'model': 'text-embedding-3-large',
        'dimensions': 3072,
        'cost_per_1k': 0.00013,  # USD
        'quality': 'excellent',
        'speed': 'fast'
    }
    
    def __init__(self, base_dir: str = "./rag_system"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(exist_ok=True)
        
        self.db_dir = self.base_dir / "database"
        self.metadata_file = self.base_dir / "metadata.json"
        self.stats_file = self.base_dir / "stats.json"
        
        self.documents = []
        self.chunks = []
        self.embeddings = None
        self.vectorstore = None
        self.metadata = {}
        self.llm = None  # Для переранжирования
        
    def setup_embedding_model(self, api_key: str) -> OpenAIEmbeddings:
        """Настройка модели эмбеддингов OpenAI"""
        
        if not api_key:
            raise ValueError("OpenAI API ключ обязателен")
        
        print(f"🤖 Используем модель: {self.EMBEDDING_MODEL['model']}")
        print(f"📊 Качество: {self.EMBEDDING_MODEL['quality']} | Скорость: {self.EMBEDDING_MODEL['speed']}")
        print(f"💰 Стоимость: ${self.EMBEDDING_MODEL['cost_per_1k']} за 1K токенов")
        print(f"📐 Размерность: {self.EMBEDDING_MODEL['dimensions']}")
        
        os.environ["OPENAI_API_KEY"] = api_key
        
        self.embeddings = OpenAIEmbeddings(
            model=self.EMBEDDING_MODEL['model'],
            show_progress_bar=True
        )
        
        # Инициализируем LLM для переранжирования
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",  # Дешевая и эффективная модель
            temperature=0,
            api_key=api_key
        )
        
        # Сохраняем клиент OpenAI для прямых вызовов
        self.openai_client = openai.OpenAI(api_key=api_key)
        
        self.metadata['embedding_model'] = self.EMBEDDING_MODEL
        return self.embeddings
    
    def load_documents_advanced(self, documents_path: str, file_types: List[str] = None) -> List[Document]:
        """Продвинутая загрузка документов с валидацией"""
        
        if file_types is None:
            file_types = ['.pdf', '.txt', '.md', '.docx']
        
        print(f"🔍 Сканируем папку: {documents_path}")
        print(f"📋 Типы файлов: {file_types}")
        
        if not os.path.exists(documents_path):
            raise FileNotFoundError(f"Папка не найдена: {documents_path}")
        
        all_docs = []
        file_stats = {}
        errors = []
        
        for ext in file_types:
            files = glob.glob(os.path.join(documents_path, f"**/*{ext}"), recursive=True)
            file_stats[ext] = len(files)
            
            for file_path in files:
                try:
                    file_size = os.path.getsize(file_path) / 1024  # KB
                    print(f"📖 {os.path.basename(file_path)} ({file_size:.1f} KB)")
                    
                    # Загружаем в зависимости от типа
                    if ext == '.pdf':
                        loader = PyPDFLoader(file_path)
                        docs = loader.load()
                    else:
                        # Пробуем разные кодировки
                        try:
                            docs = self._load_text_file(file_path)
                            all_docs.extend(docs)
                        except Exception as text_error:
                            error_msg = f"Ошибка в {file_path}: {str(text_error)}"
                            errors.append(error_msg)
                            print(f"❌ {error_msg}")
                            continue
                    
                    # Добавляем метаданные
                    for doc in docs:
                        doc.metadata.update({
                            'file_path': file_path,
                            'file_name': os.path.basename(file_path),
                            'file_type': ext,
                            'file_size_kb': file_size,
                            'loaded_at': datetime.now().isoformat()
                        })
                    
                    all_docs.extend(docs)
                    print(f"✅ Загружено: {len(docs)} частей")
                    
                except Exception as e:
                    error_msg = f"Ошибка в {file_path}: {str(e)}"
                    errors.append(error_msg)
                    print(f"❌ {error_msg}")
        
        # Статистика загрузки
        total_chars = sum(len(doc.page_content) for doc in all_docs)
        
        print(f"\n📊 СТАТИСТИКА ЗАГРУЗКИ:")
        for ext, count in file_stats.items():
            print(f"  {ext}: {count} файлов")
        print(f"📄 Всего документов: {len(all_docs)}")
        print(f"📝 Всего символов: {total_chars:,}")
        print(f"❌ Ошибок: {len(errors)}")
        
        if errors:
            print("\n⚠️ ОШИБКИ:")
            for error in errors[:5]:  # Показываем первые 5
                print(f"  {error}")
        
        # Проверяем что хотя бы что-то загрузилось
        if not all_docs:
            raise ValueError("Ни одного документа не было загружено!")
        
        self.documents = all_docs
        self.metadata.update({
            'documents_loaded': len(all_docs),
            'total_characters': total_chars,
            'file_stats': file_stats,
            'load_errors': errors,
            'documents_path': documents_path
        })
        
        return all_docs
    
    def _load_text_file(self, file_path: str) -> List[Document]:
        """Загрузка текстового файла с обработкой кодировок"""
        encodings = ['utf-8', 'cp1251', 'latin-1', 'cp866', 'utf-16']
        
        for encoding in encodings:
            try:
                loader = TextLoader(file_path, encoding=encoding)
                docs = loader.load()
                print(f"✅ Загружен с кодировкой {encoding}")
                return docs
            except (UnicodeDecodeError, Exception) as e:
                continue
        
        raise UnicodeDecodeError(f"Не удалось определить кодировку для {file_path}")
    
    def create_semantic_chunks(self, 
                             similarity_threshold: float = 0.75,
                             min_chunk_size: int = 100,
                             max_chunk_size: int = 1500) -> List[Document]:
        """
        Создание семантических чанков на основе схожести предложений
        
        Args:
            similarity_threshold: Порог схожести для объединения предложений
            min_chunk_size: Минимальный размер чанка
            max_chunk_size: Максимальный размер чанка
        """
        print(f"🧠 Создаем семантические чанки...")
        print(f"📊 Порог схожести: {similarity_threshold}")
        
        if not self.embeddings:
            raise ValueError("Сначала настройте модель эмбеддингов!")
        
        all_semantic_chunks = []
        
        for doc_idx, doc in enumerate(self.documents):
            print(f"📄 Обрабатываем документ {doc_idx + 1}/{len(self.documents)}: {doc.metadata.get('file_name', 'unknown')}")
            
            # Разбиваем на предложения
            sentences = self._split_into_sentences(doc.page_content)
            
            if not sentences:
                continue
            
            print(f"  📝 Найдено предложений: {len(sentences)}")
            
            # Получаем эмбеддинги для предложений батчами
            batch_size = 50
            sentence_embeddings = []
            
            for i in range(0, len(sentences), batch_size):
                batch = sentences[i:i + batch_size]
                print(f"  🔄 Обрабатываем батч {i//batch_size + 1}/{(len(sentences) + batch_size - 1)//batch_size}")
                
                try:
                    batch_embeddings = self.embeddings.embed_documents(batch)
                    sentence_embeddings.extend(batch_embeddings)
                except Exception as e:
                    print(f"  ❌ Ошибка при создании эмбеддингов: {e}")
                    # Fallback на простое разбиение
                    continue
            
            if not sentence_embeddings:
                # Fallback на обычное разбиение
                print(f"  ⚠️ Используем fallback разбиение для документа")
                chunks = self._fallback_chunking(doc, max_chunk_size)
                all_semantic_chunks.extend(chunks)
                continue
            
            # Группируем семантически схожие предложения
            semantic_groups = self._group_sentences_by_similarity(
                sentences, 
                sentence_embeddings,
                similarity_threshold,
                min_chunk_size,
                max_chunk_size
            )
            
            # Создаем чанки из групп
            for group_idx, group in enumerate(semantic_groups):
                chunk_content = " ".join(group['sentences'])
                
                chunk = Document(
                    page_content=chunk_content,
                    metadata={
                        **doc.metadata,
                        'chunk_id': f"{doc.metadata.get('file_name', 'unknown')}_semantic_{group_idx}",
                        'chunk_type': 'semantic',
                        'chunk_size': len(chunk_content),
                        'chunk_index': group_idx,
                        'sentences_count': len(group['sentences']),
                        'avg_similarity': group.get('avg_similarity', 0)
                    }
                )
                all_semantic_chunks.append(chunk)
            
            print(f"  ✅ Создано семантических чанков: {len(semantic_groups)}")
        
        print(f"\n📊 Всего семантических чанков: {len(all_semantic_chunks)}")
        
        return all_semantic_chunks
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Разбиение текста на предложения"""
        import re
        
        # Улучшенное разбиение с учетом сокращений
        sentence_endings = r'(?<=[.!?])\s+(?=[А-ЯA-Z])'
        sentences = re.split(sentence_endings, text)
        
        # Фильтруем слишком короткие предложения
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
        
        return sentences
    
    def _group_sentences_by_similarity(self,
                                      sentences: List[str],
                                      embeddings: List[List[float]],
                                      threshold: float,
                                      min_size: int,
                                      max_size: int) -> List[Dict]:
        """Группировка предложений по семантической схожести"""
        groups = []
        current_group = {
            'sentences': [sentences[0]],
            'embeddings': [embeddings[0]],
            'size': len(sentences[0])
        }
        
        for i in range(1, len(sentences)):
            # Вычисляем среднее эмбеддинг текущей группы
            group_embedding = np.mean(current_group['embeddings'], axis=0)
            
            # Вычисляем схожесть
            similarity = cosine_similarity(
                [embeddings[i]], 
                [group_embedding]
            )[0][0]
            
            # Проверяем условия добавления в группу
            new_size = current_group['size'] + len(sentences[i])
            
            if similarity >= threshold and new_size <= max_size:
                # Добавляем в текущую группу
                current_group['sentences'].append(sentences[i])
                current_group['embeddings'].append(embeddings[i])
                current_group['size'] = new_size
                current_group['avg_similarity'] = similarity
            else:
                # Сохраняем текущую группу если она достаточно большая
                if current_group['size'] >= min_size:
                    groups.append(current_group)
                elif groups and groups[-1]['size'] + current_group['size'] <= max_size:
                    # Объединяем с предыдущей группой если слишком маленькая
                    groups[-1]['sentences'].extend(current_group['sentences'])
                    groups[-1]['size'] += current_group['size']
                else:
                    # Все равно сохраняем маленькую группу
                    groups.append(current_group)
                
                # Начинаем новую группу
                current_group = {
                    'sentences': [sentences[i]],
                    'embeddings': [embeddings[i]],
                    'size': len(sentences[i])
                }
        
        # Добавляем последнюю группу
        if current_group['size'] >= min_size:
            groups.append(current_group)
        elif groups:
            groups[-1]['sentences'].extend(current_group['sentences'])
            groups[-1]['size'] += current_group['size']
        
        return groups
    
    def _fallback_chunking(self, doc: Document, chunk_size: int) -> List[Document]:
        """Запасной метод разбиения"""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=100
        )
        return splitter.split_documents([doc])
    
    def create_optimized_chunks(self, strategy: str = 'adaptive') -> List[Document]:
        """Оптимизированное создание чанков с поддержкой semantic-multi"""
        
        print(f"🧠 Создаем чанки (стратегия: {strategy})")
        
        strategies = {
            'small': {'size': 512, 'overlap': 50},
            'medium': {'size': 1024, 'overlap': 100}, 
            'large': {'size': 2048, 'overlap': 200},
            'adaptive': 'multi_size',
            'semantic': 'semantic_chunking',
            'semantic-multi': 'semantic_multi_level'
        }
        
        if strategy == 'adaptive':
            return self._create_adaptive_chunks()
        elif strategy == 'semantic':
            chunks = self.create_semantic_chunks()
            self.chunks = chunks
            return chunks
        elif strategy == 'semantic-multi':
            return self._create_semantic_multi_chunks()
        
        config = strategies[strategy]
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config['size'],
            chunk_overlap=config['overlap'],
            separators=["\n\n", "\n", ".", "!", "?", ";", ",", " "],
            length_function=len
        )
        
        all_chunks = []
        for doc in self.documents:
            chunks = splitter.split_documents([doc])
            for i, chunk in enumerate(chunks):
                chunk.metadata.update({
                    'chunk_id': f"{doc.metadata.get('file_name', 'unknown')}_{i}",
                    'chunk_strategy': strategy,
                    'chunk_size': len(chunk.page_content),
                    'chunk_index': i
                })
            all_chunks.extend(chunks)
        
        print(f"📝 Создано {len(all_chunks)} чанков")
        self.chunks = all_chunks
        
        # Статистика чанков
        sizes = [len(chunk.page_content) for chunk in all_chunks]
        avg_size = sum(sizes) / len(sizes) if sizes else 0
        
        print(f"📊 Средний размер чанка: {avg_size:.0f} символов")
        print(f"📊 Мин/Макс размер: {min(sizes)}/{max(sizes)}")
        
        self.metadata.update({
            'chunks_created': len(all_chunks),
            'chunk_strategy': strategy,
            'avg_chunk_size': avg_size,
            'min_chunk_size': min(sizes) if sizes else 0,
            'max_chunk_size': max(sizes) if sizes else 0
        })
        
        return all_chunks
    
    def _create_semantic_multi_chunks(self) -> List[Document]:
        """
        Создание многоуровневых семантических чанков
        Комбинирует семантическое разбиение с разными уровнями детализации
        """
        print("🎯 Создаем Semantic-Multi чанки...")
        
        all_chunks = []
        
        # Уровень 1: Детальные семантические чанки
        print("📍 Уровень 1: Детальные чанки")
        detail_chunks = self.create_semantic_chunks(
            similarity_threshold=0.8,
            min_chunk_size=100,
            max_chunk_size=500
        )
        for chunk in detail_chunks:
            chunk.metadata['chunk_level'] = 'detail'
        all_chunks.extend(detail_chunks)
        
        # Уровень 2: Контекстные семантические чанки
        print("📍 Уровень 2: Контекстные чанки")
        context_chunks = self.create_semantic_chunks(
            similarity_threshold=0.7,
            min_chunk_size=400,
            max_chunk_size=1200
        )
        for chunk in context_chunks:
            chunk.metadata['chunk_level'] = 'context'
        all_chunks.extend(context_chunks)
        
        # Уровень 3: Обзорные семантические чанки
        print("📍 Уровень 3: Обзорные чанки")
        overview_chunks = self.create_semantic_chunks(
            similarity_threshold=0.6,
            min_chunk_size=800,
            max_chunk_size=2000
        )
        for chunk in overview_chunks:
            chunk.metadata['chunk_level'] = 'overview'
        all_chunks.extend(overview_chunks)
        
        print(f"\n✅ Создано Semantic-Multi чанков:")
        print(f"  📊 Детальных: {len(detail_chunks)}")
        print(f"  📊 Контекстных: {len(context_chunks)}")
        print(f"  📊 Обзорных: {len(overview_chunks)}")
        print(f"  📊 Всего: {len(all_chunks)}")
        
        self.chunks = all_chunks
        self.metadata['chunk_strategy'] = 'semantic-multi'
        
        return all_chunks
    
    def _create_adaptive_chunks(self) -> List[Document]:
        """Адаптивное создание чанков разных размеров"""
        
        # Создаем 3 уровня детализации
        splitters = {
            'detail': RecursiveCharacterTextSplitter(chunk_size=384, chunk_overlap=50),
            'context': RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=100),
            'overview': RecursiveCharacterTextSplitter(chunk_size=2048, chunk_overlap=200)
        }
        
        all_chunks = []
        
        for doc in self.documents:
            for level, splitter in splitters.items():
                chunks = splitter.split_documents([doc])
                for i, chunk in enumerate(chunks):
                    chunk.metadata.update({
                        'chunk_id': f"{doc.metadata.get('file_name', 'unknown')}_{level}_{i}",
                        'chunk_level': level,
                        'chunk_size': len(chunk.page_content),
                        'chunk_index': i
                    })
                all_chunks.extend(chunks)
        
        return all_chunks
    
    def smart_rerank_with_gpt(self, 
                            query: str, 
                            docs: List[Document],
                            top_k: int = 10,
                            min_score: float = 5.0) -> List[Document]:
        """
        Умное переранжирование документов с помощью GPT для русского языка
        
        Args:
            query: Поисковый запрос
            docs: Список документов для переранжирования
            top_k: Количество документов для оценки
            min_score: Минимальный порог релевантности
        
        Returns:
            Отсортированный список релевантных документов
        """
        print(f"🎯 Переранжирование {len(docs)} документов с GPT...")
        
        if not self.openai_client:
            raise ValueError("OpenAI клиент не инициализирован!")
        
        # Ограничиваем количество документов для оценки
        docs_to_rank = docs[:top_k]
        
        # Подготавливаем промпт для батчевой оценки
        docs_preview = []
        for i, doc in enumerate(docs_to_rank):
            # Берем первые 200 символов для оценки
            preview = doc.page_content[:200].replace('\n', ' ')
            docs_preview.append(f"{i+1}. {preview}")
        
        prompt = f"""Оцени релевантность документов для вопроса на русском языке.
        
Вопрос: "{query}"

Документы:
{chr(10).join(docs_preview)}

Для каждого документа дай оценку от 0 до 10, где:
- 0-3: Совсем не релевантно
- 4-6: Частично релевантно
- 7-8: Релевантно
- 9-10: Очень релевантно

Верни ТОЛЬКО JSON в формате: {{"1": 8, "2": 3, "3": 10, ...}}"""
        
        try:
            # Вызываем GPT для оценки
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",  # Дешевая и эффективная модель
                messages=[
                    {"role": "system", "content": "Ты эксперт по оценке релевантности текстов. Отвечай только в формате JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0,
                max_tokens=200
            )
            
            # Парсим оценки
            scores_text = response.choices[0].message.content
            scores = json.loads(scores_text)
            
            print(f"✅ Получены оценки для {len(scores)} документов")
            
            # Создаем список с оценками
            ranked_docs = []
            for i, doc in enumerate(docs_to_rank):
                score = scores.get(str(i+1), 0)
                if score >= min_score:
                    doc.metadata['rerank_score'] = score
                    ranked_docs.append((doc, score))
            
            # Добавляем остальные документы с низким скором
            if len(docs) > top_k:
                for doc in docs[top_k:]:
                    doc.metadata['rerank_score'] = 0
                    ranked_docs.append((doc, 0))
            
            # Сортируем по оценкам
            ranked_docs.sort(key=lambda x: x[1], reverse=True)
            
            # Возвращаем только документы
            result = [doc for doc, score in ranked_docs if score >= min_score]
            
            print(f"📊 Результаты переранжирования:")
            print(f"  ✅ Релевантных (score >= {min_score}): {len(result)}")
            print(f"  ❌ Отфильтровано: {len(docs_to_rank) - len(result)}")
            
            return result
            
        except Exception as e:
            print(f"❌ Ошибка при переранжировании: {e}")
            print("⚠️ Возвращаем исходный порядок")
            return docs[:top_k]
    
    def batch_rerank_with_gpt(self,
                            queries: List[str],
                            docs_batch: List[List[Document]],
                            top_k: int = 10) -> List[List[Document]]:
        """
        Батчевое переранжирование для нескольких запросов
        
        Args:
            queries: Список запросов
            docs_batch: Список списков документов для каждого запроса
            top_k: Количество топ документов
        """
        print(f"🔄 Батчевое переранжирование для {len(queries)} запросов...")
        
        results = []
        for i, (query, docs) in enumerate(zip(queries, docs_batch)):
            print(f"\n📍 Запрос {i+1}/{len(queries)}: {query[:50]}...")
            ranked = self.smart_rerank_with_gpt(query, docs, top_k)
            results.append(ranked)
        
        return results
    
    def build_vector_database(self, collection_name: str = "smart_docs") -> Chroma:
        """Построение оптимизированной векторной базы"""
        
        if not self.chunks:
            raise ValueError("Сначала создайте чанки с помощью create_optimized_chunks()!")
        
        if not self.embeddings:
            raise ValueError("Сначала настройте модель эмбеддингов!")
        
        print(f"🏗️ Строим векторную базу...")
        print(f"📦 Коллекция: {collection_name}")
        print(f"📊 Чанков для обработки: {len(self.chunks)}")
        
        # Создаем уникальный ID для базы на основе содержимого
        content_hash = self._calculate_content_hash()
        db_path = self.db_dir / f"{collection_name}_{content_hash[:8]}"
        
        print(f"💾 Путь к базе: {db_path}")
        
        # Проверяем, существует ли уже такая база
        if db_path.exists() and (db_path / "chroma.sqlite3").exists():
            print("♻️ Найдена существующая база, загружаем...")
            self.vectorstore = Chroma(
                collection_name=collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(db_path)
            )
        else:
            print("🔨 Создаем новую базу...")
            
            # Создаем базу батчами для экономии памяти
            batch_size = 100
            total_batches = (len(self.chunks) + batch_size - 1) // batch_size
            
            self.vectorstore = None
            
            for i in range(0, len(self.chunks), batch_size):
                batch = self.chunks[i:i + batch_size]
                batch_num = i // batch_size + 1
                
                print(f"📦 Обрабатываем батч {batch_num}/{total_batches} ({len(batch)} чанков)")
                
                if self.vectorstore is None:
                    # Создаем базу с первым батчем
                    self.vectorstore = Chroma.from_documents(
                        documents=batch,
                        embedding=self.embeddings,
                        collection_name=collection_name,
                        persist_directory=str(db_path)
                    )
                else:
                    # Добавляем последующие батчи
                    self.vectorstore.add_documents(batch)
            
            print("💾 Сохраняем базу на диск...")
            self.vectorstore.persist()
        
        # Проверяем размер базы
        collection = self.vectorstore.get()
        actual_count = len(collection['ids'])
        
        print(f"✅ База создана!")
        print(f"📊 Документов в базе: {actual_count}")
        print(f"💾 Размер на диске: {self._get_db_size(db_path):.2f} MB")
        
        # Обновляем метаданные
        self.metadata.update({
            'vector_db_created': True,
            'collection_name': collection_name,
            'db_path': str(db_path),
            'content_hash': content_hash,
            'documents_in_db': actual_count,
            'db_size_mb': self._get_db_size(db_path),
            'reranking_enabled': True,
            'reranking_model': 'gpt-4o-mini'
        })
        
        return self.vectorstore
    
    def search_with_reranking(self,
                            query: str,
                            k: int = 20,
                            rerank_top_k: int = 10,
                            use_reranking: bool = True) -> List[Document]:
        """
        Поиск с опциональным переранжированием
        
        Args:
            query: Поисковый запрос
            k: Количество документов для первичного поиска
            rerank_top_k: Количество документов после переранжирования
            use_reranking: Использовать ли переранжирование
        """
        if not self.vectorstore:
            raise ValueError("Векторная база не загружена!")
        
        print(f"🔍 Поиск: '{query}'")
        print(f"📊 Первичный поиск: {k} документов")
        
        # Первичный поиск
        docs = self.vectorstore.similarity_search(query, k=k)
        
        if use_reranking and self.openai_client:
            print(f"🎯 Применяем GPT переранжирование...")
            docs = self.smart_rerank_with_gpt(query, docs, top_k=rerank_top_k)
        
        return docs
    
    def _calculate_content_hash(self) -> str:
        """Вычисляем хеш содержимого для уникальности базы"""
        content = "".join([doc.page_content for doc in self.documents])
        return hashlib.md5(content.encode()).hexdigest()
    
    def _get_db_size(self, db_path: Path) -> float:
        """Размер базы данных в MB"""
        total_size = 0
        for file_path in db_path.rglob("*"):
            if file_path.is_file():
                total_size += file_path.stat().st_size
        return total_size / (1024 * 1024)
    
    def save_metadata(self):
        """Сохранение метаданных системы"""
        self.metadata.update({
            'created_at': datetime.now().isoformat(),
            'version': '3.0.0',  # Обновлена версия
            'features': {
                'semantic_chunking': True,
                'semantic_multi': True,
                'gpt_reranking': True,
                'adaptive_chunking': True
            }
        })
        
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)
        
        print(f"💾 Метаданные сохранены: {self.metadata_file}")
    
    def load_existing_database(self, collection_name: str = "smart_docs") -> bool:
        """Загрузка существующей базы данных"""
        
        if not self.metadata_file.exists():
            print("❌ Метаданные не найдены")
            return False
        
        with open(self.metadata_file, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)
        
        db_path = Path(self.metadata.get('db_path', ''))
        
        if not db_path.exists():
            print(f"❌ База данных не найдена: {db_path}")
            return False
        
        # Восстанавливаем модель эмбеддингов
        try:
            self.embeddings = OpenAIEmbeddings(
                model=self.EMBEDDING_MODEL['model']
            )
            
            # Загружаем векторную базу
            self.vectorstore = Chroma(
                collection_name=collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(db_path)
            )
            
            print(f"✅ База загружена: {self.metadata.get('documents_in_db', 0)} документов")
            
            # Проверяем поддержку новых функций
            features = self.metadata.get('features', {})
            if features.get('gpt_reranking'):
                print("✅ Поддержка GPT переранжирования включена")
            if features.get('semantic_chunking'):
                print("✅ Поддержка семантического разбиения включена")
            
            return True
            
        except Exception as e:
            print(f"❌ Ошибка загрузки: {e}")
            return False
    
    def get_database_info(self) -> Dict[str, Any]:
        """Информация о созданной базе"""
        if not self.vectorstore:
            return {"error": "База данных не создана"}
        
        collection = self.vectorstore.get()
        
        return {
            "documents_count": len(collection['ids']),
            "embedding_model": self.metadata.get('embedding_model', {}),
            "chunk_strategy": self.metadata.get('chunk_strategy', 'unknown'),
            "db_size_mb": self.metadata.get('db_size_mb', 0),
            "created_at": self.metadata.get('created_at', 'unknown'),
            "db_path": self.metadata.get('db_path', 'unknown'),
            "features": self.metadata.get('features', {}),
            "reranking_enabled": self.metadata.get('reranking_enabled', False),
            "reranking_model": self.metadata.get('reranking_model', 'none')
        }

def create_enhanced_rag_database(
    documents_path: str,
    openai_api_key: str,
    chunk_strategy: str = 'semantic-multi',  # По умолчанию используем semantic-multi
    collection_name: str = "smart_docs",
    base_dir: str = "./rag_system"
) -> EnhancedRAGBuilder:
    """
    Создание продвинутой RAG базы данных с семантическим разбиением и GPT переранжированием
    
    Args:
        documents_path: Путь к папке с документами
        openai_api_key: API ключ для OpenAI
        chunk_strategy: Стратегия разбиения ('small', 'medium', 'large', 'adaptive', 'semantic', 'semantic-multi')
        collection_name: Имя коллекции в базе
        base_dir: Базовая директория для системы
    """
    
    print("🚀 Создаем продвинутую RAG базу данных v3.0...")
    print(f"📁 Источник: {documents_path}")
    print(f"📝 Стратегия чанков: {chunk_strategy}")
    print(f"✨ Новые возможности: Semantic-Multi chunking + GPT Reranking")
    
    # Инициализация
    builder = EnhancedRAGBuilder(base_dir)
    
    # Настройка модели эмбеддингов
    builder.setup_embedding_model(openai_api_key)
    
    # Загрузка документов
    documents = builder.load_documents_advanced(documents_path)
    
    if not documents:
        raise ValueError("Документы не найдены!")
    
    # Создание чанков
    chunks = builder.create_optimized_chunks(chunk_strategy)
    
    # Построение векторной базы
    vectorstore = builder.build_vector_database(collection_name)
    
    # Сохранение метаданных
    builder.save_metadata()
    
    # Итоговая информация
    info = builder.get_database_info()
    print(f"\n🎉 БАЗА ДАННЫХ ГОТОВА!")
    print(f"📊 Документов в базе: {info['documents_count']}")
    print(f"💾 Размер: {info['db_size_mb']:.2f} MB")
    print(f"🤖 Модель: {info['embedding_model'].get('model', 'unknown')}")
    print(f"📍 Путь: {info['db_path']}")
    
    # Информация о новых функциях
    features = info.get('features', {})
    if features:
        print(f"\n✨ АКТИВНЫЕ ФУНКЦИИ:")
        if features.get('semantic_chunking'):
            print("  ✅ Семантическое разбиение")
        if features.get('semantic_multi'):
            print("  ✅ Многоуровневое семантическое разбиение")
        if features.get('gpt_reranking'):
            print("  ✅ GPT переранжирование для русского языка")
    
    return builder

# ПРИМЕР ИСПОЛЬЗОВАНИЯ
if __name__ == "__main__":
    
    # Настройки
    DOCUMENTS_FOLDER = "./documents"
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    try:
        # Создаем базу с новыми функциями
        rag_builder = create_enhanced_rag_database(
            documents_path=DOCUMENTS_FOLDER,
            openai_api_key=OPENAI_API_KEY,
            chunk_strategy='semantic-multi'  # Используем новую стратегию!
        )
        
        print("\n✅ База готова к использованию!")
        
        # Пример поиска с переранжированием
        print("\n🔍 ПРИМЕР ПОИСКА С ПЕРЕРАНЖИРОВАНИЕМ:")
        query = "Как настроить безопасность в системе?"
        results = rag_builder.search_with_reranking(
            query=query,
            k=20,  # Первичный поиск
            rerank_top_k=5,  # После переранжирования
            use_reranking=True
        )
        
        print(f"\n📋 Результаты для запроса: '{query}'")
        for i, doc in enumerate(results[:3]):
            print(f"\n{i+1}. Релевантность: {doc.metadata.get('rerank_score', 'N/A')}/10")
            print(f"   Источник: {doc.metadata.get('file_name', 'unknown')}")
            print(f"   Фрагмент: {doc.page_content[:150]}...")
        
        print("\n🔄 Для переиспользования:")
        print("   builder = EnhancedRAGBuilder('./rag_system')")
        print("   builder.load_existing_database()")
        print("   results = builder.search_with_reranking('ваш запрос')")
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        print("\n💡 Проверьте:")
        print("1. Существует ли папка с документами")
        print("2. Установлены ли все зависимости (включая scikit-learn и numpy)")
        print("3. Правильный ли OpenAI API ключ")
    
    
    