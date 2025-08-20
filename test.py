# SIMPLE RAG TESTER V2 - Тестировщик с поддержкой гибридного поиска и кэширования
# pip install langchain langchain-openai chromadb termcolor tabulate

import os
import json
import time
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from enum import Enum
import re

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from termcolor import colored
from tabulate import tabulate

# Импортируем новый RAG Builder с продвинутыми функциями
try:
    from smart_rag import EnhancedRAGBuilder
    ENHANCED_RAG_AVAILABLE = True
except ImportError:
    ENHANCED_RAG_AVAILABLE = False
    print(colored("⚠️ EnhancedRAGBuilder не найден, будет использован стандартный поиск", "yellow"))

# ============= КОНФИГУРАЦИЯ ТЕСТОВ =============
# Теперь с поддержкой:
# - Гибридного поиска (Vector + BM25)
# - Кэширования результатов
# - Переранжирования с CrossEncoder
# - Сравнения методов поиска

@dataclass
class TestCase:
    """Структура тестового случая"""
    question: str                           # Вопрос
    expected_docs: List[str]                # Ожидаемые документы
    must_contain: List[str]                 # Обязательные слова/фразы в ответе
    must_not_contain: List[str] = None      # Слова, которых НЕ должно быть
    expected_facts: List[str] = None        # Факты, которые должны быть в ответе
    category: str = "general"               # Категория теста
    difficulty: str = "medium"              # Сложность: easy, medium, hard

class TestResult(Enum):
    """Результаты теста"""
    PASSED = "✅ PASSED"
    FAILED = "❌ FAILED"
    PARTIAL = "⚠️ PARTIAL"
    SKIPPED = "⏭️ SKIPPED"

# ============= ТЕСТОВЫЕ ДАННЫЕ =============

def get_test_suite() -> List[TestCase]:
    """Набор тестов для вашей RAG системы о родах и материнстве"""
    
    return [
        # === ТЕСТЫ ПОИСКА ДОКУМЕНТОВ ===
        TestCase(
            question="Что такое кесарево сечение?",
            expected_docs=["kesarevo_sechenie"],
            must_contain=["кесарево", "операция", "хирургич"],
            category="medical",
            difficulty="easy"
        ),
        
        TestCase(
            question="Как проходят первые дни с новорожденным дома?",
            expected_docs=["Малыш первые дни дома"],
            must_contain=["малыш", "дом", "первые дни", "новорожденн"],
            expected_facts=["кормление", "сон", "уход"],
            category="baby_care",
            difficulty="easy"
        ),
        
        TestCase(
            question="Какие существуют виды родов?",
            expected_docs=["Партнерские роды", "kesarevo", "роды"],
            must_contain=["естественные", "кесарево", "партнерск"],
            category="birth_types",
            difficulty="medium"
        ),
        
        TestCase(
            question="Как понять, что начались роды?",
            expected_docs=["НАчало родов", "Схватки"],
            must_contain=["схватки", "воды", "признаки"],
            expected_facts=["регулярные схватки", "отхождение вод", "слизистая пробка"],
            category="labor_start",
            difficulty="medium"
        ),
        
        TestCase(
            question="Что нужно купить для новорожденного?",
            expected_docs=["Покупки для малыша"],
            must_contain=["покуп", "вещи", "список"],
            expected_facts=["одежда", "подгузники", "кроватка"],
            category="shopping",
            difficulty="easy"
        ),
        
        TestCase(
            question="Как проходят схватки?",
            expected_docs=["Схватки"],
            must_contain=["схватк", "сокращен", "матк"],
            must_not_contain=["кесарево", "операция"],
            expected_facts=["интервал", "продолжительность", "боль"],
            category="labor_process",
            difficulty="medium"
        ),
        
        TestCase(
            question="Что такое потуги и как правильно тужиться?",
            expected_docs=["Потуги"],
            must_contain=["потуг", "туж", "выталкива"],
            expected_facts=["дыхание", "мышцы", "ребенок"],
            category="labor_process",
            difficulty="medium"
        ),
        
        TestCase(
            question="Как восстановиться после родов?",
            expected_docs=["Восстановление дома"],
            must_contain=["восстановлен", "после родов"],
            category="recovery",
            difficulty="medium"
        ),
        
        TestCase(
            question="Что такое тейпирование при беременности?",
            expected_docs=["Тейпирование"],
            must_contain=["тейп", "лента", "поддержк"],
            category="pregnancy_support",
            difficulty="easy"
        ),
        
        TestCase(
            question="Какие книги почитать о родах?",
            expected_docs=["Список книг"],
            must_contain=["книг", "литератур", "чита"],
            category="education",
            difficulty="easy"
        ),
        
        # === СЛОЖНЫЕ ВОПРОСЫ (проверка понимания контекста) ===
        TestCase(
            question="Чем естественные роды отличаются от кесарева сечения?",
            expected_docs=["kesarevo", "роды"],
            must_contain=["естественн", "кесарево", "отлич", "операци"],
            expected_facts=["хирургическое вмешательство", "восстановление", "показания"],
            category="comparison",
            difficulty="hard"
        ),
        
        TestCase(
            question="Как партнер может помочь во время родов?",
            expected_docs=["Партнерские роды"],
            must_contain=["партнер", "поддержк", "помо"],
            expected_facts=["эмоциональная поддержка", "массаж", "дыхание"],
            category="partner_support",
            difficulty="medium"
        ),
        
        TestCase(
            question="Какие есть способы облегчить боль при схватках?",
            expected_docs=["Схватки", "Основа легких родов"],
            must_contain=["боль", "облегч", "схватк"],
            expected_facts=["дыхание", "позы", "массаж", "расслабление"],
            category="pain_management",
            difficulty="hard"
        ),
        
        TestCase(
            question="Когда нужно ехать в роддом?",
            expected_docs=["НАчало родов", "Схватки"],
            must_contain=["роддом", "ехать", "когда"],
            expected_facts=["регулярные схватки", "5-7 минут", "отхождение вод"],
            category="practical",
            difficulty="medium"
        ),
        
        TestCase(
            question="Что означает запуск родов и когда он нужен?",
            expected_docs=["Запуск родов"],
            must_contain=["запуск", "стимул", "показани"],
            category="medical_intervention",
            difficulty="medium"
        )
    ]

# ============= ОСНОВНОЙ КЛАСС ТЕСТИРОВЩИКА =============

class SimpleRAGTester:
    """Простой и эффективный тестировщик RAG системы с поддержкой новых функций"""
    
    def __init__(
        self,
        vectorstore_path: str,
        openai_api_key: str,
        collection_name: str = "smart_docs",
        verbose: bool = True,
        use_enhanced_rag: bool = True,  # Новый параметр
        enable_hybrid_search: bool = True,  # Новый параметр
        enable_cache: bool = True,  # Новый параметр
        enable_reranking: bool = False  # Новый параметр
    ):
        """
        Инициализация тестировщика
        
        Args:
            vectorstore_path: Путь к векторной базе данных
            openai_api_key: API ключ OpenAI
            collection_name: Имя коллекции в ChromaDB
            verbose: Выводить подробную информацию
            use_enhanced_rag: Использовать EnhancedRAGBuilder с новыми функциями
            enable_hybrid_search: Включить гибридный поиск
            enable_cache: Включить кэширование
            enable_reranking: Включить переранжирование
        """
        self.vectorstore_path = vectorstore_path
        self.collection_name = collection_name
        self.verbose = verbose
        self.use_enhanced_rag = use_enhanced_rag and ENHANCED_RAG_AVAILABLE
        
        # Настройка OpenAI
        os.environ["OPENAI_API_KEY"] = openai_api_key
        
        # Инициализация компонентов
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
        self.llm = ChatOpenAI(temperature=0, model="gpt-4o-mini")  # Используем дешёвую модель для тестов
        
        # Новый способ загрузки через EnhancedRAGBuilder
        if self.use_enhanced_rag:
            self.enhanced_builder = EnhancedRAGBuilder(
                base_dir=str(Path(vectorstore_path).parent.parent),  # Получаем базовую директорию
                enable_hybrid_search=enable_hybrid_search,
                enable_cache=enable_cache,
                enable_reranking=enable_reranking
            )
            self._load_enhanced_vectorstore(openai_api_key)
        else:
            # Старый способ загрузки
            self.vectorstore = None
            self.qa_chain = None
            self._load_vectorstore()
        
        # Результаты тестов
        self.results = {
            'total_tests': 0,
            'passed': 0,
            'failed': 0,
            'partial': 0,
            'retrieval_accuracy': 0,
            'answer_quality': 0,
            'avg_response_time': 0,
            'failed_tests': [],
            'partial_tests': [],
            'category_scores': {},
            'test_details': [],
            'search_method': 'hybrid' if (self.use_enhanced_rag and enable_hybrid_search) else 'vector'
        }
    
    def _load_enhanced_vectorstore(self, api_key: str):
        """Загрузка векторной базы через EnhancedRAGBuilder"""
        try:
            if self.verbose:
                print(colored("📂 Загружаем векторную базу с продвинутыми функциями...", "cyan"))
                print(colored(f"   Гибридный поиск: {'✅' if self.enhanced_builder.enable_hybrid_search else '❌'}", "cyan"))
                print(colored(f"   Кэширование: {'✅' if self.enhanced_builder.enable_cache else '❌'}", "cyan"))
                print(colored(f"   Переранжирование: {'✅' if self.enhanced_builder.enable_reranking else '❌'}", "cyan"))
            
            # Загружаем существующую базу
            success = self.enhanced_builder.load_existing_database(
                collection_name=self.collection_name,
                api_key=api_key
            )
            
            if not success:
                raise ValueError("Не удалось загрузить базу данных через EnhancedRAGBuilder")
            
            # Получаем vectorstore для обратной совместимости
            self.vectorstore = self.enhanced_builder.vectorstore
            
            # Создаем QA цепочку
            prompt_template = """Используй следующий контекст, чтобы ответить на вопрос.
Если ты не знаешь ответа, так и скажи, не пытайся придумать ответ.
Отвечай на русском языке, подробно и по существу.

Контекст: {context}

Вопрос: {question}

Ответ:"""
            
            PROMPT = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )
            
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=self.vectorstore.as_retriever(search_kwargs={"k": 3}),  # Уменьшаем k для скорости
                chain_type_kwargs={"prompt": PROMPT},
                return_source_documents=True
            )
            
            if self.verbose:
                print(colored("✅ Векторная база загружена успешно с новыми функциями!\n", "green"))
                
                # Показываем статистику кэша если доступна
                if self.enhanced_builder.cache:
                    cache_stats = self.enhanced_builder.cache.get_cache_stats()
                    print(colored(f"📦 Кэш: {cache_stats['query_cache_size']} запросов в кэше", "blue"))
                    
        except Exception as e:
            print(colored(f"❌ Ошибка загрузки enhanced базы: {e}", "red"))
            print(colored("Переключаемся на стандартный режим...", "yellow"))
            self.use_enhanced_rag = False
            self._load_vectorstore()
    
    def _load_vectorstore(self):
        """Загрузка векторной базы данных"""
        try:
            if self.verbose:
                print(colored("📂 Загружаем векторную базу...", "cyan"))
            
            self.vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.vectorstore_path
            )
            
            # Создаем QA цепочку
            prompt_template = """Используй следующий контекст, чтобы ответить на вопрос.
Если ты не знаешь ответа, так и скажи, не пытайся придумать ответ.
Отвечай на русском языке, подробно и по существу.

Контекст: {context}

Вопрос: {question}

Ответ:"""
            
            PROMPT = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )
            
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=self.vectorstore.as_retriever(search_kwargs={"k": 5}),
                chain_type_kwargs={"prompt": PROMPT},
                return_source_documents=True
            )
            
            if self.verbose:
                print(colored("✅ Векторная база загружена успешно!\n", "green"))
                
        except Exception as e:
            print(colored(f"❌ Ошибка загрузки базы: {e}", "red"))
            raise
    
    def test_retrieval(self, question: str, expected_docs: List[str], k: int = 5) -> Tuple[bool, float, List[str]]:
        """
        Тестирование поиска документов
        
        Returns:
            (успешность, точность, найденные документы)
        """
        try:
            # Используем новый метод поиска если доступен
            if self.use_enhanced_rag:
                # Гибридный или векторный поиск через EnhancedRAGBuilder
                results = self.enhanced_builder.search(
                    query=question,
                    k=k,
                    use_hybrid=self.enhanced_builder.enable_hybrid_search,
                    use_reranking=self.enhanced_builder.enable_reranking,
                    use_cache=self.enhanced_builder.enable_cache
                )
            else:
                # Старый способ поиска
                results = self.vectorstore.similarity_search(question, k=k)
            
            # Извлекаем имена найденных документов
            found_docs = []
            for doc in results:
                file_name = doc.metadata.get('file_name', 'unknown')
                # Нормализуем имя файла
                file_name = file_name.lower().replace('.txt', '').replace('.pdf', '')
                found_docs.append(file_name)
            
            # Проверяем, найдены ли ожидаемые документы
            found_expected = 0
            for expected in expected_docs:
                expected_normalized = expected.lower()
                for found in found_docs:
                    if expected_normalized in found or found in expected_normalized:
                        found_expected += 1
                        break
            
            accuracy = found_expected / len(expected_docs) if expected_docs else 0
            success = accuracy >= 0.5  # Успех, если нашли хотя бы половину
            
            return success, accuracy, found_docs[:3]  # Возвращаем топ-3
            
        except Exception as e:
            if self.verbose:
                print(colored(f"❌ Ошибка при поиске: {e}", "red"))
            return False, 0, []
    
    def test_answer_quality(
        self, 
        question: str,
        must_contain: List[str] = None,
        must_not_contain: List[str] = None,
        expected_facts: List[str] = None
    ) -> Tuple[bool, float, str, Dict]:
        """
        Тестирование качества ответа
        
        Returns:
            (успешность, оценка качества, ответ, детали проверки)
        """
        try:
            start_time = time.time()
            
            # Получаем ответ от системы
            result = self.qa_chain({"query": question})
            answer = result['result']
            
            response_time = time.time() - start_time
            
            # Нормализуем ответ для проверки
            answer_lower = answer.lower()
            
            checks = {
                'must_contain': {'found': 0, 'total': 0, 'missing': []},
                'must_not_contain': {'found': 0, 'total': 0, 'found_items': []},
                'expected_facts': {'found': 0, 'total': 0, 'missing': []},
                'response_time': response_time
            }
            
            score_components = []
            
            # Проверка обязательных слов
            if must_contain:
                checks['must_contain']['total'] = len(must_contain)
                for word in must_contain:
                    if word.lower() in answer_lower:
                        checks['must_contain']['found'] += 1
                    else:
                        checks['must_contain']['missing'].append(word)
                
                contain_score = checks['must_contain']['found'] / len(must_contain)
                score_components.append(contain_score)
            
            # Проверка запрещённых слов
            if must_not_contain:
                checks['must_not_contain']['total'] = len(must_not_contain)
                for word in must_not_contain:
                    if word.lower() in answer_lower:
                        checks['must_not_contain']['found'] += 1
                        checks['must_not_contain']['found_items'].append(word)
                
                not_contain_score = 1 - (checks['must_not_contain']['found'] / len(must_not_contain))
                score_components.append(not_contain_score)
            
            # Проверка фактов
            if expected_facts:
                checks['expected_facts']['total'] = len(expected_facts)
                for fact in expected_facts:
                    # Проверяем наличие факта или его синонимов
                    if self._check_fact_presence(fact, answer_lower):
                        checks['expected_facts']['found'] += 1
                    else:
                        checks['expected_facts']['missing'].append(fact)
                
                facts_score = checks['expected_facts']['found'] / len(expected_facts)
                score_components.append(facts_score)
            
            # Общая оценка качества
            quality_score = sum(score_components) / len(score_components) if score_components else 1.0
            
            # Определяем успешность
            success = quality_score >= 0.6  # Успех при 60% и выше
            
            return success, quality_score, answer[:200] + "...", checks
            
        except Exception as e:
            if self.verbose:
                print(colored(f"❌ Ошибка при генерации ответа: {e}", "red"))
            return False, 0, "", {}
    
    def _check_fact_presence(self, fact: str, text: str) -> bool:
        """Проверка наличия факта в тексте с учётом синонимов"""
        fact_lower = fact.lower()
        
        # Простые синонимы для медицинских терминов
        synonyms = {
            "схватки": ["схватк", "сокращени", "сжати"],
            "кесарево": ["кесарев", "операци", "хирургич"],
            "дыхание": ["дыха", "дыш", "вдох", "выдох"],
            "массаж": ["массаж", "массир", "разминани"],
            "боль": ["боль", "болев", "болезнен"],
        }
        
        # Проверяем сам факт
        if fact_lower in text:
            return True
        
        # Проверяем ключевые слова факта
        fact_words = fact_lower.split()
        matching_words = sum(1 for word in fact_words if word in text)
        if matching_words >= len(fact_words) * 0.7:  # 70% слов найдено
            return True
        
        # Проверяем синонимы
        for key, syns in synonyms.items():
            if key in fact_lower:
                for syn in syns:
                    if syn in text:
                        return True
        
        return False
    
    def run_single_test(self, test_case: TestCase) -> Dict[str, Any]:
        """Запуск одного теста"""
        if self.verbose:
            print(colored(f"\n🔍 Тестируем: {test_case.question}", "yellow"))
        
        test_result = {
            'question': test_case.question,
            'category': test_case.category,
            'difficulty': test_case.difficulty,
            'retrieval_success': False,
            'retrieval_accuracy': 0,
            'answer_success': False,
            'answer_quality': 0,
            'overall_result': TestResult.FAILED,
            'issues': []
        }
        
        # Тест поиска
        retrieval_success, retrieval_accuracy, found_docs = self.test_retrieval(
            test_case.question,
            test_case.expected_docs
        )
        
        test_result['retrieval_success'] = retrieval_success
        test_result['retrieval_accuracy'] = retrieval_accuracy
        test_result['found_docs'] = found_docs
        
        if not retrieval_success:
            test_result['issues'].append(f"Не найдены документы: {test_case.expected_docs}")
            if self.verbose:
                print(colored(f"  ❌ Поиск: найдено {retrieval_accuracy*100:.0f}% документов", "red"))
                print(colored(f"     Искали: {test_case.expected_docs}", "grey"))
                print(colored(f"     Нашли: {found_docs}", "grey"))
        else:
            if self.verbose:
                print(colored(f"  ✅ Поиск: найдены нужные документы", "green"))
        
        # Тест качества ответа
        answer_success, answer_quality, answer_preview, checks = self.test_answer_quality(
            test_case.question,
            test_case.must_contain,
            test_case.must_not_contain,
            test_case.expected_facts
        )
        
        test_result['answer_success'] = answer_success
        test_result['answer_quality'] = answer_quality
        test_result['answer_preview'] = answer_preview
        test_result['response_time'] = checks.get('response_time', 0)
        
        # Анализ проблем с ответом
        if not answer_success:
            if checks.get('must_contain', {}).get('missing'):
                test_result['issues'].append(f"Отсутствуют слова: {checks['must_contain']['missing']}")
            if checks.get('must_not_contain', {}).get('found_items'):
                test_result['issues'].append(f"Найдены запрещённые слова: {checks['must_not_contain']['found_items']}")
            if checks.get('expected_facts', {}).get('missing'):
                test_result['issues'].append(f"Отсутствуют факты: {checks['expected_facts']['missing']}")
            
            if self.verbose:
                print(colored(f"  ❌ Ответ: качество {answer_quality*100:.0f}%", "red"))
                for issue in test_result['issues']:
                    print(colored(f"     {issue}", "grey"))
        else:
            if self.verbose:
                print(colored(f"  ✅ Ответ: качество {answer_quality*100:.0f}%", "green"))
        
        # Определение итогового результата
        if retrieval_success and answer_success:
            test_result['overall_result'] = TestResult.PASSED
        elif retrieval_success or answer_success:
            test_result['overall_result'] = TestResult.PARTIAL
        else:
            test_result['overall_result'] = TestResult.FAILED
        
        if self.verbose:
            print(colored(f"  {test_result['overall_result'].value}", 
                        "green" if "PASSED" in test_result['overall_result'].value else 
                        "yellow" if "PARTIAL" in test_result['overall_result'].value else "red"))
        
        return test_result
    
    def run_all_tests(self, test_cases: List[TestCase] = None) -> Dict[str, Any]:
        """Запуск всех тестов"""
        if test_cases is None:
            test_cases = get_test_suite()
        
        print(colored(f"\n{'='*60}", "cyan"))
        print(colored(f"🚀 ЗАПУСК ТЕСТИРОВАНИЯ RAG СИСТЕМЫ", "cyan", attrs=['bold']))
        print(colored(f"{'='*60}\n", "cyan"))
        
        print(f"📊 Всего тестов: {len(test_cases)}")
        print(f"📁 База данных: {self.vectorstore_path}")
        print(f"🤖 Модель: GPT-4o-mini\n")
        
        # Сброс результатов
        self.results = {
            'total_tests': len(test_cases),
            'passed': 0,
            'failed': 0,
            'partial': 0,
            'retrieval_accuracy': [],
            'answer_quality': [],
            'response_times': [],
            'failed_tests': [],
            'partial_tests': [],
            'category_scores': {},
            'test_details': []
        }
        
        # Запуск тестов
        for i, test_case in enumerate(test_cases, 1):
            print(colored(f"\n[{i}/{len(test_cases)}]", "white", attrs=['bold']), end="")
            
            result = self.run_single_test(test_case)
            self.results['test_details'].append(result)
            
            # Обновление статистики
            if result['overall_result'] == TestResult.PASSED:
                self.results['passed'] += 1
            elif result['overall_result'] == TestResult.PARTIAL:
                self.results['partial'] += 1
                self.results['partial_tests'].append({
                    'question': test_case.question,
                    'issues': result['issues']
                })
            else:
                self.results['failed'] += 1
                self.results['failed_tests'].append({
                    'question': test_case.question,
                    'issues': result['issues']
                })
            
            # Сбор метрик
            self.results['retrieval_accuracy'].append(result['retrieval_accuracy'])
            self.results['answer_quality'].append(result['answer_quality'])
            self.results['response_times'].append(result['response_time'])
            
            # Статистика по категориям
            category = test_case.category
            if category not in self.results['category_scores']:
                self.results['category_scores'][category] = {
                    'total': 0, 'passed': 0, 'failed': 0, 'partial': 0
                }
            
            self.results['category_scores'][category]['total'] += 1
            if result['overall_result'] == TestResult.PASSED:
                self.results['category_scores'][category]['passed'] += 1
            elif result['overall_result'] == TestResult.PARTIAL:
                self.results['category_scores'][category]['partial'] += 1
            else:
                self.results['category_scores'][category]['failed'] += 1
        
        # Вычисление средних значений
        self.results['avg_retrieval_accuracy'] = sum(self.results['retrieval_accuracy']) / len(self.results['retrieval_accuracy'])
        self.results['avg_answer_quality'] = sum(self.results['answer_quality']) / len(self.results['answer_quality'])
        self.results['avg_response_time'] = sum(self.results['response_times']) / len(self.results['response_times'])
        
        # Показ результатов
        self._display_results()
        
        # Сохранение результатов
        self._save_results()
        
        return self.results
    
    def _display_results(self):
        """Красивый вывод результатов тестирования"""
        print(colored(f"\n\n{'='*60}", "cyan"))
        print(colored(f"📊 РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ", "cyan", attrs=['bold']))
        print(colored(f"{'='*60}\n", "cyan"))
        
        # Показываем используемые функции
        if self.use_enhanced_rag:
            print(colored("🔧 ИСПОЛЬЗУЕМЫЕ ФУНКЦИИ:", "white", attrs=['bold']))
            print(f"  🔍 Метод поиска: {'Гибридный (Vector + BM25)' if self.enhanced_builder.enable_hybrid_search else 'Векторный'}")
            print(f"  📦 Кэширование: {'✅ Включено' if self.enhanced_builder.enable_cache else '❌ Выключено'}")
            print(f"  🎯 Переранжирование: {'✅ Включено' if self.enhanced_builder.enable_reranking else '❌ Выключено'}")
            
            # Статистика кэша
            if self.enhanced_builder.cache:
                cache_stats = self.enhanced_builder.cache.get_cache_stats()
                print(f"  💾 Кэш хитов: {cache_stats['cache_hits']}/{cache_stats['total_queries']} ({cache_stats['hit_rate']:.1f}%)")
            print()
        
        # Общая статистика
        total = self.results['total_tests']
        passed = self.results['passed']
        partial = self.results['partial']
        failed = self.results['failed']
        
        success_rate = (passed / total) * 100 if total > 0 else 0
        
        print(colored("📈 ОБЩАЯ СТАТИСТИКА:", "white", attrs=['bold']))
        print(f"  ✅ Успешных: {passed}/{total} ({success_rate:.1f}%)")
        print(f"  ⚠️  Частичных: {partial}/{total} ({(partial/total)*100:.1f}%)")
        print(f"  ❌ Провалено: {failed}/{total} ({(failed/total)*100:.1f}%)")
        
        # Метрики качества
        print(colored("\n🎯 МЕТРИКИ КАЧЕСТВА:", "white", attrs=['bold']))
        print(f"  🔍 Точность поиска: {self.results['avg_retrieval_accuracy']*100:.1f}%")
        print(f"  💬 Качество ответов: {self.results['avg_answer_quality']*100:.1f}%")
        print(f"  ⏱️  Среднее время ответа: {self.results['avg_response_time']:.2f} сек")
        
        # Статистика по категориям
        print(colored("\n📂 ПО КАТЕГОРИЯМ:", "white", attrs=['bold']))
        
        category_data = []
        for category, stats in self.results['category_scores'].items():
            success_rate = (stats['passed'] / stats['total']) * 100 if stats['total'] > 0 else 0
            category_data.append([
                category.replace('_', ' ').title(),
                f"{stats['passed']}/{stats['total']}",
                f"{success_rate:.0f}%",
                "✅" if success_rate >= 70 else "⚠️" if success_rate >= 40 else "❌"
            ])
        
        print(tabulate(
            category_data,
            headers=["Категория", "Успешно", "Процент", "Статус"],
            tablefmt="pretty"
        ))
        
        # Проблемные области
        if self.results['failed_tests']:
            print(colored("\n⚠️ ПРОБЛЕМНЫЕ ТЕСТЫ:", "yellow", attrs=['bold']))
            for i, test in enumerate(self.results['failed_tests'][:5], 1):
                print(f"\n  {i}. ❌ {test['question']}")
                for issue in test['issues']:
                    print(colored(f"     → {issue}", "red"))
        
        if self.results['partial_tests']:
            print(colored("\n⚠️ ЧАСТИЧНО УСПЕШНЫЕ:", "yellow", attrs=['bold']))
            for i, test in enumerate(self.results['partial_tests'][:3], 1):
                print(f"\n  {i}. ⚠️  {test['question']}")
                for issue in test['issues']:
                    print(colored(f"     → {issue}", "yellow"))
        
        # Рекомендации
        print(colored("\n💡 РЕКОМЕНДАЦИИ:", "white", attrs=['bold']))
        
        if self.results['avg_retrieval_accuracy'] < 0.7:
            print(colored("  • Улучшить индексацию: рассмотрите другую стратегию чанкинга", "yellow"))
            print(colored("  • Добавить overlap между чанками для лучшего контекста", "yellow"))
        
        if self.results['avg_answer_quality'] < 0.7:
            print(colored("  • Оптимизировать промпт для генерации ответов", "yellow"))
            print(colored("  • Увеличить количество извлекаемых чанков (k)", "yellow"))
        
        if self.results['avg_response_time'] > 5:
            print(colored("  • Рассмотреть кэширование частых запросов", "yellow"))
            print(colored("  • Оптимизировать размер чанков", "yellow"))
        
        # Итоговая оценка
        print(colored(f"\n{'='*60}", "cyan"))
        overall_score = (self.results['avg_retrieval_accuracy'] + self.results['avg_answer_quality']) / 2 * 100
        
        if overall_score >= 80:
            print(colored(f"🎉 ОТЛИЧНЫЙ РЕЗУЛЬТАТ! Система готова к использованию.", "green", attrs=['bold']))
            print(colored(f"   Общая оценка: {overall_score:.1f}%", "green"))
        elif overall_score >= 60:
            print(colored(f"👍 ХОРОШИЙ РЕЗУЛЬТАТ. Есть что улучшить.", "yellow", attrs=['bold']))
            print(colored(f"   Общая оценка: {overall_score:.1f}%", "yellow"))
        else:
            print(colored(f"⚠️  ТРЕБУЕТСЯ ДОРАБОТКА. Система нуждается в оптимизации.", "red", attrs=['bold']))
            print(colored(f"   Общая оценка: {overall_score:.1f}%", "red"))
        
        # Показываем улучшения от новых функций если используются
        if self.use_enhanced_rag and self.enhanced_builder.enable_hybrid_search:
            print(colored(f"\n📈 Метод поиска: Гибридный (Vector + BM25)", "blue"))
            if self.enhanced_builder.cache:
                cache_stats = self.enhanced_builder.cache.get_cache_stats()
                if cache_stats['cache_hits'] > 0:
                    print(colored(f"💨 Ускорение от кэша: {cache_stats['cache_hits']} запросов выполнены мгновенно", "blue"))
        
        print(colored(f"{'='*60}\n", "cyan"))
    
    def _save_results(self):
        """Сохранение результатов в файл"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_dir = Path("rag_test_results")
        results_dir.mkdir(exist_ok=True)
        
        # Сохранение JSON
        results_file = results_dir / f"test_results_{timestamp}.json"
        
        # Подготовка данных для сохранения
        save_data = {
            'timestamp': timestamp,
            'summary': {
                'total_tests': self.results['total_tests'],
                'passed': self.results['passed'],
                'partial': self.results['partial'],
                'failed': self.results['failed'],
                'success_rate': (self.results['passed'] / self.results['total_tests']) * 100,
                'avg_retrieval_accuracy': self.results['avg_retrieval_accuracy'],
                'avg_answer_quality': self.results['avg_answer_quality'],
                'avg_response_time': self.results['avg_response_time']
            },
            'category_scores': self.results['category_scores'],
            'failed_tests': self.results['failed_tests'],
            'partial_tests': self.results['partial_tests'],
            'test_details': [
                {
                    'question': detail['question'],
                    'category': detail['category'],
                    'result': detail['overall_result'].value,
                    'retrieval_accuracy': detail['retrieval_accuracy'],
                    'answer_quality': detail['answer_quality'],
                    'response_time': detail['response_time'],
                    'issues': detail['issues']
                }
                for detail in self.results['test_details']
            ]
        }
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)
        
        print(colored(f"💾 Результаты сохранены: {results_file}", "green"))
    
    def compare_search_methods(self, test_queries: List[str] = None) -> Dict:
        """Сравнение разных методов поиска (векторный vs гибридный)"""
        if not self.use_enhanced_rag:
            print(colored("⚠️ Сравнение методов доступно только с EnhancedRAGBuilder", "yellow"))
            return {}
        
        if test_queries is None:
            test_queries = [
                "Как понять, что начались роды?",
                "Что нужно купить для новорожденного?",
                "Что означает запуск родов?"
            ]
        
        print(colored(f"\n{'='*60}", "cyan"))
        print(colored("🔬 СРАВНЕНИЕ МЕТОДОВ ПОИСКА", "cyan", attrs=['bold']))
        print(colored(f"{'='*60}\n", "cyan"))
        
        comparison_results = {
            'queries': [],
            'vector_time': [],
            'hybrid_time': [],
            'cache_time': [],
            'different_results': 0
        }
        
        for query in test_queries:
            print(colored(f"\n📝 Запрос: {query}", "yellow"))
            print("-" * 50)
            
            # 1. Векторный поиск
            start = time.time()
            results_vector = self.enhanced_builder.search(query, k=3, use_hybrid=False, use_cache=False)
            time_vector = time.time() - start
            comparison_results['vector_time'].append(time_vector)
            
            print(f"1️⃣ Векторный поиск: {time_vector:.3f} сек")
            print(f"   Топ результат: {results_vector[0].metadata.get('file_name', 'unknown')[:30] if results_vector else 'Не найдено'}")
            
            # 2. Гибридный поиск
            start = time.time()
            results_hybrid = self.enhanced_builder.search(query, k=3, use_hybrid=True, use_cache=False)
            time_hybrid = time.time() - start
            comparison_results['hybrid_time'].append(time_hybrid)
            
            print(f"2️⃣ Гибридный поиск: {time_hybrid:.3f} сек")
            print(f"   Топ результат: {results_hybrid[0].metadata.get('file_name', 'unknown')[:30] if results_hybrid else 'Не найдено'}")
            
            # 3. Из кэша (второй запрос)
            start = time.time()
            results_cached = self.enhanced_builder.search(query, k=3, use_hybrid=True, use_cache=True)
            time_cached = time.time() - start
            comparison_results['cache_time'].append(time_cached)
            
            if time_cached < 0.01:
                print(colored(f"3️⃣ Из кэша: {time_cached:.4f} сек (ускорение в {int(time_hybrid/time_cached)}x!)", "green"))
            else:
                print(f"3️⃣ Повторный запрос: {time_cached:.3f} сек")
            
            # Проверяем различия
            if results_vector and results_hybrid:
                if results_vector[0].page_content != results_hybrid[0].page_content:
                    comparison_results['different_results'] += 1
                    print(colored("   ✨ Методы нашли РАЗНЫЕ документы!", "green"))
            
            comparison_results['queries'].append(query)
        
        # Итоговая статистика
        print(colored(f"\n{'='*60}", "cyan"))
        print(colored("📊 ИТОГИ СРАВНЕНИЯ:", "white", attrs=['bold']))
        
        avg_vector = sum(comparison_results['vector_time']) / len(comparison_results['vector_time'])
        avg_hybrid = sum(comparison_results['hybrid_time']) / len(comparison_results['hybrid_time'])
        avg_cache = sum(comparison_results['cache_time']) / len(comparison_results['cache_time'])
        
        print(f"⏱️ Среднее время:")
        print(f"  Векторный: {avg_vector:.3f} сек")
        print(f"  Гибридный: {avg_hybrid:.3f} сек")
        print(f"  Из кэша: {avg_cache:.4f} сек")
        
        print(f"\n📈 Различия в результатах: {comparison_results['different_results']}/{len(test_queries)} запросов")
        
        if self.enhanced_builder.cache:
            cache_stats = self.enhanced_builder.cache.get_cache_stats()
            print(f"💾 Эффективность кэша: {cache_stats['hit_rate']:.1f}%")
        
        return comparison_results
        """Сравнение с предыдущими результатами"""
        try:
            with open(baseline_file, 'r', encoding='utf-8') as f:
                baseline = json.load(f)
            
            print(colored("\n📊 СРАВНЕНИЕ С BASELINE:", "cyan", attrs=['bold']))
            
            current_success = (self.results['passed'] / self.results['total_tests']) * 100
            baseline_success = baseline['summary']['success_rate']
            
            diff = current_success - baseline_success
            
            if diff > 0:
                print(colored(f"  ↗️ Улучшение на {diff:.1f}%", "green"))
            elif diff < 0:
                print(colored(f"  ↘️ Ухудшение на {abs(diff):.1f}%", "red"))
            else:
                print(colored(f"  → Без изменений", "yellow"))
            
            # Детальное сравнение
            metrics_comparison = [
                ["Метрика", "Текущее", "Baseline", "Изменение"],
                [
                    "Точность поиска",
                    f"{self.results['avg_retrieval_accuracy']*100:.1f}%",
                    f"{baseline['summary']['avg_retrieval_accuracy']*100:.1f}%",
                    f"{(self.results['avg_retrieval_accuracy'] - baseline['summary']['avg_retrieval_accuracy'])*100:+.1f}%"
                ],
                [
                    "Качество ответов",
                    f"{self.results['avg_answer_quality']*100:.1f}%",
                    f"{baseline['summary']['avg_answer_quality']*100:.1f}%",
                    f"{(self.results['avg_answer_quality'] - baseline['summary']['avg_answer_quality'])*100:+.1f}%"
                ],
                [
                    "Время ответа",
                    f"{self.results['avg_response_time']:.2f}s",
                    f"{baseline['summary']['avg_response_time']:.2f}s",
                    f"{self.results['avg_response_time'] - baseline['summary']['avg_response_time']:+.2f}s"
                ]
            ]
            
            print("\n" + tabulate(metrics_comparison, headers="firstrow", tablefmt="pretty"))
            
        except FileNotFoundError:
            print(colored(f"⚠️  Baseline файл не найден: {baseline_file}", "yellow"))
        except Exception as e:
            print(colored(f"❌ Ошибка при сравнении: {e}", "red"))


# ============= ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ =============

def quick_test_rag(vectorstore_path: str, openai_api_key: str):
    """Быстрый тест RAG системы с несколькими вопросами"""
    
    print(colored("\n🚀 БЫСТРЫЙ ТЕСТ RAG СИСТЕМЫ", "cyan", attrs=['bold']))
    print(colored("="*50, "cyan"))
    
    tester = SimpleRAGTester(
        vectorstore_path=vectorstore_path,
        openai_api_key=openai_api_key,
        verbose=False
    )
    
    # Быстрые тесты
    quick_tests = [
        "Что такое кесарево сечение?",
        "Как понять что начались роды?",
        "Что купить для новорожденного?",
        "Какие есть виды родов?",
        "Как облегчить боль при схватках?"
    ]
    
    for i, question in enumerate(quick_tests, 1):
        print(f"\n{i}. {question}")
        
        # Поиск
        results = tester.vectorstore.similarity_search(question, k=3)
        print(colored(f"   Найдено документов: {len(results)}", "blue"))
        
        # Ответ
        result = tester.qa_chain({"query": question})
        answer = result['result'][:150] + "..."
        print(colored(f"   Ответ: {answer}", "green"))
    
    print(colored("\n✅ Быстрый тест завершён!", "green"))


# ============= ГЛАВНАЯ ФУНКЦИЯ =============

def main():
    """Главная функция для запуска тестирования"""
    
    # Конфигурация
    import os
    
    # Попробуем получить ключ из переменной окружения или попросим ввести
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    if not OPENAI_API_KEY:
        print(colored("🔑 Введите ваш OpenAI API ключ:", "yellow"))
        OPENAI_API_KEY = input("sk-").strip()
        if OPENAI_API_KEY and not OPENAI_API_KEY.startswith("sk-"):
            OPENAI_API_KEY = "sk-" + OPENAI_API_KEY
    
    # Автоматический поиск базы данных
    db_dir = Path("./rag_system/database")
    if db_dir.exists():
        # Ищем папки вида smart_docs_*
        db_folders = list(db_dir.glob("smart_docs_*"))
        if db_folders:
            # Берём самую новую (последнюю созданную)
            VECTORSTORE_PATH = str(sorted(db_folders, key=lambda x: x.stat().st_mtime)[-1])
            print(colored(f"📁 Найдена база данных: {VECTORSTORE_PATH}", "green"))
        else:
            print(colored("❌ База данных не найдена в ./rag_system/database/", "red"))
            print(colored("   Сначала создайте базу с помощью smart_rag.py", "yellow"))
            return None
    else:
        print(colored("❌ Папка ./rag_system/database не существует", "red"))
        print(colored("   Сначала создайте базу с помощью smart_rag.py", "yellow"))
        return None
    
    if not OPENAI_API_KEY:
        print(colored("❌ OpenAI API ключ не указан", "red"))
        return None
    
    # Спрашиваем о режиме тестирования
    print(colored("\n🔧 Выберите режим тестирования:", "cyan"))
    print("1. Стандартный (только векторный поиск)")
    print("2. Продвинутый (гибридный поиск + кэширование)")
    print("3. Полный (гибридный + кэш + переранжирование)")
    
    mode_choice = input("\nВаш выбор (1/2/3) [по умолчанию 2]: ").strip() or "2"
    
    use_enhanced = mode_choice in ["2", "3"]
    enable_hybrid = mode_choice in ["2", "3"]
    enable_cache = mode_choice in ["2", "3"]
    enable_reranking = mode_choice == "3"
    
    # Создание тестировщика
    print(colored("\n🔧 Инициализация тестировщика...", "cyan"))
    tester = SimpleRAGTester(
        vectorstore_path=VECTORSTORE_PATH,
        openai_api_key=OPENAI_API_KEY,
        verbose=True,
        use_enhanced_rag=use_enhanced,
        enable_hybrid_search=enable_hybrid,
        enable_cache=enable_cache,
        enable_reranking=enable_reranking
    )
    
    # Запуск всех тестов
    results = tester.run_all_tests()
    
    # Опционально: сравнение методов поиска
    if use_enhanced:
        print(colored("\n💡 Хотите сравнить методы поиска? (y/n): ", "yellow"), end="")
        if input().lower() == 'y':
            tester.compare_search_methods()
    
    # Опционально: сравнение с baseline
    baseline_files = list(Path("rag_test_results").glob("test_results_*.json")) if Path("rag_test_results").exists() else []
    if baseline_files:
        print(colored(f"\n📊 Найдено {len(baseline_files)} предыдущих результатов", "cyan"))
        print(colored("Сравнить с последним? (y/n): ", "yellow"), end="")
        if input().lower() == 'y':
            latest_baseline = str(sorted(baseline_files)[-1])
            tester.compare_with_baseline(latest_baseline)
    
    return results


def run_quick_test():
    """Быстрый тест с 5 вопросами"""
    import os
    
    # Получаем API ключ
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    if not OPENAI_API_KEY:
        print(colored("🔑 Введите ваш OpenAI API ключ:", "yellow"))
        OPENAI_API_KEY = input("sk-").strip()
        if OPENAI_API_KEY and not OPENAI_API_KEY.startswith("sk-"):
            OPENAI_API_KEY = "sk-" + OPENAI_API_KEY
    
    # Автоматический поиск базы
    db_dir = Path("./rag_system/database")
    if db_dir.exists():
        db_folders = list(db_dir.glob("smart_docs_*"))
        if db_folders:
            VECTORSTORE_PATH = str(sorted(db_folders, key=lambda x: x.stat().st_mtime)[-1])
            print(colored(f"📁 Используем базу: {VECTORSTORE_PATH}", "green"))
        else:
            print(colored("❌ База данных не найдена", "red"))
            return
    else:
        print(colored("❌ Папка базы данных не существует", "red"))
        return
    
    # Спрашиваем о методе поиска
    print(colored("\n🔍 Какой метод использовать?", "cyan"))
    print("1. Векторный (классический)")
    print("2. Гибридный (Vector + BM25)")
    method = input("Выбор (1/2) [по умолчанию 2]: ").strip() or "2"
    
    use_enhanced = method == "2"
    
    # Используем стандартную функцию быстрого теста с новыми параметрами
    if use_enhanced and ENHANCED_RAG_AVAILABLE:
        print(colored("\n🚀 БЫСТРЫЙ ТЕСТ С ГИБРИДНЫМ ПОИСКОМ", "cyan", attrs=['bold']))
        tester = SimpleRAGTester(
            vectorstore_path=VECTORSTORE_PATH,
            openai_api_key=OPENAI_API_KEY,
            verbose=False,
            use_enhanced_rag=True,
            enable_hybrid_search=True,
            enable_cache=True
        )
    else:
        print(colored("\n🚀 БЫСТРЫЙ ТЕСТ С ВЕКТОРНЫМ ПОИСКОМ", "cyan", attrs=['bold']))
        quick_test_rag(VECTORSTORE_PATH, OPENAI_API_KEY)
        return
    
    # Быстрые тесты с новым методом
    quick_tests = [
        "Что такое кесарево сечение?",
        "Как понять что начались роды?",
        "Что купить для новорожденного?",
        "Какие есть виды родов?",
        "Как облегчить боль при схватках?"
    ]
    
    print(colored("="*50, "cyan"))
    
    for i, question in enumerate(quick_tests, 1):
        print(f"\n{i}. {question}")
        
        # Поиск с новым методом
        start = time.time()
        results = tester.enhanced_builder.search(question, k=3, use_hybrid=True)
        search_time = time.time() - start
        
        print(colored(f"   Найдено за {search_time:.3f} сек", "blue"))
        print(colored(f"   Документы: {len(results)}", "blue"))
        
        # Краткий ответ
        if results:
            preview = results[0].page_content[:150].replace('\n', ' ') + "..."
            print(colored(f"   Превью: {preview}", "green"))
    
    # Показываем статистику кэша
    if tester.enhanced_builder.cache:
        stats = tester.enhanced_builder.cache.get_cache_stats()
        print(colored(f"\n📊 Кэш: {stats['cache_hits']}/{stats['total_queries']} хитов ({stats['hit_rate']:.1f}%)", "cyan"))
    
    print(colored("\n✅ Быстрый тест завершён!", "green"))


if __name__ == "__main__":
    # Автоматический выбор режима
    print(colored("="*60, "cyan"))
    print(colored("🚀 RAG TESTER V2 - Тестирование системы", "cyan", attrs=['bold']))
    print(colored("="*60, "cyan"))
    
    print("\nВыберите режим:")
    print("1. Полное тестирование (15 тестов)")
    print("2. Быстрый тест (5 вопросов)")
    print("3. Сравнение методов поиска (новое!)")
    print("4. Выход")
    
    choice = input("\nВаш выбор (1/2/3/4): ").strip()
    
    if choice == "1":
        results = main()
        if results:
            print(colored("\n✅ Тестирование завершено!", "green"))
    elif choice == "2":
        run_quick_test()
    elif choice == "3":
        # Быстрое сравнение методов
        import os
        OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
        if not OPENAI_API_KEY:
            print(colored("🔑 Введите ваш OpenAI API ключ:", "yellow"))
            OPENAI_API_KEY = input("sk-").strip()
            if OPENAI_API_KEY and not OPENAI_API_KEY.startswith("sk-"):
                OPENAI_API_KEY = "sk-" + OPENAI_API_KEY
        
        db_dir = Path("./rag_system/database")
        if db_dir.exists():
            db_folders = list(db_dir.glob("smart_docs_*"))
            if db_folders:
                VECTORSTORE_PATH = str(sorted(db_folders, key=lambda x: x.stat().st_mtime)[-1])
                
                tester = SimpleRAGTester(
                    vectorstore_path=VECTORSTORE_PATH,
                    openai_api_key=OPENAI_API_KEY,
                    verbose=True,
                    use_enhanced_rag=True,
                    enable_hybrid_search=True,
                    enable_cache=True,
                    enable_reranking=False
                )
                
                tester.compare_search_methods()
            else:
                print(colored("❌ База данных не найдена", "red"))
        else:
            print(colored("❌ Папка базы данных не существует", "red"))
    else:
        print(colored("👋 До свидания!", "yellow"))