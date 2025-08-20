# app.py
# ---------------------------------------------
# WebUI-чат для RAG-базы с нумерованными цитатами [1]
# и скрытым списком источников под "➕ Источники" (аккордеон).
# Ссылки открываются в новой вкладке.
# ---------------------------------------------

import os
import time
from typing import List, Tuple
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()  # подхватит OPENAI_API_KEY из .env

import gradio as gr
from openai import OpenAI

# Твой модуль с билдером базы
try:
    from smart_rag import EnhancedRAGBuilder  # убедись, что файл называется smart_rag.py
except Exception as e:
    EnhancedRAGBuilder = None
    print("[WARN] Не удалось импортировать EnhancedRAGBuilder из smart_rag.py:", e)

# ---------------- БАЗОВЫЕ НАСТРОЙКИ ----------------

DEFAULT_MODEL = "gpt-3.5-turbo"  # по умолчанию — 3.5, как просил

BASE_SYSTEM_PROMPT = (
    "Ты — аккуратный помощник. Отвечай на русском языке, кратко и по делу.\n"
    "Если включён режим RAG, отвечай строго на основе предоставленных контекстов. "
    "Когда опираешься на контекст, ставь метки ссылок в тексте ответа в виде [1], [2], ... — "
    "эти номера должны соответствовать списку 'Источники' ниже. Не выдумывай ссылки и не цитируй то, чего нет в контексте.\n"
    "Если информации в источниках не хватает — явно скажи, чего не хватает."
)

STRICT_RAG_ADDON = (
    "Строгий режим: если в контексте нет фактов для ответа — не придумывай. "
    "Скажи, что данных недостаточно, и укажи, каких фрагментов/терминов не хватает."
)

# ---------------- УТИЛИТЫ ----------------

def ensure_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Переменная окружения OPENAI_API_KEY не установлена. "
            "Добавь её в .env или экспортируй в окружение."
        )
    return OpenAI(api_key=api_key)

def mk_file_uri(p: str) -> str:
    try:
        return Path(p).resolve().as_uri()  # file:///...
    except Exception:
        return ""

def format_sources_html(docs: List) -> str:
    """
    Рисует список источников HTML-списком.
    Каждая ссылка открывается в новой вкладке (target="_blank").
    """
    if not docs:
        return "<em>Нет источников.</em>"

    lis = []
    for i, d in enumerate(docs, start=1):
        meta = getattr(d, "metadata", {}) or {}
        fn = meta.get("file_name", "unknown")
        file_path = meta.get("file_path")
        source_url = meta.get("source_url")  # если где-то добавляешь исходный URL
        score = meta.get("rerank_score", "N/A")
        level = meta.get("chunk_level", meta.get("chunk_type", "chunk"))
        chunk_id = meta.get("chunk_id", "")

        link = ""
        if source_url:
            link = source_url
        elif file_path:
            link = mk_file_uri(file_path)

        if link:
            a = f'<a href="{link}" target="_blank" rel="noopener noreferrer">{fn}</a>'
            line = f"[{i}] {a} · level={level} · score={score} · {chunk_id}"
        else:
            extra = f" · path={file_path}" if file_path else ""
            line = f"[{i}] {fn} · level={level} · score={score} · {chunk_id}{extra}"

        lis.append(f"<li>{line}</li>")

    return "<ol>\n" + "\n".join(lis) + "\n</ol>"

def build_system_prompt(use_rag: bool, strict_rag: bool) -> str:
    parts = [BASE_SYSTEM_PROMPT]
    if use_rag and strict_rag:
        parts.append(STRICT_RAG_ADDON)
    return "\n".join(parts)

# ---------------- ЗАГРУЗКА/ПРОВЕРКА БАЗЫ ----------------

def load_rag(base_dir: str = "./rag_system") -> Tuple[EnhancedRAGBuilder, str]:
    """Пытается загрузить существующую векторную базу (созданную твоим билдерами)."""
    if EnhancedRAGBuilder is None:
        return None, "❌ EnhancedRAGBuilder не импортирован. Проверь smart_rag.py рядом с app.py."

    builder = EnhancedRAGBuilder(base_dir)
    ok = False
    try:
        ok = builder.load_existing_database()  # в изначальной версии метод без api_key
    except TypeError:
        # Если у тебя расширенная сигнатура, подстрахуемся:
        ok = builder.load_existing_database(collection_name="smart_docs")

    if ok:
        info = builder.get_database_info()
        status = (
            f"✅ Векторная база загружена: {info.get('documents_count', 0)} док-ов · "
            f"стратегия: {info.get('chunk_strategy')} · размер ~ {info.get('db_size_mb', 0):.2f} MB"
        )
    else:
        status = (
            "❌ Не удалось загрузить векторную базу. Убедись, что ранее ты запустил сборку, "
            "а рядом лежит rag_system/metadata.json и сама база."
        )
    return builder, status

RAG_BUILDER, RAG_STATUS = load_rag()

def retrieve_docs_wrapper(
    query: str,
    k: int,
    rerank_top_k: int,
    use_hybrid: bool,
    use_cache: bool,
    use_reranking: bool
) -> List:
    """
    Унифицированный способ получить документы:
    - если в EnhancedRAGBuilder есть метод search(...) — используем его (поддерживает гибрид/кэш/переранж).
    - иначе делаем similarity_search и, при необходимости, GPT-переранжирование.
    """
    if not RAG_BUILDER or not RAG_BUILDER.vectorstore:
        return []

    # Новый интерфейс (если есть)
    if hasattr(RAG_BUILDER, "search"):
        try:
            return RAG_BUILDER.search(
                query=query,
                k=int(k),
                use_hybrid=bool(use_hybrid),
                use_cache=bool(use_cache),
                use_reranking=bool(use_reranking),
            )
        except Exception as e:
            print("[WARN] Enhanced search() упал, откатываемся на similarity_search:", e)

    # Классический путь
    docs = RAG_BUILDER.vectorstore.similarity_search(query, k=int(k))
    if use_reranking and hasattr(RAG_BUILDER, "smart_rerank_with_gpt"):
        try:
            docs = RAG_BUILDER.smart_rerank_with_gpt(query, docs, top_k=int(rerank_top_k))
        except Exception as e:
            print("[WARN] smart_rerank_with_gpt() упал, используем исходный порядок:", e)
    return docs

# ---------------- ОСНОВНАЯ ФУНКЦИЯ ОТВЕТА ----------------

def chat_fn(
    message: str,
    history: List[Tuple[str, str]],

    # Доп. параметры интерфейса
    use_rag: bool,
    show_sources: bool,
    use_hybrid: bool,
    use_cache: bool,
    use_reranking: bool,
    k: int,
    rerank_top_k: int,
    model_name: str,
    temperature: float,
    max_tokens: int,
    strict_rag: bool,
    history_limit: int
):
    """
    Основная функция для gr.ChatInterface.
    Возвращает кортеж: (ответ_в_чат, sources_html_для_аккордеона)
    """
    try:
        client = ensure_openai_client()
    except Exception as e:
        return f"❌ Ошибка ключа OpenAI: {e}", "<em>Нет источников.</em>"

    # Собираем историю (ограничим последние N пар)
    trimmed_pairs = history[-int(history_limit):] if history else []
    messages = [{"role": "system", "content": build_system_prompt(use_rag, strict_rag)}]
    for u, a in trimmed_pairs:
        if u:
            messages.append({"role": "user", "content": u})
        if a:
            messages.append({"role": "assistant", "content": a})

    retrieved_docs = []
    ctx_indexed_docs = []  # [(idx, doc), ...]
    context_block = ""
    search_ms = None

    if use_rag and RAG_BUILDER and RAG_BUILDER.vectorstore:
        # Поиск
        t0 = time.time()
        retrieved_docs = retrieve_docs_wrapper(
            query=message,
            k=k,
            rerank_top_k=rerank_top_k,
            use_hybrid=use_hybrid,
            use_cache=use_cache,
            use_reranking=use_reranking
        )
        search_ms = int((time.time() - t0) * 1000)

        # Формируем контекст из top-N документов (пронумерованных для цитирования)
        top_docs = retrieved_docs[:5]
        ctx_indexed_docs = list(enumerate(top_docs, start=1))

        ctx_parts = []
        for idx, d in ctx_indexed_docs:
            piece = (d.page_content or "")[:700].replace("\n", " ").strip()
            meta = getattr(d, "metadata", {}) or {}
            tag = meta.get("file_name", "unknown")
            ctx_parts.append(f"[{idx}] Источник({tag}): {piece}")

        if ctx_parts:
            context_block = "\n\n".join(ctx_parts)
            messages.append({
                "role": "system",
                "content": (
                    "КОНТЕКСТ ИЗ ДОКУМЕНТОВ (каждый фрагмент имеет номер [n], ссылайся на них в ответе):\n"
                    f"{context_block}"
                )
            })
        elif strict_rag:
            # Нет контекста — заранее предупредим модель в строгом режиме
            messages.append({
                "role": "system",
                "content": (
                    "Внимание: контекст пуст. В строгом режиме отвечать нельзя. "
                    "Сообщи, что данных недостаточно."
                )
            })

    # Текущее сообщение пользователя
    messages.append({"role": "user", "content": message})

    # Вызов OpenAI Chat Completions
    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=float(temperature),
            max_tokens=int(max_tokens)
        )
        answer = (resp.choices[0].message.content or "").strip()
    except Exception as e:
        return f"❌ Ошибка обращения к OpenAI: {e}", "<em>Нет источников.</em>"

    # Готовим HTML со списком источников (для аккордеона)
    sources_html = "<em>Нет источников.</em>"
    if show_sources and ctx_indexed_docs:
        sources_only = [d for _, d in ctx_indexed_docs]
        sources_html = format_sources_html(sources_only)
        if search_ms is not None:
            sources_html += f'<p style="margin-top:6px;"><small>Поиск занял: {search_ms} мс · Документов: {len(retrieved_docs)}</small></p>'

    # Возвращаем ответ + HTML-источники (рендерятся в аккордеоне)
    return answer, sources_html

# ---------------- UI ----------------

with gr.Blocks(title="RAG Chat (OpenAI 3.5)") as demo:
    gr.Markdown(
        "# 🔎 RAG Chat (OpenAI 3.5)\n"
        "WebUI для работы с готовой RAG-базой и моделью OpenAI 3.5.\n\n"
        f"**Статус базы:** {RAG_STATUS}"
    )

    with gr.Row():
        use_rag = gr.Checkbox(value=True, label="Использовать RAG (поиск по базе)")
        strict_rag = gr.Checkbox(value=True, label="Строгий RAG (не отвечать без контекста)")
        show_sources = gr.Checkbox(value=True, label="Показывать источники")

    with gr.Row():
        # Поисковые опции — работают если поддерживаются твоим smart_rag
        use_hybrid = gr.Checkbox(value=True, label="Гибридный поиск (Vector+BM25, если доступен)")
        use_cache = gr.Checkbox(value=True, label="Кэшировать результаты (если доступно)")
        use_reranking = gr.Checkbox(value=True, label="Переранжирование GPT (если доступно)")

    with gr.Row():
        k = gr.Slider(5, 50, value=20, step=1, label="Первичный поиск k")
        rerank_top_k = gr.Slider(1, 20, value=5, step=1, label="Top-k после переранжирования")
        history_limit = gr.Slider(0, 12, value=6, step=1, label="Сколько пар истории учитывать")

    with gr.Row():
        model_name = gr.Dropdown(
            choices=[
                "gpt-3.5-turbo",
                "gpt-3.5-turbo-0125",
                "gpt-4o-mini"
            ],
            value=DEFAULT_MODEL,
            label="Модель OpenAI"
        )
        temperature = gr.Slider(0.0, 1.0, value=0.2, step=0.05, label="Температура")
        max_tokens = gr.Slider(256, 2048, value=800, step=64, label="Max tokens ответа")

    gr.Markdown(
        "> ⚠️ Если видишь предупреждение об устаревании Chroma в консоли — "
        "обнови пакет до `langchain-chroma` и в **smart_rag.py** замени:\n"
        "`from langchain_community.vectorstores import Chroma` ➜ `from langchain_chroma import Chroma`"
    )

    # Основной чат
    # Дополнительно создаём аккордеон для скрытых ссылок (источников)
    with gr.Accordion("➕ Источники", open=False):
        sources_md = gr.Markdown("<em>Источники появятся здесь после первого ответа.</em>")

    chat = gr.ChatInterface(
        fn=chat_fn,
        additional_inputs=[
            use_rag, show_sources, use_hybrid, use_cache, use_reranking,
            k, rerank_top_k, model_name, temperature, max_tokens, strict_rag, history_limit
        ],
        additional_outputs=[sources_md],  # <-- сюда вернём HTML-источники
        textbox=gr.Textbox(placeholder="Задай вопрос…", lines=3),
        title="RAG Chat",
        description="Слева включи/выключи RAG, гибридный поиск/кэш и подстрой параметры при желании."
        # без retry_btn / undo_btn / clear_btn — для совместимости с разными версиями Gradio
    )

    gr.Markdown(
        "💡 Подсказки:\n"
        "- Источники скрыты в аккордеоне «➕ Источники» и открываются кликом.\n"
        "- Ссылки открываются в новой вкладке. Для локальных файлов `file://` это может блокировать браузер — "
        "в таком случае скопируй путь вручную или добавь в метадату `source_url` (HTTP/HTTPS).\n"
        "- Если источники пустые — проверь, что база действительно создана и доступна в `./rag_system`."
    )

if __name__ == "__main__":
    # Запуск. Порт можно поменять через env: GRADIO_SERVER_PORT
    demo.launch(server_name="0.0.0.0", share=False)
