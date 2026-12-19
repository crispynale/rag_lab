# Руководство по слиянию ветки `thesis/rag-integration` в AVARA (`Avara_Widget`)

**Worktree:** `D:\Univesrity based\Self_Study\Programming\Antigravity\Avara_Widget-thesis-rag`  
**Ветка:** `thesis/rag-integration` (отведена от `main` `47a6f50`). Основная папка `Avara_Widget` и `Codex\Avara_Widget` не изменялись.

---

## 1. Что изменено в ветке `thesis/rag-integration`

| Файл | Суть изменений |
|---|---|
| `backend/thesis_rag_client.py` *(новый)* | Асинхронный HTTP-клиент (`aiohttp`) к сервису `rag_lab` (`127.0.0.1:8090`): `/health`, `/ask`, форматирование `spoken_text` (≤180 симв., без markdown/`[C1]`) + бейджи `【doc:<doc_id>】` (совместимы с `renderBubbleContent` и `strip_markdown_links_for_tts`). |
| `backend/app_logic.py` | Добавлена ветка `rag_provider == "thesis"` в `AppLogic.ask_query(...)` с передачей `thesis_rag_url`, `thesis_rag_mode`, `thesis_user_role`, `thesis_voice_mode`. |
| `backend/server.py` | 1) Передача настроек `thesis*` в `app_logic.ask_query`; 2) Прокси `GET /api/thesis-rag/health`; 3) **Безопасность:** `GET /api/settings` больше не отдаёт сырые API-ключи (только флаги `has_*Key`), `POST /api/settings` сохраняет существующие секреты; CORS ограничен локальными origins + `chrome-extension://`; привязка по умолчанию изменена с `0.0.0.0` на `127.0.0.1` (`HOST` env). TTS/Edge-TTS и аватар не тронуты. |
| `src/components/Settings.jsx` | В селект «Провайдер RAG» добавлена опция `thesis` («Корпоративный RAG (rag_lab Thesis)») + поля URL, режима (`hybrid`/`local`/`cloud`), роли RBAC и тумблер голосового режима киоска. |
| `backend/tests/test_thesis_rag_integration.py` *(новый)* | Автотесты форматирования под Edge-TTS, бейджей, отказа и стриминга `AppLogic.ask_query(rag_provider="thesis")`. |

---

## 2. Проверка перед слиянием
1. Запустить сервис `rag_lab`:
   ```powershell
   D:\Univesrity based\Self_Study\Programming\Antigravity\rag_lab\scripts\start_service.ps1
   ```
2. Запустить backend AVARA из worktree (`http://127.0.0.1:8080`), выбрать в настройках «База знаний → Провайдер RAG → Корпоративный RAG (rag_lab Thesis)».
3. Проверить:
   - `GET http://127.0.0.1:8080/api/thesis-rag/health` → `{"status": "ok", ...}`
   - `GET http://127.0.0.1:8080/api/settings` → `openaiKey == ""` (ключи не отдаются!)
   - Сборка расширения: `npm run build:extension` → `dist-extension/` без ошибок.

---

## 3. Как смержить и как откатить
```powershell
# Слияние (после ручной проверки в worktree):
git -C "D:\Univesrity based\Self_Study\Programming\Antigravity\Avara_Widget" merge --no-ff thesis/rag-integration

# Удаление временного worktree после слияния:
git -C "D:\Univesrity based\Self_Study\Programming\Antigravity\Avara_Widget" worktree remove "D:\Univesrity based\Self_Study\Programming\Antigravity\Avara_Widget-thesis-rag"

# Мгновенный откат (без git revert):
# Переключить в UI «Провайдер RAG» с "thesis" обратно на "openai" или "none".
# Полный откат в git:
git -C "D:\Univesrity based\Self_Study\Programming\Antigravity\Avara_Widget" revert -m 1 HEAD
```

**Риски:** если пользователь обновит настройки в UI, не вводя заново OpenAI-ключ, сервер автоматически сохраняет прежний ключ из `config.json`/`.env` (проверено в `save_settings`). Для промышленной эксплуатации роль `thesisUserRole` должна извлекаться из серверного JWT/SSO, а не из клиентского объекта `settings`.
