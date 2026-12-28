# AnecdoteFinder 2.0

Telegram-бот ищет анекдоты по смыслу и собирает персональную ленту по лайкам и дизлайкам. FAISS отбирает кандидатов по профилю и интересам пользователя, опциональный ранжировщик LightGBM LambdaRank уточняет порядок, а MMR уменьшает повторы похожих шуток.

## Запуск API

Запустите Docker Compose из корня проекта в PowerShell.

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
docker compose up -d --build app
```

[Проверка API](http://localhost:8000/health) · [Swagger UI](http://localhost:8000/docs)

Для поиска и рекомендаций нужны каталог и индекс FAISS.
