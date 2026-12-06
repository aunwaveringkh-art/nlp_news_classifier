# Классификация голосовых новостей по темам

Telegram-бот принимает новость на русском языке и отправляет аудио на сервер. FFmpeg преобразует запись в моно, Vosk распознаёт речь, а классификатор определяет одну из 11 тем. В ответе бот показывает тему, её числовой код и расшифровку.

## Исследование

В ноутбуке сравниваются модели на признаках TF-IDF, двунаправленная LSTM и RuBERT. Для каждой модели приведены метрики и матрица ошибок. На сервере используется линейная SVM с дополнительным классификатором для тем «Общество», «Политика» и «Конфликты».

В режиме `report` можно выполнить все ячейки и посмотреть результаты. Режим `train` повторяет обучение на корпусе новостей. Для обучения нейросетей в Colab желательно выбрать GPU. Режим `evaluate` пересчитывает метрики по сохранённым весам, включая дообученную модель в `results/bert_model/`, которую создаёт режим `train`.

[Открыть ноутбук в Colab](https://colab.research.google.com/github/aunwaveringkh-art/nlp_news_classifier/blob/newsbot-final/NewsClassifier-Colab.ipynb) · [Корпус новостей](https://huggingface.co/datasets/data-silence/rus_news_classifier) · [Результаты экспериментов](evaluation/)

## Локальная проверка

Нужны Python 3.11 или 3.12 и FFmpeg в PATH. Команды выполняются из корня проекта. На Windows запустите в PowerShell:

```powershell
.\test-windows.cmd
.\.venv\Scripts\python.exe -m demo.check_audio
```

В Linux и macOS выполните `bash test-linux-macos.sh`, затем `.venv/bin/python -m demo.check_audio`.

Первая команда проверяет обработку сообщения через локальный HTTP-сервер с имитацией Telegram API. Вторая прогоняет три аудиозаписи. В контрольном прогоне все три темы определены верно, при распознавании речи получены две ошибки на 45 слов (WER 4,44 %).

| Запись | Тема | Код |
| --- | --- | ---: |
| `demo/sport.ogg` | Спорт | 9 |
| `demo/economy.ogg` | Экономика | 3 |
| `demo/culture.ogg` | Культура | 2 |

[Видео локальной проверки](demo/NewsBot-demo.mp4)

## Запуск бота

После локальной проверки запустите сервер в первом окне PowerShell:

```powershell
.\.venv\Scripts\python.exe -m uvicorn final.server:app --host 127.0.0.1 --port 8000
```

Во втором окне из той же папки введите токен своего бота, полученный в [BotFather](https://t.me/BotFather), и запустите обработчик сообщений.

```powershell
$secret = Read-Host 'Введите токен бота' -AsSecureString
$env:TELEGRAM_BOT_TOKEN = [System.Net.NetworkCredential]::new('', $secret).Password
.\.venv\Scripts\python.exe -m final.bot
```

Отправьте боту голосовое сообщение или аудиофайл. Для записи `demo/sport.ogg` ожидается ответ «Тема: Спорт · код 9» с текстом новости.
