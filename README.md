# Прогноз месячных продаж 1 656 товаров

Решение для [соревнования ТюмГУ на Kaggle](https://www.kaggle.com/competitions/utmn-sku-sales-forecast-2026). Для каждого товара нужно спрогнозировать продажи в декабре 2021 года и в январе и феврале 2022 года.

**Итоговый файл [submission.csv](submission.csv) содержит прогноз Winter.** На Kaggle эта посылка называлась `submission_winter.csv` и получила WAPE **0,33097** на публичной части. Первоначальная отправка с именем `submission.csv` получила 0,34268 и в репозитории обозначена как `blend`.

## Воспроизведение на CPU

Используйте Python 3.14. Все команды выполняются из корня репозитория. Создайте папку `data` и положите в неё исходные файлы курса без изменения порядка строк и столбцов.

```text
data/
    train.csv
    test.csv
    sample_submission.csv
    evaluate_sku.py
```

Скрипт курса нужен только для независимой проверки. Данные и ключи доступа в репозиторий не входят.

### Linux

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python forecast.py
```

### Windows PowerShell

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe forecast.py
```

Для последующих команд в Windows можно заменить `python` на `.\.venv\Scripts\python.exe`.

## Результаты запуска

- `python forecast.py` обучает модели с нуля и создаёт основной `submission.csv` и дополнительный `submission_ensemble.csv`. Скрипт проверяет уникальность и порядок 4 968 идентификаторов, отсутствие пропусков и отрицательных прогнозов. Значения записываются с четырьмя знаками после запятой.
- `python forecast.py --validate` дополнительно рассчитывает [scores.csv](scores.csv) по четырём периодам и сохраняет `validation.csv` за сентябрь, октябрь и ноябрь 2021 года.
- `python forecast.py --demo` проверяет только осень. Результаты записываются отдельно в `demo.csv` и `demo_validation.csv`. Файл для Kaggle остаётся без изменений.

Проверка последнего периода скриптом курса после запуска с `--validate`:

```bash
python data/evaluate_sku.py --train data/train.csv --submission validation.csv --cutoff 2021-08
```

Ожидаемые значения для Winter при округлении составляют 0,2172 по WAPE и 0,6594 по медиане MASE. Доля товаров с MASE ниже единицы равна 73,4%.

При исходных весах на Windows SHA-256 итогового CSV совпал с файлом отправки Winter до загрузки в Git. Переносы строк могут меняться при получении файлов из Git. Для проверки на другой платформе сравнивайте по идентификаторам и числовым значениям. Для повторяемости заданы random_state 42, 21 и 123. После установки зависимостей доступ в интернет не требуется.

[Отчёт](REPORT.md) описывает выбор модели, ограничения и результаты. [Публичные оценки](kaggle_scores.csv) внесены по истории четырёх отправок вручную. Модель не читает их при обучении.

## Проверка совпадения с версией из Git

После клонирования сохраните копию итоговой посылки перед запуском. Команды для Linux:

```bash
cp submission.csv /tmp/winter-reference.csv
python forecast.py
python verify.py /tmp/winter-reference.csv submission.csv
```

Проверка сопоставляет все 4 968 идентификаторов и прогнозы с точностью записи CSV. Время расчёта зависит от процессора. На Windows обычный запуск после установки библиотек занял около 11 секунд.
