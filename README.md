   # OTUS
1. Конфигурация компьютера:
   Процессор (CPU): AMD Ryzen 7 5700G
   Материнская плата: MSI MPG B550 GAMING PLUS
   Видеокарта (GPU): NVIDIA GeForce RTX 3090 24GB
   Оперативная память (RAM): 64 GB DDR4
   Накопитель: 1 TB NVMe SSD
   Система: Wibdows11

2. Установлены приложения:
   Ollama (с моделями qwen2.5:7b-instruct, qwen3:8b, bge-m3:latest, qwen3:4b, medgemma2:26b, mxbai-embed-large:latest, dengcao/Qwen3-Reranker-4B:Q8_0, gemma4:26b)
   Docker
   Dify (в Docker)

3. В Dify настроен чатфлоу "Phlebo Assistant 1.0"
   <img width="1920" height="1032" alt="image" src="https://github.com/user-attachments/assets/86657520-6d47-46de-a1b7-1dfd635ca1af" />
   Настройки параметров
   <img width="1920" height="1032" alt="image" src="https://github.com/user-attachments/assets/8534a07f-b3d8-427a-8266-07c655c66030" />

4. Произведена настройка моделей реранкинга  через сервер Infinity (запущен в контейнере Docker). Infinity интегрирован в Dify через API и скрипт  rerank_proxy.py, который создает легкий прокси-сервер
   <img width="1920" height="1032" alt="image" src="https://github.com/user-attachments/assets/2f50e5d9-2fbd-40fa-9077-c3fae8523d01" />

5. Произведено сравнение результатов работы без реранкинга и с реранкингом.
   Для оценки работы реранкинга в контейнере Docker настроен Deepeval - инструмент с открытым исходным кодом для оценки и тестирования качества работы больших языковых моделей. интегрирован в Dify через API и скрипт evaluate_hit_testing_llm.py.

   В качестве модели-судьи использована Gemma 3:4В, т.к. oдна из caмыx сильныx мοделeй в своём весοвoм классе (4 миллиapдa пapaмeтpoв),‭ имеет высοкоe качество рассуждений.︃
   Оценка проводилась на golden set gold_standard_40.txt, использовался скрипт evaluate_hit_testing_llm.py.

   Результаты:
   До реранкинга (results_before.json): recall_at_k: 0.975, mrr: 0.9375, ndcg_at_k: 0.9520069802712954, faithfulness: 0.8016369047619047

   После реранкинга (results_after.json): recall_at_k: 1.0, mrr: 0.9708333333333334, ndcg_at_k: 0.957522090731451,  faithfulness: 0.8079464285714287

   Оценка результатов:
   1. Полнота поиска (Recall) — выросла с 97.5% до 100%. Он означает, что система перестала пропускать нужные факты. Если ответ есть в базе знаний, система теперь гарантированно его находит.
   2. Точность сортировки (MRR) — выросла с 93.7% до 97.1%. Этот показатель отражает, насколько быстро система находит правильный ответ. Рост означает, что самый важный абзац с клинической рекомендацией теперь оказывается на первом месте, а не прячется где-то в конце списка. 
   3. Общее качество ранжирования (NDCG) — выросло с 95.2% до 95.7%. Вся подборка цитат, которую получает модель, стала более логичной и последовательной.
   4. Достоверность и опора на факты (Faithfulness) — выросла с 80.1% до 80.8%.
То есть, модель стала чаще отвечать строго по предоставленному тексту, меньше фантазировать и додумывать то, чего нет в рекомендациях.

7. Настройка работы агента "Phlebo Expert Agent", который анализирует выписные эпикризы пациентов с венозной патологией строго по клиническим рекомендациям из базы знаний "Флебология", вызывает инструменты через Code Interpreter:
   - calculate_ceap — расчёт классификации CEAP
   - check_anticoagulant — проверка антикоагулянтной терапии
   - calculate_wells_score — шкала Уэллса для ТГВ
   - calculate_villalta — шкала Villalta для посттромботического синдрома (ПТС)
   - check_compression_class — проверка класса компрессионного трикотажа
   - calculate_bleeding_risk — шкала HAS-BLED (риск кровотечений)
   - calculate_caprini_score — шкала Каприни (риск ВТЭ у хирургических пациентов)
   - calculate_padua_score — шкала Padua (риск ВТЭ у терапевтических пациентов)
   - alculate_improve_vte — шкала IMPROVE VTE (риск ВТЭ для продлённой профилактики после выписки)

Все описанные инструменты вызываются из промпта. В результате агент выдает структуированный JSON-файл, который может быть обработан в дальнейшем.
<img width="1920" height="1032" alt="image" src="https://github.com/user-attachments/assets/7fbb9d6e-e5a3-4ab2-a121-f4d538d89c11" />

8. Дообучение модели методом QLoRA.
 1. Установка Usloth в контейнере Docker
 2. Выбрана модель для обучения qwen2.5:7b-instruct ввиду ограничения памяти VRAM (24 ГБ)
 3. Для обучения использовался DataSet DataSet_QLoRA.txt (синтетический).
 4. Скрипт build_dataset.py создал валидный датасет для обучения модели.
 5. С помощью скрипта train.py произведено дообучение модели:
    <img width="1920" height="1032" alt="image" src="https://github.com/user-attachments/assets/3e58a0ed-388c-4215-a808-1696cbb925fc" />

 6. С помощью скрипта export_gguf.py выполнен экспорт адаптера в GGUF:
    <img width="1920" height="1032" alt="image" src="https://github.com/user-attachments/assets/0e9cc801-1cfd-40d7-b002-24b51787d0a4" />
 7. Выполнен импорт файла qwen25-phleb-Q4_K_M.gguf в Ollama через Modelfile
 8. Оценка адаптера проводилась с помощью скрипта eval_final.py 
 
