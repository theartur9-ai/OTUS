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
4. Произведена настройка моделей реранкинга  через сервер Infinity (запущен в контейнере Docker). Infinity интегрирован в Difyрез скрипт  rerank_proxy.py, который создает легкий прокси-сервер
   <img width="1920" height="1032" alt="image" src="https://github.com/user-attachments/assets/2f50e5d9-2fbd-40fa-9077-c3fae8523d01" />
5. Произведено сравнение результатов работы без реранкинга и с реранкингом.
   Для оценки работы реранкинга в контейнере Docker настроен Deepeval - инструмент с открытым исходным кодом для оценки и тестирования качества работы больших языковых моделей.
   В качестве модели-судьи использована Gemma 3:4В, т.к. oдна из caмыx сильныx мοделeй в своём весοвoм классе (4 миллиapдa пapaмeтpoв),‭ имеет высοкоe качество рассуждений.︃
   Оценка проводилась на golden set gold_standard_40.txt, использовался скрипт evaluate_hit_testing_llm.py.
   Результаты:
   До реранкинга (results_before.json): recall_at_k: 0.975, mrr: 0.9375, ndcg_at_k: 0.9520069802712954, faithfulness: 0.8016369047619047
   После реранкинга (results_after.json): recall_at_k: 1.0, mrr: 0.9708333333333334, ndcg_at_k: 0.957522090731451,  faithfulness: 0.8079464285714287
 

