# IDS na ESP32 z użyciem TinyML
Kod do pracy inżynierskiej „Wykrywanie zagrożeń sieciowych w węzłach brzegowych IoT z wykorzystaniem metod lekkiego uczenia maszynowego” (AGH, Wydział Informatyki, Elektroniki i Telekomunikacji, kierunek Cyberbezpieczeństwo, 2027).

System klasyfikuje ruch sieciowy bezpośrednio na mikrokontrolerze ESP32. Ruch jest dzielony na okna po 32 pakiety (z krokiem 16). Z nagłówków IP, TCP i UDP liczonych jest 10 cech każdego pakietu, a z nich 20 statystyk okna. Skwantyzowana sieć MLP (int8, TensorFlow Lite for Microcontrollers) rozpoznaje 15 klas ze zbioru Edge-IIoTset: ruch prawidłowy i 14 rodzajów ataków. Zawartość pakietów nie jest analizowana.

## Zawartość
| Ścieżka | Opis |
|---|---|
| `python/01_pcap_preprocessing.py` | odczyt plików PCAP, okna, cechy, balansowanie klas, podział 80/20, skalowanie |
| `python/02_train_mlp.py` | uczenie MLP |
| `python/03_train_1dcnn.py` | uczenie 1D CNN |
| `python/04_train_catboost.py` | CatBoost w wariantach tiny, medium i large |
| `python/04b_shuffle_test.py` | test pomieszania kolejności pakietów w oknach |
| `python/05_quantization_pruning.py` | kwantyzacja (float16, int8 dynamic, int8 full) i przycinanie wag |
| `python/06_memory_analysis.py` | szacowanie zajętości RAM i flash na tle limitu 350 KB |
| `python/07_optuna_mlp.py`, `python/08_optuna_cnn.py` | strojenie dwukryterialne w Optunie (F1-macro i rozmiar modelu) |
| `python/export_to_esp32.py` | eksport modelu int8 i parametrów skalera do plików `.h` |
| `python/toniot/` | etap wstępny na zbiorze ToN_IoT |
| `esp32/IDS_ESP32_FINAL/` | program na ESP32: inferencja, serwer TCP, pomiar mocy (INA219) |
| `pomiary/pomiar_logger.py` | zapis danych z portu szeregowego do CSV, sterowanie testami, wysyłanie okien przez TCP |
| `pomiary/analiza_energii.py` | wyznaczanie energii metodą różnicową, tabele i wykresy |

## Wymagania
- Python 3.10, zależności: `pip install -r requirements.txt`
- ESP32-WROOM-32 DevKit, moduł INA219, czujnik AM2320 (schemat połączeń w pracy, rozdz. 3)

## Dane
Zbiór Edge-IIoTset (pliki PCAP) trzeba pobrać ze strony autorów zbioru i rozpakować do katalogu `data/`. Nie ma go w repozytorium.

## Uruchomienie
Skrypty uruchamia się z głównego katalogu repozytorium, w kolejności z pracy:

```
python python/01_pcap_preprocessing.py
python python/02_train_mlp.py
python python/03_train_1dcnn.py
python python/04_train_catboost.py
python python/04b_shuffle_test.py
python python/07_optuna_mlp.py
python python/08_optuna_cnn.py
python python/05_quantization_pruning.py
python python/06_memory_analysis.py
python python/export_to_esp32.py
```
