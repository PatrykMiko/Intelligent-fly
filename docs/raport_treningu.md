# Raport: trening `rate_best` z early stoppingiem i powtarzalność (5 ziaren)

> Raport historyczny z brancha `raport-treningu-early-stopping`, scalony 3 grudnia 2026.
> Poniższe wyniki i liczba testów opisują ówczesny kod oraz protokół, nie nowy trening connectomu.
> Po scaleniu early stopping zachowuje obecne checkpointy i dokładne wznowienie.
> Domyślnie `at_best` zawiera tylko walidację; `train.evaluate_tests=true` dodaje ocenę testów
> dopiero po treningu. Nowe biegi domyślnie używają `independent_v2`, więc nie są dokładnym
> odtworzeniem historycznego protokołu. Early stopping i `validation_gate` stosujemy osobno.

Data przebiegów: 2026-11. Wszystkie liczby pochodzą z `runs/rate_best_es/seed{0..4}/results.json` i `metrics.csv`
(punkt `at_best` = checkpoint `best.pt`). Niczego nie uzupełniano z pamięci.

## 1. Streszczenie

- Model **Rate z weight decay 0,05** (`rate_best`, 24 391 parametrów) trenowany z **early stoppingiem po val loss**
  osiąga w najlepszym punkcie **test_pairs = 0,883 ± 0,072** (5 ziaren; min 0,783, max 0,959).
- **Powtarzalność jest umiarkowana.** Dwa ziarna dochodzą do ok. 0,95 (seed 0: 0,959; seed 1: 0,948), trzy zatrzymują się
  na 0,78–0,86. Rozrzut wynika głównie z **niestabilnego treningu** (skoki straty), nie z różnic w danych.
- **Wynik z ostatniego kroku jest mylący.** Seed 0 po zdobyciu 0,959 załamał się do **0,012** (strata ≈ ln 2); bez zapisu
  najlepszego punktu ten przebieg wyglądałby jak porażka. Raportujemy więc `at_best`, nie `final`.
- **`test_x` ≈ 0,03 (poziom losowy)** we wszystkich ziarnach. To oczekiwane przy kodowaniu `onehot_signed`
  (model nie widział wyłączonych wartości X), nie błąd treningu.
- Dla porównania w tym samym repo przy tej samej liczbie parametrów (`docs/wyniki_auto.md`, ostatni krok): GRU 0,978,
  Elman 0,998, transformer 0,996. Rate jest wyraźnie słabszy i mniej stabilny.

## 2. Co zmieniono w kodzie

- `train/train.py`: opt-in **early stopping** (`train.early_stopping`). Zapisuje `best.pt` przy poprawie monitorowanej
  wielkości o więcej niż `min_delta`, kończy po `patience` ewaluacjach bez poprawy, a w `results.json` dodaje
  `steps_max`, `early_stopped`, `monitor`, `best_step`, `at_best` (metryki wszystkich podziałów w najlepszym punkcie).
  Bez tej opcji zachowanie jest takie jak wcześniej.
- `experiments/configs/rate_best_es.yaml`: `rate_best` + `steps: 30000` + `early_stopping: {patience: 20, min_delta: 0.001, monitor: val_loss}`.
  Przy `eval_every: 100` oznacza to stop po 2000 krokach bez poprawy.
- `tests/test_early_stopping.py`: 3 testy (stop przy braku poprawy, wyłączone = pełny bieg, nieznany monitor = `ValueError`).
  Cały zestaw: 51 testów przechodzi.

## 3. Konfiguracja

| element | wartość |
|---|---|
| model | Rate na zamrożonym losowym grafie warstwowym, `inner_steps: 8`, `tanh`, `init_gain: 8`, `reset_each_step: true` |
| parametry | 24 391 |
| zadanie | add/subtract mod 64 na 6 nogach, `onehot_signed`, `legs_mode: teacher`, `seq_len: 16` |
| podział danych | `split_seed: 0` (taki sam we wszystkich ziarnach); wyłączone X: 6 wartości, wyłączone stany: 6 |
| optymalizacja | AdamW, lr 0,003 (stała), weight decay 0,05 na wszystkie parametry, batch 64, clip 1,0 |
| ewaluacja | co 100 kroków; val 3619 kroków, test_pairs 3661, test_x 3721, test_states 621 |
| zatrzymanie | `val_loss`, patience 20 ewaluacji, `min_delta` 0,001, limit 30 000 kroków |
| sprzęt | NVIDIA GeForce RTX 2070 SUPER (8 GB), jedna karta |
| co różni ziarna | inicjalizacja wag i kolejność batchy; **graf (`graph.seed: 0`) i podział danych są stałe** |

## 4. Wyniki w najlepszym punkcie (`at_best`)

| seed | zatrzymany (krok) | najlepszy krok | val loss | val | test_pairs | test_states | test_x |
|---|---|---|---|---|---|---|---|
| 0 | 25 500 | 23 500 | 0,0123 | 0,979 | **0,959** | 0,958 | 0,031 |
| 1 | 18 000 | 16 000 | 0,0216 | 0,951 | **0,948** | 0,948 | 0,001 |
| 2 | 6 200 | 4 200 | 0,1017 | 0,816 | **0,783** | 0,767 | 0,035 |
| 3 | 14 500 | 12 500 | 0,0734 | 0,857 | **0,863** | 0,892 | 0,021 |
| 4 | 10 500 | 8 500 | 0,0865 | 0,869 | **0,864** | 0,850 | 0,045 |

Wszystkie 5 przebiegów zakończyło się przez early stopping (nikt nie dotarł do 30 000 kroków).

| metryka | średnia | sd | min | max |
|---|---|---|---|---|
| val exact | 0,895 | 0,068 | 0,816 | 0,979 |
| test_pairs | 0,883 | 0,072 | 0,783 | 0,959 |
| test_states | 0,883 | 0,079 | 0,767 | 0,958 |
| test_x | 0,027 | 0,017 | 0,001 | 0,045 |
| val loss | 0,059 | 0,040 | 0,012 | 0,102 |

(sd = odchylenie próbkowe, n = 5.)

**Dokładność per bit (test_pairs, najlepszy punkt, średnia ± sd po ziarnach):**
bit 0: 0,999 ± 0,002 · bit 1: 0,998 ± 0,004 · bit 2: 0,981 ± 0,039 · bit 3: 0,988 ± 0,009 ·
bit 4: 0,960 ± 0,049 · bit 5: 0,943 ± 0,032. Błędy koncentrują się w wyższych bitach (4, 5) i tam też rozrzut między ziarnami jest największy.

## 5. Wartość z ostatniego kroku vs najlepszy punkt

| seed | test_pairs, ostatni krok | test_pairs, najlepszy punkt |
|---|---|---|
| 0 | **0,012** (załamanie) | 0,959 |
| 1 | 0,777 | 0,948 |
| 2 | 0,810 | 0,783 |
| 3 | 0,840 | 0,863 |
| 4 | 0,883 | 0,864 |

Ostatni krok to krok, w którym zadziałał warunek stopu, czyli 2000 kroków po najlepszym punkcie, często już po skoku straty.
Seed 0 spadł do poziomu losowego (val loss 0,697 ≈ ln 2), seed 1 do 0,777. Dlatego `at_best`/`best.pt` jest właściwą
miarą, a `scripts/summarize_runs.py` (liczy `final`) zaniża wynik. Seed 2 ma w ostatnim kroku trochę wyższy test_pairs
niż w najlepszym punkcie (0,810 vs 0,783). Punkt wybiera val loss, a val loss nie musi pokrywać się z exact na teście.

## 6. Dynamika treningu

- **Skoki straty są normą.** Liczba ewaluacji, w których val loss wzrósł ponad 2× i ponad 0,2 względem poprzedniej:
  seed 0: 7, seed 1: 5, seed 2: 2, seed 3: 4, seed 4: 5. Część wraca w następnej ewaluacji, część nie
  (seed 0 i 1 kończą tuż przy 0,697 lub 0,122).
- **Tempo uczenia różni się między ziarnami.** Val exact w krokach 1000 / 3000 / 5000:
  seed 0: 0,023 / 0,336 / 0,737 · seed 1: 0,065 / 0,370 / 0,882 · seed 2: 0,024 / 0,731 / 0,803 ·
  seed 3: 0,046 / 0,099 / 0,155 · seed 4: 0,014 / 0,624 / 0,795.
  Seed 3 miał długie plateau (0,155 w kroku 5000) i potem doszedł do 0,857.
- **Luka uogólnienia.** Mediana straty treningowej w 500 krokach przed najlepszym punktem vs val loss:
  seed 0: 0,0019 vs 0,0123 · seed 1: 0,0014 vs 0,0216 · seed 2: 0,0161 vs 0,1017 · seed 3: 0,0388 vs 0,0734 ·
  seed 4: 0,0075 vs 0,0865. Val loss jest zawsze wyższy od treningowego, od ok. 2× do ponad 10×, więc jest tu nadmierne dopasowanie
  do danych treningowych. Z samych krzywych nie widać jednak powolnego, gładkiego przeuczenia (val loss rośnie wolno po minimum). Zatrzymanie wyzwalały głównie plateau i skoki.
- **Poprawa względem poprzedniej serii.** Przed zmianą (E28, 6000 kroków, ostatni krok) test_pairs wynosił 0,627 ± 0,294.
  Teraz 0,883 ± 0,072. Zmieniły się naraz dwie rzeczy: dłuższy trening i wybór najlepszego punktu,
  więc nie rozdzielamy, która z nich daje ile.

## 7. Powtarzalność: wnioski i zastrzeżenia

1. **Co powtarzalne:** bity 0–1 (≈ 0,999), `test_x` na poziomie losowym, to, że każdy przebieg przekracza 0,78 na `test_pairs`.
2. **Co niepowtarzalne:** poziom, do którego model dochodzi (0,78–0,96), oraz czas do plateau i moment skoków.
   Przy n = 5 sd = 0,072 jest oszacowane z małej próby, więc przedziały ufności są szerokie.
3. **Reguła stopu miesza się z wynikiem.** Seed 2 zatrzymał się najwcześniej (krok 6200, najlepszy 4200) i ma najniższy wynik.
   Seed 1 po wcześniejszych skokach doszedł do 0,95. Nie wiemy, czy seed 2 przy większej cierpliwości (np. 50 ewaluacji)
   dobiłby do 0,9+. Tego **nie sprawdzono**; wymagałoby osobnego przebiegu z inną nazwą.
4. **Powtarzalność dotyczy tylko inicjalizacji i kolejności batchy.** Graf (`graph.seed: 0`) i podział danych (`split_seed: 0`)
   były stałe. Rozrzut przy innym grafie lub innym podziale jest nieznany.
5. **Wybór punktu po val loss.** `min_delta` 0,001 sprawia, że `best.pt` bywa o kilka setek kroków wcześniejszy od absolutnego
   minimum val loss (np. seed 3: zapisany 12 500, minimum 13 000 różni się o mniej niż 0,001).
6. **Czasy zegarowe są niewiarygodne.** `seconds` w wynikach: 68, 102, 36, 1030 i 985 min dla ziaren 0–4.
   Seedy 3 i 4 (ok. 17 h) trwały nieproporcjonalnie długo przy podobnej liczbie kroków. Przyczyny nie ustalono
   (możliwe, że komputer był wstrzymany lub GPU współdzielone), więc ich nie porównujemy.

## 8. Jak odtworzyć

```bash
bash experiments/run_seeds.sh rate_best_es          # ziarna 0..4 po kolei
# albo jedno ziarno:
python -m train.train --config experiments/configs/rate_best_es.yaml --set seed=0
python -m pytest tests/test_early_stopping.py
```

Wyniki trafiają do `runs/rate_best_es/seed<N>/` (`best.pt`, `last.pt`, `metrics.csv`, `results.json`, `config.yaml`). Katalog `runs/`
jest w `.gitignore`, więc checkpointy nie są w repo. Do raportu bierz `at_best` z `results.json`.

## 9. Zastrzeżenia

- Liczby z jednej serii 5 ziaren, bez powtórzeń z innym grafem.
- `test_pairs`, `test_states` i `val` pochodzą z tego samego rozkładu treningowego, więc pokazują uogólnienie na niewidziane przykłady,
  nie na nowe wartości X (to mierzy `test_x`, a tam model jest na poziomie losowym).
- Poprawę względem E28 przypisujemy łącznie dłuższemu treningowi i najlepszemu punktowi, bez rozdzielenia efektów.
