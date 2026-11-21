# Mucha, która liczy

Model w Pythonie/PyTorch uczący się dodawania i odejmowania modulo 64. Instrukcja jest kodowana
na ekranie 8×8, a stan liczby na sześciu bitach przypisanych do nóg. Główny model Rate działa
na stałym grafie połączeń; uczymy wejścia, odczyt i dynamikę neuronów, nie indywidualne synapsy.
To model obliczeniowy z interfejsem arytmetycznym, nie dowód zdolności liczenia przez rzeczywistą muchę.

## Aktualny stan — 21 listopada 2026

**Krótka diagnostyka całego connectomu została zaliczona. Plan po prezentacji zaczyna się od przygotowania
pierwszego długiego treningu na różnorodnych danych.**

| Etap | Wynik | Znaczenie |
|---|---|---|
| Graf losowy, `final_confirmation` | 15/15 treningów; test nowych par średnio 97,0–98,3% | Potwierdzona procedura startowa |
| Pełny MaleCNS v1.0 | 166 700 sklasyfikowanych neuronów, 25 582 938 krawędzi | Import i obliczenia na całym zadeklarowanym grafie |
| Pilotaż, 200 aktualizacji | val exact 1,6655%, BCE 0,692623 | Wykonalność, jeszcze bez użytecznej jakości |
| Dopasowanie 32 przykładów | 31/32, 32/32, 32/32 w krokach 525/550/575 | Próg zapamiętania zaliczony; brak dowodu generalizacji |
| Pełny batch 1024 instrukcji | 12,59 s przy porcji 32 zamiast 81,28 s przy 128 | Około 6,46× szybciej; kontrola gradientów zaliczona |

[Dalszy plan działania](docs/dalszy_plan.md) jest aktualną listą kroków i parametrów.
[Wyniki connectomu](docs/wyniki_connectome.md) zawierają źródła, ograniczenia i dokładne pomiary.
[Spis dokumentacji](docs/README.md) rozdziela bieżące ustalenia od historii eksperymentów.

Plan pierwszego dłuższego etapu: **5000 dodatkowych aktualizacji od oryginalnego pilotażu (200 → 5200),
porcja 32, pełny batch 1024 instrukcji; około 20–24 h z ocenami i zapasem**.
Dedykowana komenda tej gałęzi pozostaje do przygotowania; długi trening nie został uruchomiony.
Nie inicjalizujemy go modelem dopasowanym do 32 przykładów i nie zmieniamy zamkniętych katalogów.

## Środowisko i sprawdzenie instalacji

Wymagany Python 3.10+. Polecenia wykonuj z katalogu repozytorium. Nowe środowisko:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-connectome.txt
python -m pytest -q
```

`requirements-connectome.txt` dodaje czytnik Feather. Na laptopie z istniejącym PyTorch/CUDA używaj
obecnego środowiska; nie trzeba go reinstalować:

```bash
source /home/patryk-mikos/.miniforge3/etc/profile.d/conda.sh
conda activate base
python -c 'import torch; print("CUDA:", torch.cuda.is_available())'
```

Ostatnia weryfikacja kodu: **142 testy zaliczone, 6 CUDA pominiętych w izolacji**;
osobno **18 testów zaliczonych z dostępem do GPU**. Zapis kontroli pełnego grafu:
[diagnostyka techniczna](docs/diagnostics/connectome_followup_smoke_2026-11-21.json).
Ta aktualizacja porządkuje dokumenty i cache; nie zmienia kodu treningu.

## Zadanie, model i ocena

Główny wariant: `binary`, `teacher`, `reset_each_step=true`, `tanh`, 8 aktualizacji wewnętrznych.
Każdy krok dostaje prawdziwy stan wejściowy, więc nie jest testem pamięci. Rollout osobno przekazuje
własne przewidywania modelu. Błędy długich sekwencji pozostają otwartym zagadnieniem.

Podziały: `train`, `val`, `test_pairs`, `test_x`, `test_states`. Dobór ustawień korzysta z train/val;
testy są oceną końcową po zamknięciu procedury. Nowe serie używają `independent_v2`.
Nie porównuj bezpośrednio wyników o różnym kodowaniu, protokole lub budżecie.

Dostępne modele: `linear`, `mlp`, `elman`, `gru`, `lstm`, `transformer`, `rate`.
Przykładowy osobny trening na małym grafie/modelu odniesienia:

```bash
python -m train.train --config experiments/configs/gru.yaml --set name=gru_example task.screen_encoding=binary
python -m scripts.error_analysis --help
python -m scripts.eval_checkpoints --help
```

Konfiguracje `rate_small`, `rate_best` i `rate_stable` dokumentują etapy prac na grafie losowym;
nie są gotową konfiguracją długiego treningu MaleCNS. Zakończone moduły `connectome_pilot`,
`connectome_diagnostics` i `connectome_followup` zachowujemy do odtwarzania eksperymentów.
Zmiana kodu/protokołu wymaga nowej, jawnej gałęzi; nie omijaj kontroli hashy.

## Struktura repozytorium

| Katalog | Zawartość |
|---|---|
| `task/` | arytmetyka, podziały danych, generator i format epizodu |
| `graphs/` | import MaleCNS, graf losowy, normalizacja i kontrole |
| `models/` | Rate i modele odniesienia |
| `train/` | uczenie, walidacja, checkpointy, wznawianie i gałęzie |
| `experiments/` | procedury badań, konfiguracje i nadzorca procesów |
| `scripts/` | przygotowanie danych, analiza, eksport i predykcja |
| `tests/` | testy poprawności i odtwarzalności |
| `docs/` | wyniki, dalszy plan, decyzje i historia |
| `runs/` | lokalne wyniki i checkpointy; pomijane przez Git |
| `data/` | lokalne dane biologiczne i przetworzony graf; pomijane przez Git |

Dane, checkpointy, manifesty i raporty w `runs/` są materiałem badawczym, nie plikami podręcznymi.
Nie usuwaj ich podczas zwykłego sprzątania. Zasady i źródła danych:
[zakres pełnego grafu](docs/trening_connectome.md#co-dokładnie-oznacza-pełny-graf).

## Integracja z wizualizacją

Wizualizacja C++/OpenGL jest osobnym projektem. Łączy nas [format JSON epizodu](docs/przyklad_epizodu.json):
instrukcja, ekran, stan wejściowy, cel, przewidywane bity i poprawność.

```bash
python -m scripts.export_episode --out epizod.json --seed 1 --split test_pairs
python -m scripts.predict_episode --help
```

Kodowanie epizodu musi odpowiadać modelowi. Predykcja z prawdziwym stanem wejściowym i samodzielny rollout
to różne oceny. Plan badań wpływu anatomii, kontroli i publikacji: [plan badawczy](docs/plan_connectome.md).
