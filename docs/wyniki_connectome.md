# Wyniki pełnego connectomu — stan na 21 listopada 2026

**Wniosek:** można przygotować pierwszy dłuższy trening całego grafu. Krótka diagnostyka potwierdziła
wykonalność, przepływ gradientów i dopasowanie małego zbioru, ale nie generalizację ani przewagę anatomii.
Następny etap planu po prezentacji: przygotowanie długiego treningu. [Plan wykonania](dalszy_plan.md).

## Zakres

MaleCNS v1.0: 166 700 sklasyfikowanych neuronów, 25 582 938 połączeń, wszystkie regiony zadeklarowanego
zbioru; 727 344 uczone parametry. Indywidualne wagi synaps pozostają zamrożone. Role neuronów oraz
filtr niepustego `superclass` są jawne. To nie wszystkie segmenty surowej rekonstrukcji.
[Dokładne zasady importu i znaki](trening_connectome.md#co-dokładnie-oznacza-pełny-graf).

## Pilotaż i diagnostyka

| Próba | Wynik | Zakres interpretacji |
|---|---|---|
| Pilotaż, 200 kroków | końcowe val exact 1,6655%; BCE 0,692623; best exact 3,6752% w kroku 125 | Jeden model, wyniki bliskie losowym |
| Dopasowanie 32 przykładów, kroki 0–300 | exact 0% → 50%; BCE 0,692198 → 0,302710 | Widoczny postęp, bez zaliczenia progu |
| Kontynuacja, kroki 300–575 | exact 50% → 100%; BCE 0,302710 → 0,047972 | Próg zapamiętania zaliczony, stop po 275 nowych aktualizacjach |

W ostatnich trzech ocenach: krok 525 — 31/32 (96,875%), 550 — 32/32, 575 — 32/32.
Wszystkie bity końcowo poprawne na tych 32 przykładach. Zbiór zawierał cztery stany i osiem instrukcji;
oba wejścia powtarzały się w różnych kombinacjach. Cały connectome był obecny w każdym przebiegu.
Numeracja diagnostyki zaczyna się od jej własnego kroku 0 przy wagach pilotażu po 200 aktualizacjach.

Na osobnych 64 przykładach train po dopasowaniu exact wyniosło **2/64 (3,125%)**, BCE **1,691404**.
Nie są to testy końcowe. Niska jakość poza stałym zbiorem pokazuje ograniczenie diagnostyki zapamiętania.
Nie używamy tej gałęzi jako inicjalizacji długiego treningu na normalnie generowanych danych.

Oba wejścia mają niezerowy wpływ na wyjścia, a gradienty przechodzą przez wszystkie uczone grupy.
Po dopasowaniu przetasowanie ekranu zwiększyło BCE na próbce z 1,6914 do 1,7758, stanu do 2,1063.
Interwencje zachowują pierwotne cele, więc nie są nowymi poprawnie etykietowanymi przykładami arytmetycznymi.
Nasycenie na małej próbce diagnostycznej wyniosło około 16,18%; jest telemetrią tej gałęzi, nie wynikiem
stabilności długiego treningu. Nie diagnozujemy przyczyny uczenia wyłącznie z jednej normy gradientu.

## Pełny batch i wydajność

RTX 4050 Laptop GPU; FP32, `fixed_csr`, ten sam pełny batch 64 × 16 = 1024 instrukcje.
Każdy wariant wystartował z tych samych wag/AdamW pilotażu i identycznej sekwencji batchy train.
Jedna rozgrzewka, potem trzy pełne aktualizacje, obejmujące forward/backward i optymalizator.

| Porcja | Próbki czasu [s] | Mediana [s] | Szczyt allocated / reserved [GiB] |
|---|---|---:|---:|
| 32 | 12,2283; 12,5901; 12,8165 | 12,5901 | 1,15 / 1,21 |
| 128 | 81,2735; 81,2777; 81,2783 | 81,2777 | 2,84 / 2,85 |

Przyspieszenie **6,4557×** przy zachowaniu liczby instrukcji i jednej aktualizacji AdamW na batch.
Największa różnica bezwzględna gradientów przed clippingiem na tym samym początkowym batchu:
**9,3132×10⁻¹⁰**; kontrola tolerancji przeszła. To numeryczna zgodność pomiaru, nie obietnica
identycznych wag po tysiącach aktualizacji ani stałej wydajności przez wiele dni.

Wybór do przygotowywanego długiego biegu: `microbatch_size=32`, `reset_chunk_size=32`.
5000 dodatkowych aktualizacji: około 17,5 h uczenia; całość orientacyjnie 20–24 h z walidacją i zapasem.

## Źródła i odtwarzalność

- [Pilotaż](../runs/connectome_pilot_v2/pilot_report.json), [raport](../runs/connectome_pilot_v2/report.md).
- [Pierwsza diagnostyka](../runs/connectome_diagnostics_v1/results.json).
- [Kontynuacja i pomiar — raport](../runs/connectome_followup_v1/report.md).
- [Pomiar pełnego batcha](../runs/connectome_followup_v1/benchmark.json).
- [Kontynuacja — wynik](../runs/connectome_followup_v1/fit/results.json) i [historia](../runs/connectome_followup_v1/fit/history.json).

Odnośniki do `runs/` działają w lokalnej kopii z wynikami; duże artefakty nie są przechowywane w Git.
Oryginalne manifesty, hashe, checkpointy i raporty pozostają niezmienione.
Długi trening, powtarzalność pełnego connectomu, generalizacja i porównania anatomii nie zostały jeszcze wykonane.
