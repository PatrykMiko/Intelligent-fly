# Dalszy plan działania po prezentacji

Stan po analizie wyników z **21 listopada 2026**. Plan obejmuje prace po prezentacji, zaczynając od przygotowania długiego treningu;
[decyzje](decyzje.md) i [dziennik eksperymentów](eksperymenty.md) zachowują historię.

## 1. Zamknięte przygotowania

- Graf losowy: `random_baseline_ready`, 15/15 potwierdzeń, poprawny punkt odniesienia.
- MaleCNS v1.0: cały zadeklarowany graf, 166 700 neuronów, 25 582 938 krawędzi.
- Pilotaż 200 aktualizacji ukończony; jakość walidacyjna niska, wykonanie działa.
- Oba wejścia wpływają na model, gradienty przechodzą przez uczone grupy parametrów.
- Mały stały zbiór: 100% po 575 aktualizacjach, trzy kolejne oceny ≥95%.
- Pełny batch: porcja 32 daje 12,59 s zamiast 81,28 s przy porcji 128, zgodność gradientów potwierdzona.

[Wyniki, źródła i ograniczenia](wyniki_connectome.md). Nie planujemy kolejnej obowiązkowej małej próby
ani treningu fragmentu connectomu przed pierwszym dłuższym etapem.

## 2. Przygotowanie pierwszego długiego treningu

**Status: plan do wdrożenia w dedykowanej komendzie; jeszcze nieuruchomiony.**
Przed startem przygotować i zamknąć nowy protokół oraz osobny katalog, np. `runs/connectome_long_v1/`.
Nie ma jeszcze polecenia, które bezpiecznie realizuje wszystkie poniższe zmiany przez samo
nadpisanie parametrów starej serii. Nie używać starego `--resume` do zmiany budżetu i porcjowania.

| Element | Ustalenie pierwszego etapu |
|---|---|
| Źródło wag | `runs/connectome_pilot_v2/rate_full_malecns_pilot/seed0/last.pt`, krok 200 |
| Wykluczone źródła | modele dopasowane do 32 przykładów z obu diagnostyk |
| Budżet | 5000 **dodatkowych** aktualizacji, koniec na kroku 5200 |
| Graf | ten sam pełny MaleCNS; zachowany hash i mapowanie wejść/wyjść |
| Model | Rate, `fixed_csr`, `tanh`, `inner_steps=8`, reset co instrukcję |
| Zadanie | binary, teacher, długość 16, split_seed 0, bez szumu |
| Dane uczenia | nowe batche losowane z train, nie stały zbiór diagnostyczny |
| Batch | 64 epizody × 16 = 1024 instrukcje, akumulacja do jednej aktualizacji |
| Porcjowanie | `microbatch_size=32`, `reset_chunk_size=32` |
| Optymalizator | AdamW, LR 0,003 stały, weight decay 0,05, clip 1; skale LR dynamiki/gain 1 |
| Stan startowy | wagi, AdamW i RNG oryginalnego pilotażu; gain odziedziczony (~7,685), nie reset do 8 |
| Precyzja | float32; bez równoczesnej zmiany precyzji lub zakresu uczonych parametrów |
| Proponowana walidacja | 512 epizodów `independent_v2` co 100 aktualizacji, `eval_chunk=1` |
| Proponowany zapis | co 25 aktualizacji i przy ocenach; best według val oraz last |
| Bezpieczeństwo wykonania | nadzorca braku postępu, blokada drugiej kopii, Ctrl+C, wznowienie i blokada usypiania |
| Testy końcowe | nie służą do strojenia ani decyzji o przedłużaniu |

Przy implementacji gałęzi sprawdzić zgodność modelu/grafu, odziedziczenie AdamW i RNG oraz
równoważność przerwanego i nieprzerwanego biegu. Zmiany porcjowania, częstotliwości ocen i zapisu
muszą być jawnie zapisane w pochodzeniu. To kontrola wdrożenia, nie nowa seria strojenia.

Reguła redukcji LR po 20–30k z grafu losowego nie zadziała w tym krótszym etapie. Tutaj proponujemy
stały LR 0,003 i analizę po 5000 nowych aktualizacjach; dalszy harmonogram ustalimy z walidacji.
Nie kopiujemy końcowego gain ~9,81 ani innych wag z modelu zapamiętującego.

## 3. Czas i odczyt przebiegu

Przy medianie 12,59 s, 5000 aktualizacji to **17,49 h samego uczenia**. Przy 50 ocenach po około
86 s (pomiar z pilotażu) dochodzi około 1,2 h. Z wczytywaniem, zapisem i zapasem planujemy **20–24 h**.
To ekstrapolacja trzech zmierzonych aktualizacji; temperatury, zasilanie, inne procesy i przerwy mogą
wydłużyć czas. Zapis co 25 kroków oznacza około 5,2 min między checkpointami przy tej szybkości.

Monitorować train loss, walidację exact i per bit, gradienty, gain/alpha, nasycenie, czas i pamięć.
Awaria lub niefinitywne wartości wymagają przerwania i diagnozy. Sam brak wysokiej jakości na początku
nie oznacza awarii. Nie zmieniać ustawień w trakcie biegu ani nie zwiększać automatycznie limitu.

## 4. Decyzja po pierwszym długim etapie

| Obserwacja | Następna czynność |
|---|---|
| Train i val poprawiają się, koniec jeszcze rośnie | Rozważyć jawnie zaplanowane przedłużenie z nowym limitem |
| Train dobry, val słaby | Analiza przeuczenia, podziału i błędów; nie zakładać, że więcej czasu wystarczy |
| Train i val blisko losowych | Ukierunkowana diagnostyka uczenia i wejść, mimo sukcesu małego zbioru |
| Silne skoki jakości | Analiza dynamiki/LR i ewentualne porównanie stabilizacji |
| Dobra jakość walidacji utrzymuje się | Zamknąć procedurę, zaplanować niezależne powtórzenia i ocenę generalizacji |

Nie ustalamy sukcesu jako „5000 kroków wykonane”. Raport ma zawierać best/last walidacji, przebieg,
czas, awarie i ograniczenia. Nie obiecujemy wysokiej jakości po tym budżecie ani optimum parametrów.

## 5. Po ustaleniu działającego treningu

Kolejno zaplanować powtórzenia ziaren, dopasowane grafy kontrolne, warianty zakresu uczenia,
porównania z modelami odniesienia, końcowe testy nowych par/X/stanów i rollout.
Budżet tych badań wymaga osobnego protokołu; nie uruchamiamy ich wraz z pierwszym długim biegiem.
Szczegóły: [plan badawczy connectomu](plan_connectome.md), [hipotezy](hipotezy.md),
[wcześniejszy przegląd literatury](literatura_pprai.md).
