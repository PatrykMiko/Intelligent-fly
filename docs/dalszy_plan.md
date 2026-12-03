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

Start od świeżej inicjalizacji na laptopie kolegi. Pełny MaleCNS, seed 0, do 5000 aktualizacji, AdamW z LR 0,003, początkowy gain 8. Pełny batch ma 1024 instrukcje przy porcji 32. Walidacja obejmuje 512 epizodów co 100 kroków. Early stopping monitoruje stratę walidacyjną z patience 20 i min_delta 0,001. Checkpoint do wznowienia zapisujemy co 25 kroków.

[Instrukcja dla Ubuntu, Windows i WSL2, uruchomienie i wyniki](dlugi_trening.md) · [Konfiguracja](../experiments/configs/connectome_long_es.yaml).

## 3. Czas i odczyt przebiegu

Na RTX 4050 Laptop szacowany czas do limitu to 20–24 h. Na laptopie kolegi policzymy czas z tempa aktualizacji i walidacji. Early stopping może skrócić bieg. Porównujemy stratę, exact, trafność bitów oraz najlepszy i ostatni zapis.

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
