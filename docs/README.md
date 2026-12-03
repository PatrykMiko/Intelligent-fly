# Spis dokumentacji

Stan: **21 listopada 2026, po ukończeniu diagnostyki całego connectomu**.
Plan po prezentacji: [długi trening od zera z early stoppingiem](../dlugi_trening.md) → ocena i powtórzenia → kontrole anatomii i testy generalizacji.

## Bieżące ustalenia

| Dokument | Do czego służy |
|---|---|
| [Dalszy plan działania](dalszy_plan.md) | Kolejność prac po prezentacji, parametry 5000 dodatkowych aktualizacji i decyzje po wynikach |
| [Wyniki connectomu](wyniki_connectome.md) | Ukończony pilotaż, 32/32 przykładów, koszt pełnego batcha i ograniczenia |
| [Plan badawczy connectomu](plan_connectome.md) | Generalizacja, grafy kontrolne, zakres uczenia, porównania i rollout |
| [Decyzje projektowe](decyzje.md) | D41 jako najnowsze ustalenie, wcześniejsze decyzje z datami |
| [Dziennik eksperymentów](eksperymenty.md) | E32 na pełnym connectomie, E31 potwierdzenia i historia E0–E30 |
| [Hipotezy](hipotezy.md) | Pytania RQ1–RQ7 i aktualizacje po wynikach; nie nowa prerejestracja |
| [Literatura i PP-RAI](literatura_pprai.md) | Przegląd z 16 listopada i ograniczenia publikacyjne; bez ponownej weryfikacji CFP |

## Zamknięte eksperymenty — protokoły i wyniki

Te instrukcje zachowują historię. Nie są poleceniem ponownego uruchamiania zakończonych serii.
Wznowienie wymaga zgodności źródeł i protokołu; nowy etap ma osobny katalog i jawne pochodzenie.

| Dokument | Zakres |
|---|---|
| [Pilotaż i dane MaleCNS](trening_connectome.md) | Import, źródła/licencja, mapowanie neuronów, pilot v1/v2, awarie i odzyskiwanie |
| [Diagnostyka 0–300](diagnostyka_connectome.md) | Wejścia, gradienty, mały stały zbiór |
| [Kontynuacja do 575 i pomiar](kontynuacja_diagnostyki_connectome.md) | Limit 1000 zakończony wcześniej; porównanie porcji 32/128 |
| [Potwierdzenia i kontrola słabych ziaren](kontrola_slabych_ziaren.md) | `final_confirmation` 15/15 oraz historia adaptacyjnego LR i kontroli |
| [Analiza preconnectome](analiza_preconnectome.md) | Seria z 17 listopada |
| [Analiza random_baseline](analiza_random_baseline.md) | Seria binary z 18 listopada |
| [Stabilizacja grafu losowego](stabilizacja_grafu_losowego.md) | Protokół serii `random_baseline` |
| [Późna stabilizacja — protokół](pozna_stabilizacja.md) | Seria `late_stabilization` |
| [Późna stabilizacja — wyniki](wyniki_poznej_stabilizacji.md) | Analiza z 19 listopada |
| [Audyt modelu](audyt_modelu.md) | Historyczne diagnozy i naprawy |
| [Uruchomienie preconnectome](uruchomienie_gpu.md) | Historyczna instrukcja GPU dla małego grafu |
| [Dawne wyniki ostatniego kroku](wyniki_auto.md) | Zachowana tabela, nie bieżący ranking najlepszych modeli |

## Dane pomocnicze i utrzymanie repozytorium

[Przykładowy epizod JSON](przyklad_epizodu.json) dokumentuje interfejs z wizualizacją.
`figures/` zawiera wykresy historycznych serii, a `diagnostics/` zapisy kontroli technicznych.
Nie są plikami podręcznymi. Raporty i checkpointy w lokalnym `../runs/` oraz dane w `../data/`
pozostają niezmienionymi źródłami; pomija je Git, więc odnośniki do nich wymagają lokalnych artefaktów.

Usuwalne podczas zwykłych porządków: `__pycache__/`, `.pytest_cache/`, `.ruff_cache/` i pliki bytecode.
Zachowujemy nieudane próby, raporty nadzorcy, manifesty i wyniki technicznych testów pełnego grafu,
ponieważ wyjaśniają decyzje oraz pochodzenie modeli. Kod historycznych eksperymentów i ich konfiguracje
pozostają do odtwarzania; samo zastąpienie procedury nowszą nie czyni ich zbędnymi.

Ta aktualizacja nie zmienia kodu Pythona, źródłowych wyników ani protokołów w `runs/`.
