# Analiza wyników przed connectome

> **Dokument historyczny.** Wyniki i instrukcje poniżej dotyczą opisanej, zakończonej serii.
> Stan na 21 listopada 2026: pełny connectome przeszedł diagnostykę zapamiętania;
> plan po prezentacji zaczyna się od przygotowania długiego treningu. [Wyniki](wyniki_connectome.md) · [Dalszy plan](dalszy_plan.md).

Historyczna analiza serii `preconnectome` z 17 listopada. Wyniki i ówczesne zalecenia poniżej zachowują swój pierwotny zakres.

**17 listopada 2026. Najlepsze checkpointy Rate na one-hot spełniają techniczną bramkę, ale podczas treningu pozostają gwałtowne spadki jakości, a binary wymaga dopracowania.** Model nie jest jeszcze gotowy do niezawodnego wykonywania sekwencji ani do mocnych wniosków o uogólnianiu arytmetyki. Po omówieniu wyników ustalono: **najpierw poprawny punkt odniesienia na grafie losowym, potem connectome**. Wdrożona procedura: [stabilizacja binary](stabilizacja_grafu_losowego.md).

Źródła: [raport serii](../runs/preconnectome/report.md), [wybór na walidacji](../runs/preconnectome/selection.json), [warunki gotowości](../runs/preconnectome/readiness.json), pliki `metrics.csv`, `telemetry.csv` i `best_evaluation.json` w katalogach przebiegów. Średnie obejmują pięć ziaren; ± oznacza odchylenie standardowe między treningami, nie przedział ufności.

## Kompletność i zgodność wyników

- Ukończono **35 z 35 treningów po 10 000 kroków**, każdy ze 100 ocenami walidacyjnymi. Nie znaleziono `failure.json` ani NaN/Inf w zapisanej telemetrii.
- Oceniono 25 najlepszych checkpointów: wybrany wariant oraz cztery serie potwierdzające. Dziesięć checkpointów odrzuconych wariantów cosine nie wymaga testowania — wybór zamknięto na walidacji.
- Identyfikatory kodu wszystkich wyników są zgodne z manifestem i bieżącym kodem. Końcowe ewaluacje odpowiadają krokowi, zadaniu i grafowi wskazanym w wynikach treningów. Najlepsza walidacja zgadza się z CSV.
- Kontrole grafu przeszły testy techniczne na CUDA. Są to czterokrokowe treningi na małym grafie, nie porównanie jakości connectome z losowymi sieciami.
- Suma raportowanego czasu treningów to **8,41 godziny** na RTX 4050 Laptop GPU, bez całego czasu końcowej ewaluacji i organizacji serii. Średnio Rate binary trwał 16,4 minuty, główny Rate 18,8 minuty, a GRU 28 sekund na bieg. Koszt zależy też od konfiguracji i implementacji; nie jest to wyizolowany pomiar wpływu architektury.

## Wybór ustawień

| Ustawienia Rate na one-hot | Najlepsza walidacja, średnia ± SD | Najsłabsze ziarno |
|---|---:|---:|
| Stały LR 0,003 | **89,8% ± 4,8 pp** | **85,3%** |
| Cosine od 0,003 | 74,9% ± 23,9 pp | 35,7% |
| Cosine od 0,001 | 24,1% ± 14,6 pp | 11,2% |

Pozostawiamy **stały LR 0,003, 10 000 kroków i checkpoint wybrany na walidacji** jako punkt odniesienia dla one-hot. Cosine nie poprawił wyników w tym budżecie. Nie dowodzi to, że każdy harmonogram malejący jest zły: w części przebiegów uczenie rusza późno, a obecny cosine wtedy ogranicza aktualizacje. Zmienia też skumulowany wpływ weight decay.

## Wyniki końcowe

Dokładność oznacza poprawność całej sześciobitowej liczby. Test par dotyczy niewidzianych par stanu i argumentu. Rollout podaje przewidziane nogi jako wejście następnej instrukcji.

| Wariant | Kodowanie | Test par, średnia ± SD | Całe 16 instrukcji bez błędu | Poprawny stan po 16 instrukcjach |
|---|---|---:|---:|---:|
| Rate, graf 0, podział 0 | one-hot | **88,4% ± 4,9 pp** | 17,1% | 19,8% |
| Rate, graf 1 | one-hot | 84,2% ± 5,6 pp | 9,4% | 12,9% |
| Rate, podział 1 | one-hot | 85,9% ± 5,2 pp | 11,4% | 13,7% |
| Rate, kodowanie binarne | binary | **39,6% ± 28,7 pp** | 1,6% | 18,0% |
| GRU | one-hot | **97,7% ± 0,8 pp** | 61,5% | 62,0% |

Rollout obejmuje wszystkie kroki, także wypełniacze podziału; test par jest maskowany. Nie są to identyczne populacje przykładów. Końcowy poprawny stan może pojawić się mimo wcześniejszego błędu, dlatego nie zastępuje poprawności całego epizodu.

Pełna, jednostajnie ważona enumeracja trójek daje dla Rate na testach par odpowiednio **88,2%, 84,2%, 86,4% i 38,8%**. Potwierdza obraz z ewaluacji epizodów, lecz nie jest niezależną replikacją: ocenia ten sam model i podział przy innym ważeniu przykładów.

Nowe wyniki są korzystniejsze od historycznego Rate 75,7% ± 14,5 pp, ale zmieniono budżet i protokół. Nie przypisujemy całej różnicy pojedynczej poprawce.

## Diagnostyka

![Krzywe walidacji i wykonywania sekwencji](figures/preconnectome_2026-11-17.png)

**Dobre checkpointy nie oznaczają stabilnej trajektorii uczenia.** W `rate_const10k/seed1` walidacja zmienia się z 90,1% w kroku 8300 do 11,8% w 8400, po czym wraca do 88,2% w 8500. W `rate_confirm_split1/seed4` spada z 89,5% do 1,9%, a udział preaktywacji o module większym niż 2 rośnie z 10,5% do 50,2% na stałym batchu diagnostycznym. Bramkę sprawdzamy na najlepszych checkpointach, więc nie wykrywa ona wszystkich takich załamań. Telemetria wskazuje na zmiany reżimu dynamiki, ale nie rozstrzyga, który parametr je powoduje.

**Binary uczy się wolno i bardzo nierówno.** Wyniki testu par dla ziaren 0–4 to: **86,3%, 46,6%, 26,9%, 13,2%, 24,8%**. Seed 0 zwiększa walidację z 36,9% do 84,2% między krokami 9000 a 10 000. Słabsze przebiegi mają nadal znaczną stratę także na batchach treningowych; nie jest to wyłącznie przeuczenie. Seed 3 kończy z gain 10,7, seed 0 z 15,7, ale korelacja nie uzasadnia ustawienia gain wszystkich modeli na 15,7.

Na testach par binary dwa najmłodsze bity są praktycznie bezbłędne; średnie dokładności kolejnych bitów to 99,5%, 89,9%, 57,2% i 69,3%. Problem skupia się w bardziej złożonych bitach wyniku. Bez osobnej analizy przeniesień nie przypisujemy go konkretnemu mechanizmowi arytmetycznemu.

**One-hot nie nadaje się do oceny generalizacji na niewidziane X.** Główny Rate ma tam 2,1%, GRU 1,7%; niewidziane kanały nie miały przykładów uczących swojego znaczenia. Dla binary test nowych X wynosi średnio 39,7%, podobnie do testu par. Najlepsze ziarno binary osiąga 84,6% na nowych X, ale wynik całej piątki pozostaje słaby i zmienny.

**Błędy narastają w samodzielnej sekwencji.** Główny Rate wykonuje bezbłędnie tylko 17,1% całych epizodów, mimo 88,4% na pojedynczych maskowanych krokach z prawdziwym poprzednim stanem. Resetowanie neuronów między instrukcjami oznacza, że badamy obliczenie przejścia i sprzężenie przez nogi, a nie wewnętrzną pamięć modelu.

## Znaczenie statusu gotowości

`ready_for_connectome_data` jest zgodny z ustalonym wcześniej protokołem: główny Rate, drugi graf i drugi podział spełniają progi najlepszej walidacji. **Binary nie uczestniczy w tej bramce.** Status oznacza gotowość techniczną do rozpoczęcia pracy z danymi biologicznymi; nie gwarantuje stabilnego treningu, generalizacji binarnej ani niezawodnego demonstratora. Zachowujemy oryginalny raport i progi.

## Dalsze prace

1. **Zamknąć etap grafu losowego przed importem connectome.** Po zaliczeniu nowej procedury potwierdzić źródło i wersję danych oraz role neuronów, wczytać pełny connectome i sprawdzić znaki, wagi oraz osiągalność wyjść (aktualizacja kolejności: fragment tylko przy ograniczeniach lub potrzebie diagnostyki). Gain i liczbę aktualizacji ustalić dla nowego grafu; ustawienia z losowego grafu nie gwarantują prawidłowej dynamiki.

2. **Wykonać jeden wąski eksperyment binary: 20 000 kroków przy pozostałych ustawieniach bez zmian, pięć ziaren.** Sprawdzi to hipotezę zbyt krótkiego budżetu; nie jest obietnicą poprawy. Porównać walidację po 10 000 i 20 000 kroków, wszystkie ziarna oraz minimum. Orientacyjnie stosować te same robocze progi: średnia ≥ 75%, minimum ≥ 50%, SD ≤ 15 pp. Przejrzeć też załamania krzywych i różnicę best–last, których te progi nie obejmują.

3. **Jeżeli późne załamania pozostaną, oddzielnie zbadać LR parametrów dynamiki.** Porównać kontrolę z wariantem `train.gain_lr_scale=0.1 train.dynamics_lr_scale=0.1`, pozostawiając LR wejścia i odczytu 0,003. Nie łączyć od razu tej zmiany z nowym grafem i kodowaniem. Niższy LR zmienia także działanie AdamW, więc ewentualna poprawa nie izoluje samej wielkości gradientu. To eksperyment po wynikach wydłużonego treningu, nie ustawienie już uznane za lepsze.

4. **Przed wnioskami publikacyjnymi potwierdzić ustawienia na nowym podziale i uruchomić właściwe kontrole biologiczne.** Dla binary potrzebny jest GRU również na binary. Dla roli anatomii: kilka niezależnych przetasowań oraz rozdzielenie uczenia odczytu, interfejsu i dynamiki. Obecne pełne treningi Rate dotyczą grafów losowych. Kontekst: [literatura i PP-RAI](literatura_pprai.md).

Nie trzeba powtarzać poprzedniej serii 35 treningów. Nowy etap ma osobne warunki jakości binary i stabilności końcówki uczenia.

## Komenda następnego eksperymentu binary

Uruchomić z katalogu repozytorium, w środowisku z działającym PyTorch CUDA:

```bash
python -m experiments.random_baseline --device cuda
```

Pierwsze pięć biegów potrwa szacunkowo **około 3 godzin**. Skrypt warunkowo sprawdzi wolniejszą dynamikę, a po udanym wyborze wykona potwierdzenia: pełna ścieżka może zająć **około 8–12 godzin**. Szczegóły i wariant uruchamiający tylko etap wyboru: [instrukcja](stabilizacja_grafu_losowego.md). Nowe biegi startują od początku, ponieważ dokładne wznawianie nie pozwala zmieniać budżetu zapisanej konfiguracji.

Po zakończeniu najpierw ocenić walidację i telemetrię. Testów nie używać do wyboru kolejnych ustawień. Stary podział testowy był już analizowany, więc końcowe potwierdzenie nowej metody powinno uwzględnić nowy podział, np. `split_seed=2`, ustalony przed jego oceną.
