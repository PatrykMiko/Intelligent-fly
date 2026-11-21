# Wyniki binary na grafie losowym

> **Dokument historyczny.** Wyniki i instrukcje poniżej dotyczą opisanej, zakończonej serii.
> Stan na 21 listopada 2026: pełny connectome przeszedł diagnostykę zapamiętania;
> plan po prezentacji zaczyna się od przygotowania długiego treningu. [Wyniki](wyniki_connectome.md) · [Dalszy plan](dalszy_plan.md).

Historyczna analiza serii `random_baseline` z 18 listopada. Zalecenie późnej stabilizacji poniżej zostało już wykonane.

**18 listopada 2026. Dłuższy trening rozwiązał dużą część problemu jakości binary: wszystkie pięć ziaren standardowego Rate osiąga ponad 93% na walidacji. Pozostaje niestabilność podczas uczenia.** Wolniejsze uczenie dynamiki od początku ograniczyło spadki, ale utrudniło nauczenie zadania. Zgodnie z ustalonym planem pozostajemy na grafie losowym.

Źródła: [raport serii](../runs/random_baseline/report.md), [zamknięty wybór](../runs/random_baseline/selection.json), `metrics.csv`, `telemetry.csv` i `results.json` wszystkich ziaren. Odtworzone z surowych plików oceny obu wariantów są zgodne z zapisanym wyborem. Hash bieżącego kodu przy analizie odpowiada manifestowi serii.

## Co zostało wykonane

Ukończono **10 treningów po 20 000 kroków**, po pięć na wariant. Każdy ma 200 zapisanych ocen walidacyjnych. Nie ma zapisanych awarii ani niefinitywnej telemetrii. Suma raportowanego czasu treningów wynosi **5 godz. 33 min**.

Status `needs_review` oznacza niespełnienie warunków eksperymentu, nie awarię skryptu. Żaden wariant nie przeszedł jednocześnie jakości i stabilności, dlatego **nie wykonano końcowych testów, drugiego grafu, nowego podziału ani GRU**. Wszystkie podane tutaj dokładności są walidacyjne; nie są jeszcze oceną na testach nowych X lub stanów.

## Porównanie wariantów

Średnie z pięciu ziaren; ± to odchylenie standardowe między treningami.

| Metryka | Stały LR 0,003 | LR dynamiki ×0,1 od początku |
|---|---:|---:|
| Najlepsza walidacja, średnia ± SD | **96,3% ± 2,7 pp** | 35,1% ± 16,6 pp |
| Najsłabszy najlepszy checkpoint | **93,4%** | 21,8% |
| Walidacja po 20 000 kroków, średnia | **93,3%** | 34,0% |
| Najsłabszy wynik końcowy | 89,7% | 21,8% |
| Największy spadek w końcowych 20% | **44,8 pp** | 10,1 pp |
| Niespełniony warunek | stabilność końcówki | jakość walidacyjna |

W standardowym wariancie ziarna 0–4 osiągnęły najlepsze wyniki **99,0%, 94,5%, 99,2%, 93,4%, 95,2%**. Jakość nie zależy już od pojedynczego udanego ziarna.

Najlepsza walidacja do 10 000 kroku **w tych samych pięciu przebiegach** wynosiła średnio 49,3% ± 31,8 pp; do 20 000 kroku wzrosła do 96,3% ± 2,7 pp. To lepszy sposób oceny korzyści większego budżetu niż bezpośrednie porównanie z poprzednią serią. Poprzednia seria zapisywała jeden wątek CPU, obecna dziesięć; obie miały wyłączone wymuszanie algorytmów deterministycznych. Ten sam numer ziarna nie gwarantuje identycznej trajektorii między seriami.

## Co nadal zawodzi

![Walidacja i gain w obu wariantach](figures/random_baseline_2026-11-18.png)

Standardowy Rate nie przechodzi warunku stabilności w **trzech z pięciu ziaren**. W końcowym oknie największe spadki wynoszą kolejno 11,6, 29,2, 44,8, 25,1 i 16,0 pp, przy ustalonym limicie 20 pp. Przykładowo seed 2 spada z 98,4% w kroku 16 300 do 53,7% w kroku 17 200, a następnie odzyskuje jakość i osiąga najlepszy checkpoint w kroku 19 700.

Spadkom często towarzyszą wysokie normy gradientów: w podanym minimum seed 2 zapisano 11,55 przed clippingiem. Nie dowodzi to, że winny jest sam gain; optymalizator zmienia równocześnie wiele parametrów. Zapis co 100 kroków nie pokazuje wszystkich zdarzeń pomiędzy pomiarami. Najlepszy checkpoint zabezpiecza wynik do późniejszej ewaluacji, ale nie usuwa niestabilności treningu.

Wolniejsza dynamika od początku nie jest dobrym domyślnym ustawieniem przy tym budżecie. Końcowy gain pozostaje około 10,4–10,6, podczas gdy standardowy wariant dochodzi do 15,8–17,5. Wariant wolniejszy nadal ma wysoką stratę również na batchach treningowych, więc jego problem nie sprowadza się do generalizacji. Zmienialiśmy razem gain, alpha, bias i b_out, a mniejszy LR zmienia także skumulowane działanie AdamW. Nie można przypisać różnicy wyłącznie gain ani uznać dużego gain za uniwersalne rozwiązanie.

## Zalecany następny eksperyment

**Sprawdzić zmniejszenie learning rate dopiero po nauczeniu zadania.** Wyniki uzasadniają tę hipotezę, ale nie potwierdzają jeszcze jej skuteczności. Proponowany eksperyment korzysta z istniejących pięciu `last.pt` standardowego wariantu po 20 000 kroków:

| Gałąź | Punkt startowy | Dodatkowy budżet | Learning rate |
|---|---|---:|---:|
| Kontrolna | `rate_binary20k/seed0..4/last.pt` | 5 000 kroków | 0,003 dla wszystkich grup |
| Stabilizacja | identyczne checkpointy rodzicielskie | 5 000 kroków | 0,0003 dla wszystkich grup |

Obie gałęzie powinny zachować wagi, stan AdamW i stany generatorów losowych z tego samego checkpointu rodzicielskiego. Zapisać je w nowych katalogach wraz z identyfikatorem i hashem rodzica. Zmieniać tylko LR; pozostawić clipping, weight decay, graf i podział. Dodatkowa kontrola pozwoli oddzielić wpływ niższego LR od samego wydłużenia treningu.

Po obu gałęziach ocenić walidację, wszystkie ziarna, różnicę best–last i spadki w końcówce. Utrzymać dotychczasowe progi. Dla budżetu łącznie 25 000 kroków ostatnie 20% odpowiada dodatkowym 5 000 krokom; punkt rodzicielski powinien być uwzględniony jako początek tego okna. Osobno rozliczyć checkpointy uzyskane w dodatkowej fazie, aby odziedziczony dobry wynik nie ukrywał degradacji.

Koszt proponowanych dziesięciu krótkich biegów to około **1,5 godziny treningu** na podstawie dotychczasowych czasów, plus obsługa checkpointów i ocena. Pełne potwierdzenia na drugim grafie i nowym podziale pozostają osobnym, droższym etapem po zaliczeniu stabilności.

**Procedura została wdrożona:** `python -m experiments.late_stabilization --device cuda`.
[Instrukcja od nowego terminala](pozna_stabilizacja.md). Zwykłe `--resume` nadal wymaga identycznej konfiguracji;
nowe gałęzie powstają osobno z pełną historią pochodzenia. Ponowne uruchomienie starego `experiments.random_baseline`
nie uruchomi nowego eksperymentu. Nie edytować konfiguracji ani checkpointów zamkniętej serii.

**Wniosek:** mamy już mocny wynik jakościowy binary na walidacji. Następna praca dotyczy stabilizacji końcówki uczenia i późniejszego niezależnego potwierdzenia, a nie przebudowy modelu lub przejścia na connectome.
