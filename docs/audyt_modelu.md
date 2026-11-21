# Audyt modelu i plan poprawy

> **Dokument historyczny.** Wyniki i instrukcje poniżej dotyczą opisanej, zakończonej serii.
> Stan na 21 listopada 2026: pełny connectome przeszedł diagnostykę zapamiętania;
> plan po prezentacji zaczyna się od przygotowania długiego treningu. [Wyniki](wyniki_connectome.md) · [Dalszy plan](dalszy_plan.md).

Historyczny audyt i kolejne diagnozy. Wymienione poniżej braki i zalecenia należy odczytywać według dat, nie jako aktualną listę zadań.

**Aktualizacja z 19 listopada 2026:** późne obniżenie LR ustabilizowało końcówkę uczenia, ale potwierdzenia
nie przeszły jakości. Test par: bazowy Rate 95,5% ± 2,7 pp; drugi graf 77,1% ± 28,1 pp; nowy podział 62,4% ± 32,8 pp.
Dodatkowa enumeracja treningu wykazała niedouczenie najstarszego bitu w słabych ziarnach.
Pozostajemy na grafie losowym. [Wyniki końcowe i następny krok](wyniki_poznej_stabilizacji.md).

**Aktualizacja z 18 listopada 2026:** dłuższy trening binary daje 96,3% ± 2,7 pp na najlepszej walidacji,
ale nadal występują załamania. Wolniejsza dynamika od początku obniża wynik do 35,1% ± 16,6 pp.
[Analiza nowych wyników i propozycja późnej stabilizacji](analiza_random_baseline.md).

**Wyniki z 17 listopada 2026:** ukończono 35 treningów. Wybrano stały LR 0,003; Rate one-hot osiąga
88,4% ± 4,9 pp na nowych parach, binary 39,6% ± 28,7 pp. Pozostają załamania podczas uczenia
i słaba powtarzalność binary. [Pełna analiza](analiza_preconnectome.md).
**Aktualna decyzja: najpierw poprawny punkt odniesienia na grafie losowym, potem connectome.**
Ówczesna procedura: [stabilizacja i potwierdzenie binary](stabilizacja_grafu_losowego.md).

**Aktualizacja implementacji:** opisane braki techniczne zostały wdrożone: wersjonowana ewaluacja, telemetria,
przerywanie przy NaN/Inf, osobne LR dynamiki, cached sparse graph, porcjowanie z akumulacją gradientów,
snapshot grafu z hashem, wznawianie treningu, pełna tabela trójek i rollout. Gotowa seria obejmuje 35 treningów
z wyborem na walidacji oraz potwierdzeniem na innym grafie i podziale. Instrukcja: [uruchomienie GPU](uruchomienie_gpu.md).
Pełne wyniki jakościowe są dostępne w analizie powyżej; poniżej zachowano historyczną diagnozę stanowiącą uzasadnienie prac.

Stan audytu na 16 listopada 2026. Najbliższy cel to **stabilny Rate na małym grafie**, z oceną checkpointu wybranego na walidacji
oraz rozliczeniem wszystkich ziaren. Dopiero wtedy warto badać, czy prawdziwy connectome daje przewagę.
Jeśli potrzebny jest od razu skuteczny demonstrator arytmetyki, punktem odniesienia jest GRU lub Transformer z kodowaniem `binary`.

## Co już działa

Generator obejmuje wszystkie 4096 par dla obu operacji; testy sprawdzają arytmetykę, podziały, maskowanie i spójność epizodów.
Modele mają wspólny interfejs, a graf jest oddzielony od dynamiki. To dobra baza do dalszych eksperymentów.
W audycie przeszło 48 zastanych testów na CPU; sprawdzono też budżety parametrów skryptem `count_params`.

| Model | Liczba uczonych parametrów w obecnych konfiguracjach |
|---|---:|
| Rate | 24 391 |
| MLP i Elman | 24 406 |
| GRU | 24 126 |
| LSTM | 24 706 |
| Transformer | 26 610 |

Transformer ma o 9,1% więcej parametrów niż Rate. Dopasowanie liczby parametrów nie wyrównuje kosztu obliczeń:
Rate wykonuje osiem aktualizacji wewnętrznych na każdą instrukcję.

Wyniki jakości poniżej pochodzą z [dziennika](eksperymenty.md) i [historycznej tabeli](wyniki_auto.md).
W tej kopii nie ma `runs/`, więc nie są ponownym pomiarem checkpointów.

- Rate, `onehot_signed`, `teacher`, reset stanu: **0,757 ± 0,145** na nowych parach, `best.pt`, 5 ziaren (E30).
- GRU, `binary`, `teacher`: **0,989 ± 0,009** na nowych parach, ostatni krok, 5 ziaren; Transformer w tej konfiguracji zadania: **1,000 ± 0,000**.
- LSTM 50 i GRU 128 w `init_only`: około **0,78–0,80**, ale po jednym ziarnie (E27).

To orientacja co do skali problemu, a nie porównanie przy identycznym kodowaniu, budżecie treningu i wyborze checkpointu.
Wartość 0,819 dla czterech udanych ziaren Rate jest diagnostyką; główny wynik musi uwzględniać także słabe piąte ziarno.

## Najważniejsze ustalenia

### Niestabilność Rate wymaga pomiaru dynamiki

E28 pokazuje późny start jednego ziarna i spadek innego z 0,845 do 0,170 na końcu. E30 potwierdza wzrost `gain`
z 8 do około 13–14,6 mimo weight decay. E29 sugeruje istotny wkład decay na `gain`, ale pojedyncze ziarna
nie rozstrzygają mechanizmu. Nie ma podstaw, by uznać niższy gain, nowy optymalizator albo większy graf za pewną poprawę.

W `train/train.py` gain jest wypisywany na ekranie i zapisywany tylko jako wartość końcowa w `results.json`.
Do następnej serii należy dodać w CSV: gain, learning rate, normę gradientu przed clippingiem, normy parametrów,
odsetek nasyconych neuronów i statystyki alpha. Aktywność wystarczy mierzyć co ewaluację na małym stałym batchu
treningowym; pomiar co aktualizację byłby kosztowny. Przerwać bieg przy niefinitywnej stracie lub gradiencie i zachować diagnostykę.

Weight decay w AdamW jest osobnym składnikiem aktualizacji; sam fakt użycia decay nie wymusza spadku wartości parametru,
ponieważ gradient może go zwiększać. To zgadza się z obserwacją E30.
Zob. [algorytm AdamW w dokumentacji PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html).

### Obecny pomiar wymaga ujednolicenia

`best.pt` jest poprawnie wybierany po `val.exact`, ale `results.json` i `summarize_runs` opisują ostatni krok.
Dodatkowo trening ocenia wszystkie testy co ewaluację. Samo to nie zmienia gradientów, lecz sprzyja dobieraniu ustawień
na podstawie testów. Docelowo podczas strojenia liczyć tylko walidację, a testy dopiero po zamknięciu wyboru wariantu.
Zasada rozdzielenia wyboru modelu od testu jest opisana w
[dokumentacji scikit-learn](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).

Dla następnych porównań stosować `best.pt` dla każdej rodziny, stały protokół i wszystkie ziarna.
Nie wybierać kroku ani konfiguracji po szczycie `test_pairs`. Historyczne testy były już oglądane przy wielu eksperymentach;
wynik potwierdzający warto dodatkowo zmierzyć na nowym, wcześniej ustalonym `split_seed`, bez dalszego strojenia na nim.

`make_eval_sets` używa jednego strumienia RNG kolejno dla podziałów. Zmiana liczby epizodów zmienia próbki,
a długość sekwencji lub szum mogą zmienić także późniejsze zbiory. Rozszerzenie ewaluacji powinno używać osobnego RNG
per podział i zapisywać identyfikator protokołu. Nie zmieniać po cichu generatora starych wyników.

Dla modeli bez pamięci, przy `teacher` i bez szumu, można ocenić dokładnie każdą dozwoloną trójkę `(stan, operacja, X)`
raz: całe zadanie ma tylko 8192 trójki. To usuwa losowe próbkowanie i nierówne częstości ruchów z pomiaru.
**To nowa metryka**, którą należy raportować osobno od historycznej ewaluacji epizodów.
GRU/LSTM/Transformer bez resetu i `init_only` nadal wymagają oceny kontekstu sekwencji.

### Kodowanie i pamięć odpowiadają na różne pytania

`onehot_signed` ma osobne wagi dla pikseli odpowiadających X. Dla wyłączonych X nie ma przykładów uczących znaczenia tych pikseli.
Dlatego test nowych X na tym kodowaniu jest słabym miernikiem zdolności arytmetycznej (E5).
Do tego celu używać `binary`, ale **zmiana kodowania sama nie naprawi Rate**: E22 pokazał przeuczenie także na `binary`.

`rate_best` zeruje neurony przed każdą instrukcją i otrzymuje prawdziwy stan nóg. Rozwiązuje funkcję pojedynczego kroku.
Połączenie `reset_each_step=true` z `init_only` usuwa informację o stanie po pierwszym kroku i nie jest sensowną próbą pamięci.
Dla samodzielnego demonstratora potrzebna jest osobna ewaluacja, w której przewidziane nogi wracają jako następne wejście.
Mierzyć wtedy dokładność końcowego stanu, całego epizodu i czas do pierwszego błędu. `predict_episode.py` obecnie takiego sprzężenia nie realizuje.

### Graf losowy nie rozstrzyga hipotezy o connectome

`build_graph` obsługuje wyłącznie `random_layered`; inne rodzaje kończą się `NotImplementedError`.
Brakuje danych biologicznych i mapowania neuronów do wejść, czucia oraz sześciu wyjść.
Porównanie obecnego grafu z kontrolami sprawdzi pipeline, lecz nie dowiedzie przewagi struktury mózgu.

Nawet przy kontrolach trzeba mierzyć osiągalność wyjść i długości ścieżek. `degree_preserving` zachowuje stopnie,
lecz może zmienić odległość wejście–wyjście; ten sam `inner_steps` nie zapewnia wtedy tego samego czasu dotarcia sygnału.
W obecnym równaniu sygnał trafia do wejścia w pierwszej aktualizacji, więc ścieżka długości d wymaga co najmniej d+1 aktualizacji.
`shuffled_weights` tasuje również znaki między krawędziami, więc nie izoluje samych modułów wag i może łamać prawo Dale’a.

## Kolejność następnych eksperymentów

### Pierwszy etap stabilizacja treningu

Najpierw odzyskać stare checkpointy, jeśli są dostępne, i porównać gain między biegami bez decay, z decay tylko na gain
oraz z jego wykluczeniem. Nie wymaga to nowego treningu. Dopisać powyższą telemetrię przed dłuższą serią.

Następnie porównać trzy warianty po **10 000 kroków**, z takim samym batch size 64, walidacją, grafem, kodowaniem
`onehot_signed`, resetem i AdamW 0,05:

| Wariant | Learning rate | Harmonogram | Pytanie |
|---|---:|---|---|
| A | 0,003 | stały | kontrola przy wydłużonym treningu |
| B | 0,003 | cosine | czy łagodniejszy koniec ogranicza skoki |
| C | 0,001 | cosine | czy mniejsze aktualizacje poprawiają stabilność |

Zacząć od ziaren 0, 3 i 4, które reprezentują różne zachowania z E28; na tej podstawie stroić wyłącznie na walidacji.
Przed wnioskiem końcowym uzupełnić serię do wszystkich pięciu ziaren. Wariant 6000 kroków pozostaje historycznym punktem odniesienia.

Przykładowe komendy pełnych serii, wykorzystujące istniejący kod:

```bash
bash experiments/run_seeds.sh rate_best --set name=rate_const10k train.steps=10000
bash experiments/run_seeds.sh rate_best --set name=rate_cos10k train.steps=10000 train.lr_schedule=cosine
bash experiments/run_seeds.sh rate_best --set name=rate_cos10k_lr001 train.steps=10000 train.lr_schedule=cosine train.lr=0.001
```

Po zamknięciu wyboru wariantu ocenić jego checkpointy i kontrolę A na wspólnym protokole, np.:

```bash
python -m scripts.eval_checkpoints "runs/rate_cos10k/seed*" --ckpt best.pt --episodes 2048
python -m scripts.eval_checkpoints "runs/rate_const10k/seed*" --ckpt best.pt --episodes 2048
```

**Kryterium robocze:** lepsza średnia walidacyjna bez pogorszenia najgorszego ziarna, mniejszy rozrzut oraz brak NaN.
Potwierdzić zmianę na testach dopiero na końcu. Raportować także minimum i wyniki każdego ziarna; nie usuwać nieudanych przebiegów.
Cosine zmienia również skumulowany wpływ decay zależny od learning rate, więc poprawa nie dowodzi sama w sobie przyczyny mechanistycznej.

### Drugi etap gain i uogólnianie

Jeżeli skoki pozostaną, porównać osobny, niższy learning rate dla `gain` i parametrów dynamiki z obecnymi grupami optymalizatora.
To wymaga rozszerzenia konfiguracji optymalizatora. Ograniczony lub zamrożony gain potraktować jako osobną ablację,
nie narzucać zakresu 13–14,6 tylko dlatego, że wystąpił w starych biegach.

Dopiero na stabilniejszym wariancie sprawdzić `binary`, `inner_steps` 6/8/12 i różne `graph.seed`, zmieniając jeden czynnik naraz.
Sprawdzić błędy per bit i krok oraz przeuczenie. Gdy trening radzi sobie świetnie, a walidacja słabo, samo zwiększanie modelu
lub liczby kroków nie jest uzasadnione. Po wyborze ustawień potwierdzić je na kolejnym podziale danych.

### Trzeci etap wydajność i connectome

W `RateModel.forward` przy każdym wywołaniu odtwarzana i porządkowana jest ta sama rzadka macierz.
Przed skalowaniem zbudować ją raz jako bufor i sprawdzić zgodność wyjść, gradientów, przenoszenia urządzenia i starych checkpointów.
Dla resetowanego Rate instrukcje można przetwarzać jako niezależne przykłady; warto zmierzyć wariant z porcjowaniem po B×T,
bo przetwarzanie wszystkiego naraz może zwiększyć szczytowe zużycie pamięci. To optymalizacje kosztu, nie obietnica lepszej jakości.

Connectome wprowadzać od podgrafu z potwierdzonymi rolami neuronów, mierząc osiągalność, pamięć i czas.
Zapisywać graf, role, identyfikator danych oraz hash razem z eksperymentem. Dzisiaj bufory grafu są `persistent=False`,
więc checkpoint polega na odtworzeniu grafu z konfiguracji i kodu. To będzie zbyt kruche po zmianie danych lub generatora.
Szczegóły kolejnego etapu: [plan connectome](plan_connectome.md).

Tryb `init_only` prowadzić jako osobną ścieżkę: najpierw potwierdzić wynik LSTM 50 na pięciu ziarnach,
potem badać curriculum długości sekwencji. Przenoszenie stanu w Rate wymaga rozwiązania zatrzaskiwania dynamiki z E7–E8.

## Porządki wykonane w repozytorium

Usunięto siedem plików konfiguracji PyCharm z `.idea/`, nieużywane zależności `pandas` i `matplotlib` oraz zbędne importy.
Dodano ignorowanie plików edytorów i narzędzi. README skrócono do bieżącego stanu, komend i mapy projektu.
Zachowano historię eksperymentów, historyczne konfiguracje, diagnostykę, demonstrację XOR i przykładowy JSON:
pomagają odtworzyć wyniki i kontrakt integracji.

Naprawiono `run_seeds.sh`: opcjonalne `--set` nie zastępuje już argumentu zawierającego seed.
Wcześniej udokumentowana forma wywołania mogła uruchomić pięć razy seed 0 i nadpisać ten sam katalog.
Nie oznacza to, że zapisane w dzienniku serie były błędne — zależy to od użytej formy komendy; warto sprawdzić ich `config.yaml`.
Trening odmawia teraz zapisu do niepustego katalogu przebiegu. Regresje obu zachowań obejmują nowe testy.
Architektura, generator danych i historyczne hiperparametry pozostają punktem odniesienia; powyższe eksperymenty wymagają uruchomienia.

Po zmianach: **51 testów przeszło** (`python -m pytest -q`). Krótki trening Rate na pomniejszonym grafie na CPU
potwierdził zapis pięciu artefaktów, odczyt `best.pt`, ewaluację oraz odrzucenie ponownego zapisu do tego samego katalogu.
Sprawdzono składnię skryptu Bash, lokalne linki dokumentacji i `git diff --check`. CUDA była niedostępna;
ten test techniczny nie mierzy poprawy jakości modelu.
