# Adaptacyjny LR i wyniki kontroli słabych ziaren

## Wynik końcowych potwierdzeń — 20 listopada 2026

**`random_baseline_ready`: 15/15 treningów od zera, 3/3 ocen grup, wszystkie warunki zaliczone.**
Etap przygotowania punktu odniesienia na małym grafie losowym zamknięty. Import, pilotaż i diagnostyka
pełnego connectomu są już wykonane; plan po prezentacji zaczyna się od przygotowania długiego treningu.
[Wyniki connectomu](wyniki_connectome.md) · [Aktualny plan](dalszy_plan.md). Źródła: `runs/final_confirmation/readiness.json` i `report.md`.

Dokładność **całej sześciobitowej liczby**, średnia ± odchylenie standardowe po pięciu ziarnach:

| Ustawienie | Nowe pary | Nowe X | Nowe stany |
|---|---:|---:|---:|
| Bazowy graf i podział (0/0) | 97,04% ± 1,60 pp | 95,52% ± 2,26 pp | 95,85% ± 1,96 pp |
| Nowy graf (2/0) | 96,97% ± 0,98 pp | 95,66% ± 1,63 pp | 94,31% ± 2,02 pp |
| Nowy podział (0/3) | 98,26% ± 0,86 pp | 96,91% ± 1,31 pp | 96,81% ± 1,13 pp |

Testy wykonano po wszystkich treningach, po 2048 epizody; checkpoint `best` wybierano po walidacji.
Pełna enumeracja daje zgodny obraz: średnie dokładności dla tych dziewięciu komórek wynoszą 94,45–97,95%.
Najniższy pojedynczy wynik spośród trzech testów wszystkich modeli to 90,70% (`confirm_graph2`, seed 2, nowe stany).
To potwierdzenie na jednym dodatkowym grafie i jednym dodatkowym podziale, nie oszacowanie wyników dla dowolnej topologii.

W 14 biegach LR zmalał po trzech dobrych walidacjach, w jednym (`confirm_base`, seed 2) przy limicie 30k.
Każdy wykonał pełne 5000 kroków stabilizacji. Największy spadek walidacji w tej fazie: **4,07 pp**;
największa różnica best–last całego treningu: **2,54 pp**. Średnie końcowej walidacji: 96,43%, 96,61%, 98,19%.
Suma zapisanych czasów treningów wynosi **11,62 godziny**, bez czasu końcowej ewaluacji i przerw.

Pozostaje ograniczenie rollout: przy podawaniu własnych przewidywań całe sekwencje 16 kroków są poprawne średnio
w **62,01%, 59,95%, 74,49%** przypadków odpowiednio dla trzech grup. Rollout nie był warunkiem zaliczenia;
nie dowodzi niezawodnego liczenia długich sekwencji ani pamięci wewnętrznej (obecny model resetuje stan co krok).
Nie ma podstaw do uznania przewagi nad GRU ani nad stałym LR przy równym budżecie na podstawie tej serii.

Audyt po zakończeniu potwierdził zgodność wszystkich 15 wyników z CSV, telemetrią LR i checkpointami,
hashami grafów i kodu oraz zamrożonym wyborem procedury i jego źródłami. Zweryfikowano hashe checkpointów
w zapisanych ewaluacjach i odtworzono agregaty; nie uruchamiano treningu ani ponownej ewaluacji GPU.
Gotowość dotyczy procedury i punktu odniesienia. Pamięć, koszt oraz dynamikę pełnego connectome dopiero zmierzymy.

### Co robimy po zamknięciu tej serii

Nie uruchamiamy kolejnego strojenia grafu losowego. Przenosimy **procedurę i ustawienia startowe**, nie wagi modelu,
do pierwszego pilotażu pełnego connectome. [Tabela parametrów i budżet pilotażu](plan_connectome.md#parametry-startowe-i-budżet-pilotażu)
oddziela potwierdzone ustawienia od propozycji wymagających pomiaru: gain, liczba kroków wewnętrznych i porcjowanie.
Pierwszy pilotaż ma do 1000 kroków na jednym ziarnie po pomiarze kosztu; importer i komendy wdrożono 21 listopada.
[Uruchomienie pełnego connectome](trening_connectome.md).
Rollout mierzymy od początku; ewentualne zmiany uczenia na własnych odpowiedziach badamy dopiero po zapisaniu
punktu odniesienia na nowej topologii. Nie gwarantują one samokorekty bez informacji o prawidłowej historii.

## Historia pilotażu adaptacyjnego

**Wynik serii adaptacyjnej, 19 listopada 2026: `needs_review`.** Wszystkie pięć treningów pilotażu zakończono; warunki zaliczył jeden.
Skrypt prawidłowo zatrzymał się przed 15 potwierdzeniami. Ponowne wywołanie tej samej komendy nie uruchomi nowego eksperymentu.
Po zaliczeniu całej serii zaczynamy od testu **pełnego connectome**, bez obowiązkowego etapu małego fragmentu.
Fragment pozostaje opcją przy ograniczeniach lub potrzebie diagnostyki. [Aktualny plan](plan_connectome.md).

## Protokół ukończonej serii: 15 końcowych potwierdzeń od zera

**Ukończone 20 listopada 2026; wynik i audyt powyżej.** Poniżej zachowana instrukcja uruchomienia; nie ma potrzeby ponawiać serii. Skrypt:
`experiments.final_confirmation`, wyniki: `runs/final_confirmation/`. Zakończone pilotaże i kontrola po 30k
stanowią zapisane uzasadnienie wyboru procedury; nie są trenowane ponownie.

Zamknięta reguła:

- LR **0,003**; od kroku 20 000 sprawdzamy trzy kolejne walidacje ≥95% (co 100 kroków).
- Redukcja do **0,0003** po spełnieniu warunku albo **najpóźniej w kroku 30 000**, także bez osiągnięcia 95%.
- Po redukcji dokładnie **5000 kroków stabilizacji**. Koniec między krokiem 25 200 i 35 000.
- Powód redukcji zapisany w checkpointach, wynikach i raporcie: `validation` albo `budget_limit`.
  Jeśli oba warunki wystąpią jednocześnie, przyczyną jest `validation`. Zadziałanie limitu nie jest raportowane jako osiągnięcie 95%.

Seria obejmuje **15 nowych treningów od zera**, po pięć ziaren 0–4:

| Grupa | Graf | Podział danych | Rola |
|---|---:|---:|---|
| `confirm_base` | 0 | 0 | Powtarzalność na dotychczasowym ustawieniu |
| `confirm_graph2` | 2 | 0 | Nowy graf losowy |
| `confirm_split3` | 0 | 3 | Nowy podział danych |

Wybór procedury zapisuje się w `selection.json` **przed pierwszym treningiem**. Wszystkie treningi są wykonywane,
również gdy któryś nie spełnia progów jakości. Nieudany warunek jakości nie powoduje doboru nowego wariantu ani wydłużenia budżetu.
Błąd techniczny zatrzyma proces z komunikatem; wtedy trzeba rozpoznać przyczynę, a nie traktować brakujących biegów jako zaliczonych.

### Komendy w nowym terminalu

```bash
cd /home/patryk-mikos/PycharmProjects/Intelligent-fly
source /home/patryk-mikos/.miniforge3/etc/profile.d/conda.sh
conda activate base
python -c 'import torch; assert torch.cuda.is_available(), "PyTorch nie widzi CUDA"; print(torch.cuda.get_device_name(0))'
```

Uruchom całą serię:

```bash
python -m experiments.final_confirmation --device cuda
```

Opcjonalny podgląd protokołu i sprawdzenie źródeł bez treningu ani tworzenia wyników:

```bash
python -m experiments.final_confirmation --device cuda --dry-run
```

**Czas: około 11–16 godzin wraz z oceną.** Ostatnia kontrola miała tempo około 0,1005 s/krok, co daje 10,5–14,7 godz.
samego treningu dla 378–525 tys. aktualizacji. Dodatkowy czas zajmą testy; obciążenie i temperatura laptopa mogą wydłużyć serię.
Można zarezerwować do doby, ale nie jest to gwarantowany limit. Podłącz zasilacz i wyłącz usypianie.

### Przerwanie, wznowienie i raport

`Ctrl+C` przerywa pracę. Po ponownym otwarciu terminala aktywuj środowisko i wykonaj tę samą komendę:

```bash
python -m experiments.final_confirmation --device cuda
```

Checkpoint co 100 kroków zawiera model, stan optymalizatora, RNG, licznik dobrych walidacji, przyczynę redukcji i krok końca.
Przerwany trening wznawia się od ostatniego zapisu; gotowe treningi i oceny są pomijane. Ocena przerwana przed zapisaniem wyniku
będzie powtórzona. Nie zmieniaj kodu, konfiguracji, plików źródłowych ani urządzenia podczas serii; nie uruchamiaj równocześnie
dwóch kopii do tego samego katalogu. Nowy kod ma inny hash, dlatego nie używaj dawnych komend wznowienia zamkniętych serii.

Raport istnieje od rozpoczęcia serii i aktualizuje się po każdym treningu oraz ocenie grupy:

```bash
cat runs/final_confirmation/report.md
```

Szczegóły: `readiness.json`, zamknięte ustawienia i źródła: `suite.json` oraz `selection.json`.
Status `training` oznacza treningi w toku; `evaluating` — zakończone 15 treningów i trwające testy.
Dopiero końcowy status **`random_baseline_ready`** albo **`needs_review`**, przy 15/15 treningów i 3/3 ocen grup,
stanowi wynik całej serii. Brak 95% w przebiegu z przyczyną `budget_limit` sam w sobie nie oznacza niezaliczenia nowej reguły.

### Końcowa ocena i znaczenie wyniku

Testy wykonujemy dopiero po wszystkich 15 treningach: nowe pary, X i stany (2048 epizody), pełna enumeracja trójek oraz rollout.
Checkpoint `best.pt` jest wybrany wyłącznie walidacją. Testy nie zmieniają ustawień. Żadne słabe ziarno nie jest usuwane.
Wcześniejsze progi jakości pozostają: średnia ≥75%, minimum ≥50%, SD ≤15 pp w każdej grupie dla best/last walidacji i każdego testu best.
Stabilność każdego przebiegu: spadek podczas fazy niskiego LR ≤20 pp i różnica best–last całego przebiegu ≤10 pp;
wymagana pełna faza stabilizacji i brak awarii. Rollout jest raportowany, lecz nie jest warunkiem tej bramki.

`random_baseline_ready` pozwoli rozpocząć import, pomiar pamięci i czasu oraz krótki pilotaż **pełnego connectome**.
Fragment nie jest obowiązkowy. Skrypt sam nie pobiera ani nie trenuje connectome.
`needs_review` oznacza analizę niespełnionych warunków bez automatycznego kolejnego strojenia.
To potwierdzenie jednej wybranej procedury, nie dowód jej przewagi nad innymi harmonogramami przy równym budżecie.
Oryginalny wynik wcześniejszego pilotażu adaptacyjnego nadal pozostaje `needs_review`.

## Wynik kontroli po 30k — 20 listopada 2026

**Kontrola ukończona: `diagnostic_complete`, 8/8 treningów.** Źródła: [raport porównawczy](../runs/postgate_control/report.md),
[pełne wyniki](../runs/postgate_control/comparison.json), [diagnostyka bitów](../runs/postgate_control/diagnostics/report.md).
Sprawdzono osiem wyników względem konfiguracji, CSV, telemetrii i checkpointów; dwanaście zapisanych analiz względem hashy
checkpointów i grafów. W każdej parze początkowy model, momenty optymalizatora oraz RNG CPU/CUDA i NumPy były identyczne.
Wyniki nie zawierają zapisanych awarii. Suma czasów treningów wyniosła **1 godz. 7 min** (4018,158 s), bez dodatkowej diagnostyki.
Testy końcowe i 15 potwierdzeń nie zostały uruchomione.

| Przypadek | Val start | Val last, LR 0,0003 | Val last, LR 0,003 | Maks. spadek, niski LR | Maks. spadek, wysoki LR |
|---|---:|---:|---:|---:|---:|
| Graf 1, seed 1 | 91,3% | 93,4% | 92,5% | 1,9 pp | 86,4 pp |
| Graf 1, seed 2 | 73,0% | 84,4% | 85,2% | 3,2 pp | 15,7 pp |
| Podział 2, seed 2 | 76,4% | 83,1% | 86,7% | 4,3 pp | 26,6 pp |
| Podział 2, seed 3 | 95,6% | 94,2% | 94,8% | 2,9 pp | 29,5 pp |

Tabela przedstawia walidację epizodową. Przy niskim LR najlepsza walidacja w tych czterech wybranych przypadkach wyniosła
89,4% ± 6,0 pp, końcowa 88,8% ± 5,8 pp; przy wysokim odpowiednio 90,6% ± 5,0 pp i 89,8% ± 4,6 pp.
To nie jest reprezentatywna średnia całego modelu ani niezależny wynik testowy.

**Redukcja wyraźnie stabilizuje, ale nie wykazuje przewagi dokładności nad kontrolą.** Wszystkie cztery niskie LR mieszczą
się we wcześniejszych limitach spadku podczas stabilizacji ≤20 pp i best–last ≤10 pp; spełniają też wcześniejsze grupowe
progi jakości średnia ≥75%, minimum ≥50%, SD ≤15 pp (zarówno best, jak i last). Przy wysokim LR trzy z czterech przebiegów
przekraczają limit spadku 20 pp, choć ich końcowe wyniki wyglądają dobrze. Nie wystarcza więc sam odczyt ostatniego checkpointu.

Niski LR poprawił walidację względem punktu startowego w trzech przypadkach; w `split2_seed3` nastąpił mały spadek.
W dwóch słabszych przypadkach duża część problemu uczenia została usunięta: końcowa enumeracja treningu osiąga
99,9% (`graph1_seed2`) i 99,1% (`split2_seed2`). Enumeracja walidacji to jednak 83,0% i 85,1% — nadal istnieje luka
około 17 i 14 pp. Nie uznajemy modelu za bezbłędny ani nie przypisujemy wszystkich pozostałych błędów niestabilności.

### Historyczna decyzja po kontroli, przed końcowymi potwierdzeniami

Wyniki uzasadniają **zamknięcie wyboru kandydata i przejście do potwierdzeń od zera**. Kandydat:

1. LR 0,003, najwcześniej od kroku 20k sprawdzamy trzy kolejne walidacje ≥95%.
2. Redukujemy do LR 0,0003 po spełnieniu tego warunku **albo najpóźniej w kroku 30k**, również gdy próg 95% nie został osiągnięty.
3. Wykonujemy dokładnie 5000 kroków stabilizacji. Całkowity budżet nie przekracza 35k.
4. Oceniamy wszystkie ziarna według niezmienionych progów jakości i stabilności, a po zamknięciu wyboru również testy.

To **nowa reguła wybrana po eksperymentach rozwojowych**, a nie zmiana wyniku poprzedniego pilotażu. Tamten `needs_review`
pozostaje prawidłowy. Próg 95% będzie warunkiem wcześniejszego przełączenia, a nie obowiązkiem osiągnięcia 95% przez każdy model.
Nowa reguła musi jawnie zapisywać, czy redukcję wywołała jakość, czy limit kroków.

Następny etap: 15 treningów od zera, po pięć ziaren dla graf/podział 0/0, 2/0 i 0/3. Ostatnie tempo daje około 10,5–14,7 godz.
samego treningu; orientacyjnie **11–16 godz. wraz z oceną**, z możliwością wznowienia. To przewidywanie, nie czas już wykonanej serii.
Reguła z redukcją przy limicie i komenda `experiments.final_confirmation` zostały następnie wdrożone i wykonane.
Końcowy wynik to `random_baseline_ready`; analiza znajduje się na początku tego dokumentu.
Nie uruchamiać starego `adaptive_lr --stage all`: zawiera on poprzednią regułę i zakończył wybór wynikiem negatywnym.

Po zaliczonych potwierdzeniach przechodzimy do importu, testu wykonalności i krótkiego treningu pełnego connectome.
Sam wynik tej kontroli nie daje jeszcze `random_baseline_ready`. Nie planujemy kolejnego przedłużania tych ośmiu gałęzi.

## Instrukcja ukończonej kontroli końcowego LR po 30k

Skrypt `experiments.postgate_control` zakończył wszystkie osiem treningów. Poniższe komendy zachowano jako instrukcję tej zamkniętej kontroli; ich ponowne wywołanie nie uruchamia nowej reguły ani potwierdzeń.
Obejmuje dokładnie cztery przypadki: graf 1, seeds 1 i 2 oraz podział 2, seeds 2 i 3. Dla każdego tworzy
**dwie nowe gałęzie od `last.pt` po 30 000 kroków** z zakończonej serii adaptacyjnej:

- stały LR **0,0003** przez 5000 kroków;
- kontrola ze stałym LR **0,003** przez 5000 kroków.

To **osiem treningów i 40 000 nowych aktualizacji**, z końcem w kroku 35 000. Nie czekamy ponownie na próg 95%.
Skrypt przyjmuje wyłącznie ukończonych rodziców, którzy zakończyli limit większego LR bez wcześniejszej redukcji.
W obu gałęziach zachowuje model, stan AdamW i RNG. Zakończony harmonogram adaptacyjny zostaje jawnie zastąpiony
stałym LR w nowych katalogach; oryginalne checkpointy, manifesty i wynik `needs_review` pozostają niezmienione.
Best obejmuje punkt startowy `last.pt` oraz nową fazę, a nie historyczny najlepszy checkpoint rodzica.

### Komendy w nowym terminalu

```bash
cd /home/patryk-mikos/PycharmProjects/Intelligent-fly
source /home/patryk-mikos/.miniforge3/etc/profile.d/conda.sh
conda activate base
python -c 'import torch; assert torch.cuda.is_available(), "PyTorch nie widzi CUDA"; print(torch.cuda.get_device_name(0))'
```

Uruchom serię:

```bash
python -m experiments.postgate_control --device cuda
```

Przewidywany czas na dotychczasowym laptopie: **70–90 minut z diagnostyką**, około 66 minut samego treningu.
To szacunek oparty na ostatnim tempie około 0,1 s/krok; obciążenie i temperatura laptopa mogą go wydłużyć.
Podłącz zasilacz i wyłącz usypianie. Seria nie uruchomi automatycznie 15 potwierdzeń ani connectome.

Opcjonalne sprawdzenie źródeł i planu bez treningu lub tworzenia nowych wyników:

```bash
python -m experiments.postgate_control --device cuda --dry-run
```

### Przerwanie i wznowienie

Możesz przerwać przez `Ctrl+C`. Po aktywacji tego samego środowiska uruchom tę samą komendę:

```bash
python -m experiments.postgate_control --device cuda
```

Przerwany trening wróci do ostatniego checkpointu, zapisywanego co 100 kroków. Gotowe treningi i zapisane oceny
zostaną pominięte. Przerwana ocena bez gotowego pliku cache zostanie powtórzona. Nie uruchamiaj równocześnie dwóch
kopii do tego samego katalogu. Kod, konfiguracja, źródła, katalog i urządzenie muszą pozostać niezmienione między
uruchomieniem i wznowieniem; ich zgodność sprawdza zamknięty manifest.

Dodanie nowej procedury zmieniło hash kodu. Stare serie są zachowane jako źródła; ich dawnych komend wznowienia
teraz nie używamy. Jawne rozwidlenie obsługuje powyższy skrypt, bez ręcznej edycji checkpointów.

### Raport

```bash
cat runs/postgate_control/report.md
cat runs/postgate_control/diagnostics/report.md
```

Raport aktualizuje się po każdej ukończonej gałęzi. Zakończenie całej kontroli oznacza **`diagnostic_complete`, 8/8 treningów**.
Szczegóły: `comparison.json`, protokół: `suite.json`; osobne oceny rodziców i obu gałęzi: `diagnostics/*.json`.
Porównujemy najlepszą i końcową walidację, spadki jakości, pełny trening i walidację, lukę między nimi oraz błędy i BCE bitu 5.
Oba checkpointy (`best.pt` i `last.pt`) są oceniane na train/val. Testy końcowe nie są uruchamiane.

`diagnostic_complete` oznacza wykonanie porównania, **nie gotowość do connectome**. Po wynikach zdecydujemy, czy
uzasadniona jest nowa reguła z redukcją najpóźniej przy limicie. Trzeba ją później potwierdzić od zera.
Jeżeli niski LR ustabilizuje model bez poprawy walidacji, pozostaje problem generalizacji — skrypt nie będzie
samoczynnie przedłużał treningu ani zmieniał kryteriów starej serii.

## Wyniki adaptacyjnego LR — pilotaż zakończony

Źródła: [raport](../runs/adaptive_lr/report.md), [warunki i wyniki](../runs/adaptive_lr/readiness.json),
[diagnostyka po treningu](../runs/adaptive_lr/bit5_after/report.md). Sprawdzono pięć przebiegów względem CSV,
telemetrii, checkpointów i rodziców, odtworzono decyzje harmonogramu oraz zweryfikowano hashe dziewięciu zapisanych
analiz bitu 5. Nie ma zapisanych awarii. Łączny czas samego treningu: **1 godz. 22 min** (4919,83 s).
Potwierdzenia oraz testy końcowe nie zostały uruchomione, ponieważ pilotaż nie przeszedł.

| Przypadek | Val best | Val last | Redukcja LR | Wynik |
|---|---:|---:|---:|---|
| Graf 1, seed 1 | 93,4% | 91,3% | brak | Nie osiągnął progu |
| Graf 1, seed 2 | 83,3% | 73,0% | brak | Nie osiągnął progu; best–last 10,27 pp |
| Podział 2, seed 0 | 99,5% | 99,5% | krok 24 600 | Zaliczone 5000 kroków stabilizacji |
| Podział 2, seed 2 | 80,0% | 76,4% | brak | Nie osiągnął progu |
| Podział 2, seed 3 | 95,8% | 95,6% | brak | Brak trzech kolejnych walidacji ≥95% |

To walidacja epizodowa pięciu celowo wybranych słabych ziaren, nie nowy wynik testowy ani reprezentatywna średnia
całego modelu. Średnia najlepszej walidacji to 90,4% ± 8,3 pp, końcowej 87,2% ± 11,8 pp. Same agregaty przechodzą
wcześniejsze progi jakości, ale protokół wymagał również przełączenia i stabilizacji każdego przebiegu.

`split2_seed0` przeszedł próg w krokach 24 400, 24 500 i 24 600, a następnie stabilnie trenował do 29 600;
największy spadek w tej fazie wyniósł 0,56 pp. `split2_seed3` przekroczył 95% jedynie w krokach 29 500 i 30 000,
z niższymi ocenami pomiędzy nimi. Brak redukcji LR jest więc zgodny z zapisanym protokołem.
Pola `stabilization_complete` i `stable_low_lr` mają wartość false w czterech pozostałych przypadkach dlatego,
że stabilizacja w ogóle nie została wykonana — nie dowodzą niestabilności przy niskim LR w tych przypadkach.

**Poprawa uczenia jest widoczna.** W `split2_seed2` pełna enumeracja końcowego checkpointu daje teraz
90,7% na treningu i 76,2% na walidacji, a bit 5 odpowiednio 91,4% i 82,7%. W zapisanej kontroli po 25k było to
57,0% / 39,6% dla całej liczby. To inne kontynuacje, a nie identyczna trajektoria: wymuszanie deterministycznych
algorytmów CUDA było wyłączone. W obecnym przebiegu walidacja epizodowa w kroku 25k wynosiła 39,6%, a w 30k 76,4%,
więc poprawę widać również w obrębie pojedynczego treningu. Cztery modele nie obniżyły LR, zatem ich poprawy
nie przypisujemy adaptacyjnej redukcji — w ich przypadku działał większy budżet przy LR 0,003.

Pozostają różne problemy. `graph1_seed1` ma końcowo 99,7% treningu i 93,5% walidacji w enumeracji; `graph1_seed2`
95,5% / 74,1%; `split2_seed3` 99,8% / 94,3%. To wskazuje na lukę generalizacji, a nie wyłącznie brak nauczenia
zbioru treningowego. `split2_seed2` wciąż ma także niedouczenie. Błędy bitu 5 występują w obu operacjach i grupach
z przeniesieniem oraz bez niego; nie wskazują jednego potwierdzonego mechanizmu błędu. Przy dużym LR nadal występują
spadki: np. `graph1_seed1` z 92,6% w kroku 29 300 do 58,4% w kroku 29 400.

### Historyczna decyzja po wynikach pilotażu, przed kontrolą po 30k

Zachowujemy wynik `needs_review` i pozostajemy na grafie losowym. Nie uruchamiamy teraz 15 potwierdzeń ani treningu
connectome. Wymóg 95% przed redukcją pozostawił cztery częściowo nauczone modele na wysokim LR aż do końca budżetu.
To ograniczenie przetestowanej reguły; nie dowód nieskuteczności niskiego LR w tych czterech modelach.

Proponowany następny, ograniczony eksperyment: od końcowych checkpointów czterech nieprzełączonych modeli po 30k
utworzyć po dwie gałęzie na 5000 kroków — LR 0,0003 oraz kontrolę 0,003, z identycznymi rodzicami i równym budżetem.
Porównać stabilność, train/val i błędy bitów. To sprawdzi, czy końcowe dostrojenie pomaga mimo niespełnienia 95%,
a kontrola oddzieli wpływ redukcji od kolejnych aktualizacji. Osiem gałęzi to 40k aktualizacji, około 66 minut
samego treningu przy ówczesnym tempie; orientacyjnie 70–90 minut z diagnostyką. Skrypt `experiments.postgate_control`
został następnie wykonany; wynik ośmiu gałęzi opisano wcześniej w tym dokumencie. Nie był obietnicą naprawy luki generalizacji.

Dopiero wynik takiej kontroli uzasadni nowy protokół z ewentualną redukcją najpóźniej po ustalonym limicie.
Nie zmieniamy progu ani wyniku zamkniętej serii po fakcie. Nową procedurę nadal trzeba potwierdzić od zera na wszystkich
ziarnach i ustalonych nowych grafach/podziałach. Plan zaczynania od pełnego connectome pozostaje aktualny po zaliczeniu
tego etapu; obowiązkowy trening fragmentu nie został przywrócony.

Poniżej zachowano wcześniejsze wyniki i instrukcję zamkniętego protokołu adaptacyjnego.

Skrypt kontynuuje pięć zapisanych modeli po 20 000 kroków przez kolejne 5000 kroków przy LR 0,003: graf 1, seeds 1 i 2 oraz podział 2, seeds 0, 2 i 3. Porównaniem są już ukończone kontynuacje tych samych rodziców przy LR 0,0003. Zachowane są stan optymalizatora i RNG. Nie trzeba ponownie liczyć całej serii 8–10 godzin.

## Wynik ukończonej kontroli

**Kontrola zakończona: 5/5 przypadków, `diagnostic_complete`. Cztery z pięciu słabych ziaren wyraźnie skorzystały z utrzymania LR 0,003. Nadal pozostajemy na grafie losowym.** Poniższe komendy służą odtworzeniu lub wznowieniu kontroli; ponowne uruchomienie ukończonej serii nie tworzy nowego eksperymentu.

Źródła: [raport](../runs/weak_seed_control/report.md), [szczegółowe wyniki](../runs/weak_seed_control/diagnostics.json) oraz logi pięciu kontynuacji. Sprawdzono zgodność rodziców z manifestem, konfiguracji i pochodzenia nowych gałęzi, metryk z CSV, hashy 20 checkpointów i 10 zapisanych ocen. Wszystkie nowe treningi doszły do 25 000 kroków; nie ma zapisanych awarii. Ich łączny czas treningu wyniósł **41 min 27 s**, bez dodatkowej ewaluacji. Nie uruchamiano testów końcowych.

| Przypadek | Najlepsza walidacja LR 0,0003 | Najlepsza walidacja LR 0,003 | Zmiana [pp] | Końcowa walidacja LR 0,003 |
|---|---:|---:|---:|---:|
| Graf 1, seed 1 | 52,6% | 88,7% | +36,1 | 86,7% |
| Graf 1, seed 2 | 56,0% | 69,8% | +13,8 | 67,9% |
| Podział 2, seed 0 | 45,8% | 98,7% | +52,9 | 98,6% |
| Podział 2, seed 2 | 38,7% | 41,7% | +3,0 | 38,1% |
| Podział 2, seed 3 | 38,2% | 86,4% | +48,1 | 84,6% |

To walidacja epizodowa, nie wyniki na niezależnym teście. Obie gałęzie każdego przypadku startowały z tego samego punktu po 20k i miały po 5k dodatkowych aktualizacji. Wynik wspiera hipotezę, że redukcja LR zawsze po 20k jest dla części inicjalizacji zbyt wczesna. Nie dowodzi jeszcze skuteczności konkretnego adaptacyjnego harmonogramu.

Wyższy LR nadal powoduje niestabilność: największe spadki od wcześniejszego maksimum walidacji wyniosły od **12,1 do 45,9 pp**. Małe różnice między najlepszym a ostatnim checkpointem nie oznaczają stabilnego przebiegu całej fazy.

Pełna enumeracja dla końcowego checkpointu potwierdza poprawę uczenia, szczególnie bitu 5. Dla `split2_seed0` przy większym LR dokładność całej liczby wynosi 99,9% na treningu i 98,8% na walidacji. Dla `split2_seed2` to nadal tylko **57,0% / 39,6%**, a dokładność bitu 5 wynosi **59,3% / 41,7%**. Ten przypadek pozostaje niedouczony; nie można tłumaczyć jego wyniku wyłącznie generalizacją ani uznać samej zmiany terminu redukcji LR za rozwiązanie.

### Co sprawdzić dalej

1. Przetestować procedurę redukcji LR dopiero po osiągnięciu z góry ustalonej, utrzymanej przez kilka ocen jakości walidacyjnej, z ograniczonym budżetem fazy uczenia i osobną fazą stabilizacji. Jako kandydat do pilotażu: próg 95% przez trzy kolejne oceny, maksymalnie 30k kroków przy LR 0,003 i następnie 5k przy LR 0,0003 po spełnieniu progu. Niespełnienie progu oznacza nieudany przebieg, nie wykluczenie go z wyników. Te liczby są propozycją protokołu, nie parametrami potwierdzonymi przez tę kontrolę.
2. Dla `split2_seed2` sprawdzić błędy i stratę bitu 5 w podziale na operację, wartość wejść oraz wzorzec przeniesienia/pożyczki na zbiorach treningowym i walidacyjnym. Jeżeli ograniczona kontynuacja nie pomoże, uzasadniony będzie kontrolowany test reprezentacji lub funkcji straty; nie dalsze wydłużanie wszystkich treningów bez limitu.
3. Po zamknięciu wyboru procedury powtórzyć ocenę na wszystkich ustalonych ziarnach i nowych grafach/podziałach, z równym maksymalnym budżetem dla porównywanych metod. Dopiero wtedy ocenić gotowość do connectome według wcześniejszych kryteriów jakości i stabilności.

Adaptacyjny harmonogram i dodatkowa diagnostyka błędów **są już zaimplementowane; seria na GPU została zakończona ze statusem `needs_review`**. Instrukcja poniżej. Kontrola stałego LR obejmowała celowo wybrane słabe przypadki; jej średnia nie jest oceną całego modelu. Pole `connectome_ready: false` w jej raporcie jest stałym oznaczeniem zakresu diagnostycznego, a nie wynikiem ponownego wykonania pełnego testu gotowości.

## Instrukcja zakończonej serii: adaptacyjny LR i potwierdzenia

Nowy skrypt: `experiments/adaptive_lr.py`. Zamknięty protokół:

- LR 0,003 do trzech kolejnych ocen walidacyjnych ≥95%, liczonych od kroku 20 000 (co 100 kroków).
- Po spełnieniu warunku jednokrotna redukcja do 0,0003 i dokładnie 5000 dalszych kroków. Kończy wcześniej niż maksymalny budżet, jeśli próg osiągnie wcześniej.
- Limit fazy z większym LR: krok 30 000. Jeżeli próg nie zostanie osiągnięty, bieg kończy się jako wykonany, ale z niespełnionymi warunkami jakości. Brak automatycznego przedłużania lub odrzucania ziarna.
- Pilotaż: pięć słabych ziaren, od ich oryginalnych checkpointów po 20k, z zachowaniem optymalizatora i RNG. To odgałęzienia od tych samych rodziców co poprzednie kontrole, a nie wznowienie gotowych modeli po 25k.
- Pilotaż musi osiągnąć próg i ukończyć stabilizację w każdym ziarnie. Obowiązują wcześniejsze progi stabilności: spadek podczas stabilizacji ≤20 pp i best–last ≤10 pp. Średnia jakości ≥75%, minimum ≥50%, SD ≤15 pp są sprawdzane zarówno dla najlepszej, jak i końcowej walidacji. Dobór słabych ziaren jest diagnostyczny.
- Jeśli pilotaż przejdzie, wybór zostanie zapisany w `selection.json`. Następnie 15 treningów **od zera**, po seeds 0–4: graf/podział **0/0**, **2/0**, **0/3**. Graf 2 i podział 3 nie występowały w dotychczasowych zapisanych treningach. Reguła i limit 35k pozostają takie same.
- Po zakończeniu wszystkich potwierdzeń: testy par/X/stanów, pełna enumeracja i rollout najlepszych checkpointów, wybranych wyłącznie walidacją. Wyniki potwierdzeń nie zmieniają ustawień ani nie wybierają nowego wariantu. Nie pomijamy słabych potwierdzeń.

Otwórz nowy terminal:

```bash
cd /home/patryk-mikos/PycharmProjects/Intelligent-fly
source /home/patryk-mikos/.miniforge3/etc/profile.d/conda.sh
conda activate base
python -c 'import torch; assert torch.cuda.is_available(), "PyTorch nie widzi CUDA"; print(torch.cuda.get_device_name(0))'
```

Uruchom wszystkie etapy, z automatycznym zatrzymaniem przed potwierdzeniami, jeśli pilotaż nie przejdzie:

```bash
python -m experiments.adaptive_lr --device cuda --stage all
```

Skrypt najpierw wykonuje pełną analizę train/val dla `best.pt` i `last.pt` opornego ziarna `split2_seed2`: rodzic, niższy LR, większy LR. Dodatkowo analizuje odzyskany `split2_seed0` jako kontekst. Raport zawiera błąd i BCE najstarszego bitu według operacji, przeniesienia/pożyczki, długości łańcucha, bitów wejściowych, stanu i X, wraz z liczebnością grup. Po pilotażu analogicznie analizuje wszystkie pięć nowych przebiegów. Ta diagnostyka nie używa testów końcowych.

Jeżeli chcesz najpierw tylko pilotaż i diagnostykę:

```bash
python -m experiments.adaptive_lr --device cuda --stage pilot
```

Potem `--stage all` pominie ukończone biegi i wykona warunkowe potwierdzenia. Samą diagnostykę bez treningu uruchamia `--stage diagnose`. Parametr etapu można zmieniać; protokół, katalog, kod i urządzenie muszą pozostać te same.

### Czas na dotychczasowym GPU

Mediana pięciu ostatnich kontynuacji wyniosła 0,0993 s/krok; treningi warmup miały około 0,0976 s/krok. Szacunki obejmują dotychczasowy koszt regularnej walidacji i checkpointów:

| Etap | Liczba nowych aktualizacji | Szacowany czas |
|---|---:|---:|
| Diagnostyka bitu 5 | bez treningu | kilka minut; zależy od urządzenia |
| Pilotaż 5 słabych ziaren | około 26–75 tys. | około **1–2,5 godz.** wraz z diagnostyką |
| Warunkowe potwierdzenia 15 ziaren | około 378–525 tys. przy osiągnięciu progu | dodatkowo **11–16 godz.** wraz z oceną |
| Całość przy przejściu pilotażu | do 600 tys. | zaplanuj około **12–19 godz.** |

Na cały przebieg warto zarezerwować do 24 godzin; nie jest to zmierzony czas tej serii. To szacunek, nie gwarancja: temperatura laptopa, oszczędzanie energii i obciążenie mogą wydłużyć pracę. Przy nieudanym pilotażu seria kończy się po krótszej części, ze statusem `needs_review`. Nie uruchamia kolejnych 15 treningów. Podłącz zasilacz i wyłącz usypianie podczas pracy.

### Wyniki i wznowienie

```bash
cat runs/adaptive_lr/report.md
cat runs/adaptive_lr/bit5_before/report.md
cat runs/adaptive_lr/bit5_after/report.md
```

Pierwszy raport powstaje po pierwszym ukończonym przebiegu pilotażu; `bit5_after` także wymaga ukończenia przynajmniej jednego nowego przebiegu. Szczegóły: `readiness.json`, `selection.json`, `suite.json` oraz pliki JSON w `bit5_before/` i `bit5_after/`.

`Ctrl+C` przerywa pracę. Po aktywacji środowiska ponownie uruchom **tę samą komendę**. Checkpoint co 100 kroków zawiera licznik kolejnych dobrych ocen, krok redukcji, LR, stan optymalizatora i RNG; praca wraca do ostatniego zapisu. Gotowe treningi i oceny są pomijane. Przerwana ocena bez zapisanego wyniku zostanie powtórzona.

Nie zmieniaj kodu ani konfiguracji między uruchomieniem i wznowieniem. Stare serie pozostają tylko do odczytu; nowy kod ma inny hash, więc nie uruchamiaj starych poleceń wznowienia. Weryfikacja protokołu bez treningu i bez utworzenia nowego katalogu:

```bash
python -m experiments.adaptive_lr --device cuda --dry-run
```

`awaiting_confirmation` oznacza zaliczony pilotaż po `--stage pilot`; `needs_review` wymaga analizy niespełnionych warunków. `random_baseline_ready` oznacza, że pilotaż, wszystkie grupy potwierdzeń i testowe progi jakości przeszły — można rozpocząć import, pomiar wykonalności i **krótki pilotaż na pełnym connectomie**. Nie jest to jeszcze gwarancja wykonalności długiego treningu. Fragment nie jest obowiązkowy; sięgamy po niego dopiero przy ograniczeniach lub potrzebie diagnostyki. Rollout jest raportowany, ale nie stanowi progu gotowości. Kod nie pobiera connectome.

Ta seria sprawdza wykonalność ustalonej procedury. Nie dowodzi przewagi nad stałym LR przy równym budżecie: poprzednie kontrole miały inny limit, a obecna seria nie dodaje nowych kontrolnych treningów ze stałym LR. Do takiego twierdzenia w publikacji potrzebne będzie osobne porównanie przy równym maksymalnym budżecie. Nie dodano kolejnych GRU; pozostają wcześniejszym punktem odniesienia na podziale bazowym.

## Historyczna instrukcja kontroli stałego LR

Poniższa seria jest już ukończona. Aktualne polecenie to `experiments.adaptive_lr` powyżej.

```bash
cd /home/patryk-mikos/PycharmProjects/Intelligent-fly
source /home/patryk-mikos/.miniforge3/etc/profile.d/conda.sh
conda activate base
```

Sprawdź GPU; komenda powinna wypisać jego nazwę:

```bash
python -c 'import torch; assert torch.cuda.is_available(), "PyTorch nie widzi CUDA"; print(torch.cuda.get_device_name(0))'
```

Uruchom kontrolę:

```bash
python -m experiments.weak_seed_control --device cuda
```

Szacowany trening: **45–60 minut**, dodatkowo czas pełnej oceny zbiorów treningowych i walidacyjnych. To szacunek na podstawie poprzednich przebiegów, nie gwarantowany czas. Podłącz zasilacz i wyłącz usypianie laptopa podczas pracy.

Skrypt przed treningiem sprawdza kompletność i pochodzenie zapisanych wyników w `runs/late_stabilization`. Każdy nowy przebieg ma łącznie 25 000 kroków, ale zaczyna od zapisanego kroku 20 000. Wyniki zapisuje osobno w `runs/weak_seed_control`; oryginalne przebiegi pozostają tylko do odczytu.

Opcjonalna kontrola plików bez treningu ani zapisywania nowych wyników:

```bash
python -m experiments.weak_seed_control --device cuda --dry-run
```

## Przerwanie i wznowienie

Możesz przerwać przez `Ctrl+C`. Po ponownym otwarciu terminala aktywuj środowisko jak wyżej i uruchom **tę samą komendę**:

```bash
python -m experiments.weak_seed_control --device cuda
```

Ukończone treningi i zapisane oceny zostaną pominięte. Przerwany trening wróci do ostatniego bezpiecznego checkpointu; kroki od ostatniego zapisu zostaną powtórzone. Przerwana ocena bez gotowego pliku cache zostanie policzona ponownie. Nie zmieniaj kodu, konfiguracji ani plików źródłowych pomiędzy uruchomieniem i wznowieniem: manifest sprawdza ich zgodność.

Dodanie tego skryptu zmieniło hash kodu projektu. Ukończone stare eksperymenty zachowują ważność, ale ich stare komendy wznowienia mogą teraz odmówić pracy z powodu zmiany kodu. Uruchamiaj nową kontrolę powyższą komendą; nie usuwaj manifestów ani checkpointów w celu obejścia zabezpieczeń.

## Odczyt wyniku

```bash
cat runs/weak_seed_control/report.md
```

Raport aktualizuje się po każdym przypadku. Zakończenie całej kontroli oznacza `diagnostic_complete`, **5/5 przypadków**. Szczegóły są w `runs/weak_seed_control/diagnostics.json`, a protokół i hashe wejść w `suite.json`.

Porównanie zawiera najlepszą i końcową walidację, największe spadki jakości oraz pełną enumerację treningu i walidacji dla `best.pt` i `last.pt`, ze skutecznością każdego bitu. Ta kontrola nie uruchamia ponownie testów końcowych. Enumeracja waży trójki równomiernie, więc może dawać inne liczby niż walidacja epizodowa podczas treningu.

Jeśli większy LR poprawi uczenie brakującego bitu, następny eksperyment może badać moment redukcji LR zależny od walidacji. Jeśli nie pomoże, trzeba zbadać reprezentację i uczenie najstarszego bitu. Pięć wybranych słabych ziaren służy diagnostyce; wynik nie stanowi nowej bezstronnej średniej jakości ani automatycznej zgody na przejście do connectome. Kontekst: [analiza zakończonej serii](wyniki_poznej_stabilizacji.md).
