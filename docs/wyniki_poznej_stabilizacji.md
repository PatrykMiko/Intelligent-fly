# Wyniki późnej stabilizacji i potwierdzeń

> **Dokument historyczny.** Wyniki i instrukcje poniżej dotyczą opisanej, zakończonej serii.
> Stan na 21 listopada 2026: pełny connectome przeszedł diagnostykę zapamiętania;
> plan po prezentacji zaczyna się od przygotowania długiego treningu. [Wyniki](wyniki_connectome.md) · [Dalszy plan](dalszy_plan.md).

Historyczna analiza serii `late_stabilization`. Kontrola słabych ziaren i późniejsze potwierdzenia zostały już zakończone.

**19 listopada 2026. Późne obniżenie LR stabilizuje nauczony model, ale procedura 20k + 5k nie daje jeszcze powtarzalnej jakości na drugim grafie i nowym podziale. Status `needs_review` jest prawidłowy. Zgodnie z ustaleniem pozostajemy na grafie losowym.**

Źródła: [raport serii](../runs/late_stabilization/report.md), [wyniki i warunki](../runs/late_stabilization/readiness.json), logi treningów oraz dodatkowa [enumeracja zbiorów treningowych i walidacyjnych](diagnostics/late_stabilization_train_2026-11-19.json). Dokładności dotyczą całej sześciobitowej liczby; ± to odchylenie standardowe między pięcioma treningami.

## Kompletność

Zakończono 35 przebiegów zapisanych w tej serii: 10 kontynuacji do wyboru LR, 10 treningów przygotowujących potwierdzenia, 10 ich kontynuacji i 5 GRU. Wykonano 20 końcowych ewaluacji najlepszych checkpointów. Nie ma zapisanych awarii. Suma czasów treningu wynosi 8 godz. 28 min, bez całego czasu końcowej ewaluacji i organizacji serii; nie obejmuje wcześniejszego uczenia rodziców głównego porównania.

Odtworzenie ocen z CSV i telemetrii jest zgodne z raportem. Sprawdzono zgodność hashy wszystkich 20 ocenianych checkpointów oraz identyfikatorów kodu, grafu i kroków ewaluacji. Dodatkowa diagnostyka była tylko odczytem i oceną istniejących modeli na CPU; nie wykonano nowych treningów.

## Co zadziałało

W głównym porównaniu obie gałęzie zaczynały od tych samych checkpointów po 20k kroków, z tym samym stanem AdamW i RNG. LR 0,003 dawał najlepszą walidację 97,6% ± 1,6 pp, lecz największy spadek podczas dodatkowej fazy wyniósł 89,0 pp, a średnia końcowa tylko 89,2%.

Przy LR 0,0003 najlepsza walidacja wyniosła **96,5% ± 2,3 pp**, średnia końcowa **95,7%**, a największy spadek tylko **2,5 pp**. Wybrano ten wariant zgodnie z ustalonymi kryteriami. Wynik wspiera stosowanie mniejszego LR do stabilizacji modelu, który już nauczył się zadania; nie dowodzi skuteczności redukcji po jednakowej liczbie kroków dla wszystkich inicjalizacji.

## Testy po zamknięciu wyboru

| Wariant | Nowe pary | Nowe X | Nowe stany | Cały epizod bez błędu |
|---|---:|---:|---:|---:|
| Rate, graf 0 i podział 0 | **95,5% ± 2,7 pp** | 94,7% ± 3,2 pp | 92,6% ± 4,0 pp | 50,0% |
| Rate, graf 1 | **77,1% ± 28,1 pp** | 78,5% ± 24,1 pp | 75,8% ± 26,0 pp | 41,0% |
| Rate, podział 2 | **62,4% ± 32,8 pp** | 66,9% ± 27,7 pp | 64,0% ± 28,3 pp | 27,8% |
| GRU, graf nie dotyczy, podział 0 | **98,8% ± 0,4 pp** | 98,6% ± 0,6 pp | 97,5% ± 0,4 pp | 82,3% |

Wszystkie warianty mają kodowanie binary. GRU jest punktem odniesienia na podstawowym podziale, nie dodatkowym potwierdzeniem na podziale 2. Pełna enumeracja testowych trójek Rate daje podobne wyniki do ewaluacji epizodów, więc problem nie znika po usunięciu losowego próbkowania. Rollout obejmuje wszystkie 16 instrukcji, także wypełniacze podziału; nie jest identyczną metryką jak maskowany test pojedynczych kroków.

![Wyniki poszczególnych ziaren i diagnostyka treningu](figures/late_stabilization_2026-11-19.png)

## Dlaczego potwierdzenia nie przeszły

**Stabilność przeszły wszystkie kontynuacje z niższym LR. Nie przeszła powtarzalność jakości.** Na grafie 1 trzy ziarna osiągają około 94–100% na teście par, a dwa tylko 44–49%. Na podziale 2 dwa osiągają około 97–99%, a trzy 34–45%. Nie wolno usuwać tych słabszych przebiegów ze średniej.

Słabe modele miały problemy już przed obniżeniem LR. W części przygotowawczej do 20k kroków najlepsza walidacja słabych ziaren grafu 1 nie przekraczała 44,2%, a słabych ziaren podziału 2 około 50,4%. Nie utraciły więc wyłącznie dobrego rozwiązania po zmianie LR.

Aby odróżnić problem uczenia od samej generalizacji, oceniono wszystkie dozwolone trójki treningowe i walidacyjne na 15 wybranych checkpointach Rate. Wyniki pięciu słabych modeli:

| Model | Pełny trening | Pełna walidacja | Główne błędy w treningu |
|---|---:|---:|---|
| Graf 1, seed 1 | 79,0% | 51,2% | bit 5 |
| Graf 1, seed 2 | 77,1% | 51,8% | bity 4 i 5 |
| Podział 2, seed 0 | 49,7% | 49,1% | głównie bit 5 |
| Podział 2, seed 2 | 55,3% | 36,0% | bit 5 |
| Podział 2, seed 3 | 55,2% | 37,5% | bit 5 |

To jednostajna enumeracja trójek, dlatego liczby mogą różnić się od walidacji epizodowej użytej do wyboru checkpointu. W dobrych przebiegach trening jest rozwiązany praktycznie bezbłędnie. W słabych pozostaje zarówno niedouczenie, jak i — w części z nich — luka między treningiem i walidacją. Nie wystarczy powiedzieć, że modele tylko przeuczają się, ani że większy gain automatycznie je naprawi: gain słabych modeli także osiąga duże wartości.

Najstarszy bit koduje wartość 32 i wymaga zależności obejmujących również niższe bity. Sama koncentracja błędów w bicie 5 nie identyfikuje jeszcze konkretnego błędu przeniesienia, reprezentacji lub optymalizacji. Na każdym z badanych grafów i podziałów istnieją również udane ziarna, więc nie wykazano niemożliwości rozwiązania zadania przez daną strukturę.

## Następny krok

**Aktualizacja po kontroli:** pięć kontynuacji przy LR 0,003 jest już ukończonych. Cztery przypadki wyraźnie się poprawiły, jeden pozostał słaby; większy LR nadal powoduje duże chwilowe spadki. [Analiza kontroli i aktualny plan](kontrola_slabych_ziaren.md). Poniżej zachowano uzasadnienie tego eksperymentu sprzed jego wykonania.

**Nie powtarzać teraz całej wielogodzinnej serii.** Najpierw sprawdzić brakującą kontrolę dla słabych potwierdzeń: kontynuację ich zapisanych `warmup_* / seed* / last.pt` po 20k kroków przez kolejne 5k **bez obniżenia LR**, czyli przy 0,003. Odpowiadające kontynuacje przy 0,0003 już mamy. Zachowanie rodziców, stanu AdamW i RNG umożliwia bezpośrednie porównanie.

Diagnostycznie objąć pięć ziaren wskazanych niską walidacją: graf 1, seeds 1 i 2 oraz podział 2, seeds 0, 2 i 3. Dobór tych przypadków służy rozpoznaniu mechanizmu, a nie uzyskaniu nowej, bezstronnej średniej jakości modelu. To 25 tys. dodatkowych aktualizacji, szacunkowo **45–60 minut treningu plus diagnostyka**, zamiast ponownego uczenia całej serii. Kontrola została już wykonana; poniższy plan zachowuje uzasadnienie historyczne: [komendy kontroli słabych ziaren](kontrola_slabych_ziaren.md).

Jeżeli utrzymanie większego LR pomoże opanować brakujący bit, warto zbadać redukcję LR zależną od osiągniętej jakości walidacyjnej, z ustalonym limitem budżetu, zamiast redukcji zawsze po 20k kroków. Jeśli nie pomoże, następny test powinien dotyczyć uczenia najstarszego bitu i reprezentacji, a nie automatycznego wydłużania wszystkich treningów. Żaden z tych mechanizmów nie został jeszcze potwierdzony.

Dotychczasowe grafy i podziały stają się materiałem rozwojowym po tej analizie. Końcowe potwierdzenie zmienionej procedury powinno objąć z góry wybrane nowe grafy/podziały i wszystkie ziarna; nie używać obejrzanych testów do wyboru hiperparametrów. Ustalone kryteria gotowości pozostają bez zmian.

**Stan projektu:** mamy działający, stabilny Rate binary na bazowym ustawieniu i wiemy, że obniżenie LR pomaga zachować jego jakość. Nie mamy jeszcze procedury, która niezawodnie doprowadza różne inicjalizacje do tego etapu. To obecna przeszkoda przed connectome.
