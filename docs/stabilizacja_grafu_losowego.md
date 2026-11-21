# Stabilny punkt odniesienia na grafie losowym

> **Dokument historyczny.** Wyniki i instrukcje poniżej dotyczą opisanej, zakończonej serii.
> Stan na 21 listopada 2026: pełny connectome przeszedł diagnostykę zapamiętania;
> plan po prezentacji zaczyna się od przygotowania długiego treningu. [Wyniki](wyniki_connectome.md) · [Dalszy plan](dalszy_plan.md).

Historyczna instrukcja ukończonej serii `random_baseline`; jej komendy nie rozpoczynają etapu connectome.

**Wyniki z 18 listopada 2026:** seria zakończyła się `needs_review`: standardowy Rate ma 96,3% najlepszej
walidacji, ale późne załamania; wolniejsza dynamika ma tylko 35,1%. [Analiza i plan kolejnego eksperymentu](analiza_random_baseline.md).
Komendy poniżej dotyczą zamkniętej serii. **Ówczesna następna procedura (również już ukończona):**
[późna stabilizacja LR i instrukcja od nowego terminala](pozna_stabilizacja.md).

**Decyzja z 17 listopada 2026: z connectome czekamy na poprawny punkt odniesienia na grafie losowym.** Nowa procedura bada binary, długość treningu i stabilność dynamiki. Po udanym wyborze potwierdza ustawienia na drugim grafie i nowym podziale danych. Nie importuje ani nie trenuje connectome.

## Uruchomienie

W terminalu, z katalogu repozytorium i w tym samym środowisku Python z CUDA co poprzednio:

```bash
python -m experiments.random_baseline --device cuda
```

Wyniki powstaną w `runs/random_baseline/`. Poprzednia seria `runs/preconnectome/` pozostaje historycznym źródłem porównania. Nowe treningi startują od początku; nie zmieniamy budżetu istniejących checkpointów.

Ponowne uruchomienie **tej samej komendy** pomija ukończone biegi i wznawia przerwany od ostatniego zapisanego checkpointu, zapisywanego co 100 kroków. Zachowaj tę samą wersję kodu, konfigurację i katalog; nie uruchamiaj dwóch kopii procedury do tego samego katalogu.

Podgląd ustawień bez treningu i tworzenia plików:

```bash
python -m experiments.random_baseline --device cuda --dry-run
```

## Etapy wykonywane automatycznie

1. **Pięć treningów Rate binary po 20 000 kroków.** Stały LR 0,003, AdamW z weight decay 0,05, reset stanu, ten sam graf i podział co poprzedni eksperyment binary. Raport zestawi walidację w połowie budżetu i na końcu oraz najlepszy checkpoint.
2. **Warunkowo pięć treningów z wolniejszą dynamiką.** Jeśli wystąpią późne załamania lub duża utrata jakości względem najlepszego checkpointu, skrypt zmniejszy LR gain, alpha, bias i b_out dziesięciokrotnie. LR wejścia i odczytu v pozostaje 0,003; b_out, jako bias wyjściowy, należy w implementacji do grupy dynamiki. Budżet, kodowanie, graf i podział pozostają takie same. Jeśli problemem jest wyłącznie niski, ale stabilny wynik, skrypt zatrzyma się do analizy zamiast automatycznie spowalniać uczenie. Zmiana LR wpływa też na skumulowane działanie AdamW.
3. **Wybór wyłącznie na walidacji.** Wariant musi spełniać wszystkie warunki poniżej. Jeśli żaden ich nie spełnia, procedura kończy się raportem `needs_review`, bez kosztownych potwierdzeń i testów końcowych. Wyboru nie zmienia się po obejrzeniu testów.
4. **Potwierdzenie wybranego wariantu:** po pięć treningów na `graph.seed=1` i na `task.split_seed=2`, zmieniając jeden czynnik naraz. Dodatkowo pięć GRU na binary, także po 20 000 kroków, z ustalonym cosine i bez weight decay. Jest to punkt odniesienia, nie identyczny optymalizator dla obu architektur.
5. **Końcowa ewaluacja i raport:** nowe pary, nowe X, nowe stany, pełna enumeracja trójek dla Rate, błędy bitów i samodzielne wykonanie sekwencji. Oceniany jest checkpoint wybrany na walidacji, a nie najlepszy na testach. Nieudane potwierdzenie nie uruchamia kolejnego strojenia.

Łącznie: **5 lub 10 treningów**, jeśli etap wyboru nie przejdzie; **20 lub 25**, jeśli zostaną wykonane potwierdzenia. Nie ma automatycznej, nieograniczonej pętli szukania dobrego wyniku.

## Warunki ustalone przed nową serią

Wszystkie pięć ziaren pozostaje w ocenie. Progi jakości walidacyjnej: średnia dokładność całej liczby ≥ **75%**, najgorsze ziarno ≥ **50%**, odchylenie standardowe ≤ **15 pp**.

Dodatkowo w każdym ziarnie:

- W ostatnich 20% treningu największy spadek od wcześniejszego maksimum w tym oknie nie może przekroczyć **20 pp**.
- Różnica między najlepszą i ostatnią walidacją nie może przekroczyć **10 pp**.
- Wymagany jest pełny budżet co najmniej 20 000 kroków, komplet ocen i skończona telemetria; zapisane awarie wymagają analizy. Dla Rate wyjścia muszą być osiągalne z obu wejść.

Te warunki dotyczą także serii potwierdzających i GRU. Po zamknięciu wyboru te same progi średniej, minimum i SD stosujemy do testów par, X i stanów każdego ocenianego wariantu. Słabe testy blokują gotowość, ale nie wpływają na wybór hiperparametrów. Nowy podział 2 potwierdza przenoszenie ustawień, nie całkowicie nową dziedzinę danych.

`random_baseline_ready` oznacza zaliczenie powyższych roboczych kryteriów. Nie oznacza 99% skuteczności, dowodu przewagi biologicznej struktury ani bezbłędnego demonstratora. Rollout jest raportowany osobno i nie stanowi warunku tej bramki. Wczesne załamania są zapisywane w JSON, ale stabilność końcową oceniamy w ustalonym ostatnim oknie. Pomiary co 100 kroków nie obejmują wszystkich zdarzeń pomiędzy nimi.

## Czas i zasoby

Na podstawie poprzednich pomiarów RTX 4050 Laptop GPU:

| Zakres | Szacowany czas treningów |
|---|---:|
| Pięć bazowych Rate binary | około 2 godz. 45 min |
| Dodatkowa ablacja dynamiki | kolejne około 2 godz. 45 min |
| Potwierdzenia na drugim grafie i podziale | kolejne około 5 godz. 30 min |
| GRU i końcowa ewaluacja | dodatkowy czas, zależny od sprzętu |

Na pełną serię z potwierdzeniami warto zarezerwować **około 8–12 godzin**. Jeśli wybór się nie powiedzie, skrypt zakończy się wcześniej. To oszacowanie, nie gwarantowany czas.

Tylko wybór i analiza stabilności, bez potwierdzeń:

```bash
python -m experiments.random_baseline --device cuda --stage train
```

Późniejsze uruchomienie komendy domyślnej dopisze potwierdzenia, jeśli wybrano poprawny wariant; nie powtarza ukończonych treningów. Przy braku pamięci rozpocznij osobną serię:

```bash
python -m experiments.random_baseline --device cuda --root runs/random_baseline_mb64 --microbatch 64
```

## Gdzie odczytać wynik

- `runs/random_baseline/report.md` — wszystkie ziarna, jakość i stabilność, testy oraz zalecany dalszy krok.
- `runs/random_baseline/readiness.json` — komplet warunków i metryk, w tym enumeracja i rollout.
- `runs/random_baseline/selection.json` — zamknięty wybór na walidacji, także gdy żaden wariant nie przeszedł.
- `runs/random_baseline/suite.json` — ustawienia, progi i identyfikator kodu.
- Katalogi ziaren — krzywe, telemetria, checkpointy i ewaluacje.

Raport powstaje po etapie wyboru i jest aktualizowany po końcowej ewaluacji. W trakcie treningów postęp widać w terminalu i CSV. `needs_review` jest poprawnym wynikiem eksperymentu; skrypt nie zgłasza go jako awarii programu. `awaiting_confirmation` oznacza, że zakończono tylko etap wyboru.

Nowy moduł zmienia zbiorczy hash kodu projektu. Oryginalne wyniki poprzedniej serii pozostają ważne dla zapisanej tam wersji; starego `preconnectome --stage all` nie należy teraz używać do kontynuowania tej zamkniętej serii.
