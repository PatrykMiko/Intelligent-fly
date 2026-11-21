# Późna stabilizacja przed connectome

> **Dokument historyczny.** Wyniki i instrukcje poniżej dotyczą opisanej, zakończonej serii.
> Stan na 21 listopada 2026: pełny connectome przeszedł diagnostykę zapamiętania;
> plan po prezentacji zaczyna się od przygotowania długiego treningu. [Wyniki](wyniki_connectome.md) · [Dalszy plan](dalszy_plan.md).

Historyczna instrukcja ukończonej serii `late_stabilization`; jej komendy nie rozpoczynają etapu connectome.

**Seria ukończona 19 listopada 2026:** status `needs_review`. Późne obniżenie LR stabilizuje modele,
ale część potwierdzeń nie osiąga wymaganej jakości. [Analiza wyników i następny test diagnostyczny](wyniki_poznej_stabilizacji.md).
Poniższe komendy dotyczą tej zamkniętej serii, nie nowego testu.

**Procedura przygotowana 18 listopada 2026.** Porównujemy dwie kontynuacje pięciu istniejących modeli Rate binary po 20 000 kroków. Jeśli uzyskamy stabilny punkt odniesienia, potwierdzamy go na drugim grafie losowym i nowym podziale danych. Connectome pozostaje poza tą procedurą.

## Komendy w nowym terminalu

Wejdź do projektu i aktywuj istniejące środowisko Miniforge:

```bash
cd /home/patryk-mikos/PycharmProjects/Intelligent-fly
source /home/patryk-mikos/.miniforge3/etc/profile.d/conda.sh
conda activate base
```

Sprawdź GPU:

```bash
python -c "import sys, torch; print('Python:', sys.executable); print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'BRAK GPU')"
```

Kontynuuj po uzyskaniu `CUDA: True` i nazwy karty NVIDIA. Jeśli wyjdzie `False`, najpierw sprawdź środowisko i sterownik; nie uruchamiaj długiej serii na CPU.

Uruchom pełną procedurę:

```bash
python -m experiments.late_stabilization --device cuda
```

Po zakończeniu odczytaj raport:

```bash
cat runs/late_stabilization/report.md
```

Laptop powinien być podłączony do zasilania. Wyłącz usypianie i pozostaw terminal otwarty. Nie zmieniaj kodu, konfiguracji ani środowiska w trakcie serii.

## Co wykona skrypt

1. Sprawdzi pięć ukończonych rodziców w `runs/random_baseline/rate_binary20k/seed0..4/last.pt`: konfiguracje, krok, wyniki, format checkpointu i hash grafu. Zapisze hashe plików rodzicielskich w nowym manifeście.
2. Dla każdego rodzica utworzy **dwie osobne gałęzie**, z identycznymi wagami, stanem AdamW i stanami generatorów losowych. Pierwsza wykona 5000 dodatkowych kroków przy LR 0,003; druga przy LR 0,0003 dla wszystkich grup parametrów. Clipping, weight decay, graf, kodowanie i podział pozostają takie same. Liczba wątków CPU jest jawnie przejęta ze środowiska rodzica.
3. Porówna pięć ziaren każdego wariantu wyłącznie na walidacji. Jeśli żaden nie spełnia jakości i stabilności, zapisze `needs_review` i zakończy pracę. Nie zwiększa sam budżetu i nie uruchamia kolejnych wariantów.
4. Jeśli wybrano wariant, wykona **potwierdzenia**: pięć treningów na grafie 1 i pięć na podziale 2. Każdy zaczyna od zera, najpierw 20k kroków przy LR 0,003, potem 5k przy wybranym LR. Zmienia się jeden czynnik naraz; nowe grafy i podziały nie dziedziczą wag z pierwotnego grafu i podziału.
5. Wytrenuje pięć GRU na binary po 25k kroków, z ustalonym cosine i bez weight decay. Po zamknięciu wyboru oceni wybrany Rate, oba potwierdzenia i GRU na testach nowych par, X i stanów. Doda enumerację trójek dla Rate, dokładności bitów i rollout ze sprzężeniem nóg.

Nie powtarzamy początkowych 20k kroków dla głównego porównania. Potwierdzenia wymagają nowych treningów, ponieważ sprawdzają inne grafy lub podziały.

## Kryteria i wybór checkpointu

Pozostają ustalone wcześniej robocze progi: średnia najlepszej walidacji ≥ 75%, minimum ≥ 50%, SD ≤ 15 pp. W każdym ziarnie wymagamy spadku od wcześniejszego maksimum ≤ 20 pp oraz różnicy best–last ≤ 10 pp.

W Rate okno stabilności obejmuje **całe dodatkowe 5000 kroków wraz z wynikiem rodzicielskiego last.pt w kroku 20 000**. Dzięki temu spadek zaraz po zmianie LR jest widoczny. Przy domyślnym budżecie 25k to ostatnie 20% uczenia. Pomiary są wykonywane co 100 kroków; nie pokazują zdarzeń pomiędzy nimi.

`best.pt` nowej gałęzi wybieramy spośród punktu startowego i nowej fazy. Nie dziedziczymy wcześniejszego najlepszego checkpointu rodzica, np. z kroku 13 800. Osobny `initial.pt` zachowuje dokładny stan startowy gałęzi. Całkowity numer kroku pozostaje zachowany: kontynuacja wykonuje kroki 20 001–25 000.

Po zaliczeniu walidacji wybieramy wariant o wyższej średniej walidacyjnej. Testy nie wpływają na wybór. Potwierdzenia oraz testy muszą również spełnić progi jakości opisane w [procedurze grafu losowego](stabilizacja_grafu_losowego.md). Wynik negatywny nie uruchamia ponownego strojenia na testach.

Zmiana LR wpływa także na skumulowane działanie AdamW. Porównanie sprawdza praktyczny efekt późnego obniżenia LR, a nie izolowany mechanizm gradientu. Zachowanie RNG zapewnia te same planowane strumienie danych, ale bez wymuszania algorytmów deterministycznych nie gwarantuje bitowo identycznych obliczeń na GPU.

## Czas

- Główne porównanie: **10 kontynuacji po 5000 kroków — około 1,5 godziny**.
- Potwierdzenia Rate: dodatkowe **10 treningów po 25k — około 7 godzin**.
- GRU i ewaluacja zajmą dodatkowy czas.

Na całość warto zarezerwować **około 8–10 godzin** na tym samym laptopie. Skrypt zakończy się po pierwszym etapie, jeśli żaden wariant nie przejdzie warunków. Szacunki pochodzą z ukończonych treningów; nie są gwarantowanym czasem.

Można wykonać tylko pierwszy etap:

```bash
python -m experiments.late_stabilization --device cuda --stage train
```

Późniejsze wywołanie komendy domyślnej dokończy potwierdzenia bez powtarzania zakończonych gałęzi. Podgląd i sprawdzenie rodziców bez tworzenia nowej serii:

```bash
python -m experiments.late_stabilization --device cuda --dry-run
```

## Przerwanie i wznowienie

Możesz przerwać przez Ctrl+C. W nowym terminalu aktywuj środowisko i uruchom **tę samą komendę**. Skrypt pominie ukończone biegi i wznowi przerwany od ostatniego checkpointu. Nie zmieniaj `--root`, budżetu ani wersji kodu przy wznawianiu. Nie uruchamiaj równocześnie dwóch kopii w tym samym katalogu.

Wznowienie pozostaje ścisłe: ten sam kod i konfiguracja. Utworzenie gałęzi ze starszego checkpointu jest osobną, jawną operacją z zapisem pochodzenia. Rodzicielskie pliki nie są nadpisywane. Kod obsługi kontynuacji zmienia zbiorczy hash projektu, więc dotychczasowych zamkniętych serii nie wznawiamy starymi komendami.

## Pliki i interpretacja statusu

Nowe wyniki: `runs/late_stabilization/`.

- `suite.json` — zamknięty protokół, hashe rodziców, progi i wersja kodu.
- `selection.json` — porównanie obu gałęzi i wybór na walidacji.
- `report.md`, `readiness.json` — wyniki i niespełnione warunki.
- W każdej gałęzi: `parent.json`, `initial.pt`, `best.pt`, `last.pt`, `graph.npz`, CSV i końcowe wyniki. Checkpointy oraz wyniki zachowują także metadane pochodzenia.

`needs_review` oznacza pozostanie na grafie losowym i analizę niezaliczonych warunków. `awaiting_confirmation` oznacza ukończenie tylko etapu wyboru. `random_baseline_ready` oznacza zaliczenie roboczych warunków i możliwość zaplanowania pilotażu connectome; nie oznacza jeszcze niezawodnej sekwencji arytmetycznej ani biologicznej przewagi. Rollout jest raportowany osobno i nie jest warunkiem bramki.
