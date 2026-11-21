# Diagnostyka przed checkpointem prezentacyjnym

> **Protokół zakończonej pierwszej diagnostyki.** Po 300 krokach exact wyniosło 50%;
> następna, również ukończona kontynuacja zaliczyła zapamiętanie po 575 krokach (32/32).
> [Końcowe wyniki](wyniki_connectome.md) · [Obowiązujący dalszy plan](dalszy_plan.md).
> Zachowane komendy dokumentują eksperyment; nie są poleceniem kolejnego treningu.

Decyzja użytkownika z 21 listopada 2026: diagnostykę wykonujemy **przed prezentacją**, aby kolejnym
planowanym etapem po niej był dłuższy trening całego connectomu. Wynik diagnostyki ma uzasadnić ustawienia
i budżet; nie gwarantujemy, że obecne ustawienia okażą się wystarczające.

## Punkt startowy i cel

Pilotaż v2 ukończył 200 kroków. Końcowa walidacja: exact 1,6655%, BCE 0,692623; najlepsza exact 3,6752%
w kroku 125. Technicznie pełny graf działa, ale jakość pozostaje bliska losowej. Kalibracja przed pilotażem
wskazywała znacznie słabszy wpływ ekranu niż stanu nóg; trzeba zmierzyć to również po treningu.

Nowa procedura `experiments.connectome_diagnostics` czyta **last.pt po kroku 200**, sprawdza zgodność
konfiguracji, wyniku i grafu oraz zapisuje hashe plików rodzica. Tworzy oddzielny eksperyment
w `runs/connectome_diagnostics_v1/`. Oryginalne pliki pilotażu pozostają niezmienione.
Jawna gałąź przyjmuje starszy hash kodu rodzica, natomiast wznowienie samej diagnostyki wymaga identycznego
kodu, rodzica, danych i parametrów. Dodanie modułu zmienia hash projektu: nie uruchamiaj ponownie ukończonego
pilotażu pod jego starym katalogiem ani nie omijaj kontroli hashy.

## Zakres wykonanej próby

1. Na 64 unikalnych przykładach **train**, rozłącznych ze zbiorem dopasowania: wyjścia oryginalne,
   po przetasowaniu ekranów i po przetasowaniu stanów nóg. Raport zawiera zmianę logitów każdego bitu,
   stratę i poprawność, a także odsetek rzeczywiście zmienionych wejść. Przetasowania są interwencją
   przy zachowaniu pierwotnych celów, nie nowymi poprawnie etykietowanymi przykładami arytmetycznymi.
2. Gradient średniej BCE przed clippingiem: norma i RMS dla każdej grupy parametrów, względna norma
   wobec parametrów, RMS gradientu względem ekranu i stanu. Pomiary są opisowe: różne skale wejść
   i różne liczby parametrów nie pozwalają uznać jednego stosunku za dowód przyczyny problemu.
3. Dopasowanie **32 stałych przykładów train: 4 stany × 8 instrukcji**, w tym cztery dodawania
   i cztery odejmowania. Oba wejścia powtarzają się w różnych kombinacjach, wszystkie bity wejściowego
   stanu oraz celu przyjmują obie wartości. Lista jest ustalona przed oceną modelu i zapisana w protokole.
4. Te same pomiary wejść i gradientów po dopasowaniu. Zbiór 64 przykładów jest tylko dodatkową
   diagnostyką treningową; nie zastępuje walidacji ani testów generalizacji.

Cały czas używamy **pełnego grafu 166 700 neuronów i 25 582 938 krawędzi**. Mniejszy jest zbiór przykładów,
nie connectome. Pozostają model Rate/CSR, binary/teacher/reset, osiem aktualizacji wewnętrznych oraz
indywidualne synapsy zamrożone. Kopiujemy wagi i stan AdamW z końca pilotażu: LR 0,003, decay 0,05,
clip 1. Gain zaczyna od wartości zapisanej w modelu (~7,685), nie od ponownej inicjalizacji 8.

Limit: **300 aktualizacji** po 32 instrukcje. Ocena stałego zbioru co 25, checkpoint co 5.
Wcześniejsze zakończenie po trzech kolejnych ocenach z exact ≥95% (dla 32 przykładów co najmniej 31/32).
Nie ma automatycznego wydłużania, strojenia ani uruchamiania długiego treningu. Po pięciu aktualizacjach
program podaje szacunek pozostałego czasu samych aktualizacji. Wczytanie grafu, diagnostyka, oceny i przerwy
są dodatkowym kosztem. Nadzorca zatrzymuje proces po 900 s bez postępu.

## Historyczna komenda uruchomienia

Podłącz laptop do zasilacza. Uruchom tylko jedną kopię:

```bash
cd /home/patryk-mikos/PycharmProjects/Intelligent-fly
source /home/patryk-mikos/.miniforge3/etc/profile.d/conda.sh
conda activate base

systemd-inhibit \
  --what=sleep:idle:handle-lid-switch \
  --mode=block \
  --why="Diagnostyka connectomu przed checkpointem" \
  python -u -m experiments.connectome_diagnostics \
  --device cuda \
  --root runs/connectome_diagnostics_v1 \
  --steps 300
```

Nie trzeba pobierać danych ani instalować nowych zależności. `systemd-inhibit` blokuje standardowe usypianie
na czas procesu. Pozostaw terminal otwarty. `Ctrl+C` zatrzymuje pracownika; ponowne wykonanie **tej samej
komendy** wznawia od ostatniego zapisu (maksymalnie cztery ukończone kroki do powtórzenia).
Przerwanie samej diagnostyki wejść może wymagać powtórzenia tego etapu. Nie zmieniaj kodu ani argumentów
między zatrzymaniem i wznowieniem; inny protokół wymaga nowego `--root`.

## Wyniki i decyzja o dalszym treningu

- `report.md`, `results.json`: końcowy wynik, przyczyna zatrzymania, porównanie początku i końca.
- `inputs_before.json`, `inputs_after.json`: wpływ wejść, gradienty, dynamika.
- `history.json`: poprawność i strata stałego zbioru co 25 aktualizacji.
- `timing.json`: zmierzony koszt pierwszych pięciu aktualizacji.
- `suite.json`: pochodzenie, hashe, dokładne przykłady i protokół.
- `last.pt`: stan modelu i AdamW umożliwiający wznowienie; `activity.json`: bieżący etap.

`diagnostic_complete` oznacza ukończenie diagnostyki, nie sukces uczenia. `memorization_passed=true`
potwierdza dopasowanie niewielkiego zbioru w tej konfiguracji. Nie dowodzi generalizacji, powtarzalności
ani przewagi anatomii. `false` oznacza brak utrzymanej wysokiej poprawności w ustalonym limicie,
nie niemożliwość nauczenia modelu.

Po analizie przygotowujemy checkpoint prezentacyjny, następnie konfigurację dłuższego treningu pełnego
grafu. Nie używamy gałęzi dopasowanej do 32 przykładów jako startu głównego treningu. O wyborze świeżej
inicjalizacji lub jawnej kontynuacji oryginalnego pilotażu zdecydujemy po wynikach. Jeśli diagnostyka
wykaże blokadę przepływu sygnału lub uczenia, trzeba ją rozwiązać przed kosztowną serią.

## Sprawdzenie implementacji i czas

Przed przekazaniem komendy: pełny zestaw **140 testów CPU zaliczonych, 5 CUDA pominiętych w izolacji**.
Osobno **15 testów zaliczonych z dostępem do GPU** (diagnostyka, CSR i nadzorca), w tym porównanie gradientów,
dokładne wznowienie stanu modelu/AdamW oraz niezmienność plików rodzica.

Na rzeczywistym pełnym grafie wykonano diagnostykę wejść i pięć aktualizacji, następnie w nowym procesie
pod nadzorcą wznowiono od 5 do 10. Zapis techniczny: `runs/connectome_diagnostics_smoke/`.
Typowa aktualizacja 32 przykładów trwała około **0,38 s** (pierwsza po wczytaniu 0,49–0,80 s).
300 aktualizacji oznacza około 2 minut samego uczenia; z wczytaniem grafu, ocenami i diagnostyką
rezerwujemy **5–15 minut**. To pomiar dla tej próby, nie nowy szacunek pełnego treningu z batchem 1024 instrukcji.
Wcześniejsze 1–2 h było ostrożnym szacunkiem sprzed pomiaru. Domyślny katalog właściwej diagnostyki
pozostaje do uruchomienia przez użytkownika; test dziesięciu aktualizacji nie jest jej końcowym wynikiem.
