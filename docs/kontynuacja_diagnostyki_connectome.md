# Dokończenie krótkiej diagnostyki przed długim treningiem

> **Eksperyment ukończony.** Kontynuacja zakończona w kroku 575: exact 100%, BCE 0,047972;
> próg trzech kolejnych ocen ≥95% zaliczony. Pełny batch: 12,59 s przy porcji 32 i 81,28 s przy 128,
> zgodność gradientów potwierdzona. [Analiza](wyniki_connectome.md) · [Dalszy plan](dalszy_plan.md).
> Poniższe instrukcje i szacunki zachowują protokół sprzed uruchomienia. Nie trzeba ich ponawiać.

Stan 21 listopada 2026: pierwsza diagnostyka ukończyła 300 aktualizacji na 32 stałych przykładach
całego connectomu. Exact wzrosło z 0% do 50%, BCE spadła z 0,69220 do 0,30271 i nadal malała pod koniec.
Wpływ ekranu oraz gradient jego parametrów wzrosły; ścieżka uczenia działa. Próg 31/32 poprawnych
odpowiedzi przez trzy oceny nie został osiągnięty. Osobne 64 przykłady diagnostyczne nie wykazały
poprawy exact, a strata wzrosła: dopasowanie małego zbioru nie oznacza generalizacji.

Użytkownik zatwierdził **jedno ograniczone przedłużenie i pomiar kosztu**. Nie uruchamiamy długiego treningu
automatycznie. Po wynikach przygotowujemy ustawienia/budżet i checkpoint prezentacyjny; długi trening
całego connectomu pozostaje następnym planowanym etapem po prezentacji.

## Zakres wykonanej próby

1. **Pomiar pełnego batcha:** 64 epizody × 16 instrukcji = 1024 instrukcje na aktualizację,
   z akumulacją gradientu w porcjach 32 i 128. Każdy wariant zaczyna z tych samych wag i stanu AdamW
   oryginalnego pilotażu po 200 krokach, dostaje identyczną sekwencję batchy train i wykonuje
   jedną rozgrzewkę oraz trzy mierzone aktualizacje. Porównujemy gradienty przed clippingiem
   na tym samym początkowym batchu (rtol 1e-4, atol 1e-6). Mediana obejmuje generowanie danych,
   transfer, forward/backward, clipping, AdamW i kontrolę skończoności; rozgrzewka z kopiowaniem
   gradientów na CPU jest wyłączona z mediany. Wynik obejmuje także szczyt pamięci.
   To pomiar kilku aktualizacji, nie gwarancja wydajności po wielu godzinach.
2. **Kontynuacja dopasowania:** kopia modelu i AdamW z ukończonej diagnostyki po kroku 300,
   na dokładnie tych samych 32 przykładach, z tym samym LR 0,003, decay 0,05, clip 1 i porcją 32.
   Limit to **1000 kroków łącznie**, czyli maksymalnie **700 nowych**. Zapis co 5, ocena co 25,
   wcześniejszy stop po trzech ocenach exact ≥95% (31/32). Nie ma kolejnego automatycznego wydłużenia.
3. Powtórzenie pomiaru wejść i gradientów, raport obejmujący postęp **300 → końcowy krok**
   oraz porównanie szybkości pełnego batcha. Brak testów końcowych i automatycznego wyboru ustawień
   na podstawie ich wyników.

Cały graf zachowany. Osobne katalogi i hashe rodziców chronią ukończone eksperymenty.
Nowy moduł jawnie przyjmuje zakończoną diagnostykę ze starszym hashem kodu jako źródło;
wznowienie nowej gałęzi wymaga już identycznego kodu i protokołu. Nie zmieniaj `--steps` w starej komendzie
`connectome_diagnostics` i nie używaj starego katalogu do dalszego uczenia.

## Historyczna komenda uruchomienia

Podłącz zasilacz i pozostaw terminal otwarty. Uruchom tylko jedną kopię:

```bash
cd /home/patryk-mikos/PycharmProjects/Intelligent-fly
source /home/patryk-mikos/.miniforge3/etc/profile.d/conda.sh
conda activate base

systemd-inhibit \
  --what=sleep:idle:handle-lid-switch \
  --mode=block \
  --why="Kontynuacja diagnostyki connectomu" \
  python -u -m experiments.connectome_followup \
  --device cuda \
  --root runs/connectome_followup_v1 \
  --steps 1000
```

Nie trzeba instalować zależności ani pobierać danych. `Ctrl+C` i ponowna identyczna komenda wznawiają
pracę. Ukończony pomiar czasu zostanie odczytany z pliku, bez powtarzania. Jeśli przerwiesz **w trakcie
pomiaru**, powtórzy się cały etap pomiarowy. Trening wznawia się od ostatniego checkpointu co 5 kroków;
maksymalnie cztery ukończone aktualizacje do powtórzenia. Przerwana diagnostyka wejść może być wykonana ponownie.
Nadzorca wymusza zatrzymanie pracownika po 900 s bez zmiany postępu. Blokada `systemd-inhibit` ogranicza
ryzyko ponownego uśpienia laptopa po zamknięciu pokrywy.

## Czas i pliki wynikowe

Planowany czas całości: **około 15–25 minut**, zależnie od aktualnej wydajności GPU i wczytywania grafu.
Samo 700 dodatkowych aktualizacji małego zbioru to około **5 minut** przy zmierzonych 0,41 s/krok.
Pomiar porcji 128 może zająć około 5–6 minut przy wcześniejszych 81 s/pełny krok, dodatkowo wariant 32,
wczytanie grafu oraz diagnostyka. Komunikaty pokażą rzeczywisty czas każdej pełnej aktualizacji.
Wcześniejsze 5–15 minut dotyczyło samej krótkiej kontynuacji; tutaj dochodzi porównanie obu porcji.

Wyniki:

- `runs/connectome_followup_v1/report.md` — wspólny raport do analizy;
- `benchmark.json` — próbki czasu, pamięć, zgodność gradientów, rozmiar pełnego batcha i środowisko;
- `fit/results.json`, `fit/history.json` — kontynuacja; historia zachowuje też kroki 0–300;
- `fit/inputs_before.json` — pomiar modelu po 300 krokach, przed nową kontynuacją;
- `fit/inputs_after.json` — pomiar po jej zakończeniu;
- `fit/last.pt` — checkpoint nowej gałęzi; `fit/activity.json` — postęp treningu;
- `suite.json` oraz `fit/suite.json` — zamknięte protokoły i pochodzenie wyników.

`memorization_passed=true` potwierdza dopasowanie tego małego zbioru. Nadal potrzebujemy długiego treningu
i osobnej oceny generalizacji. `false` oznacza brak progu w limicie, nie niemożliwość uczenia; wtedy
analizujemy końcówkę przebiegu i błędy zamiast automatycznie wydłużać próbę.
Gałąź dopasowana do 32 przykładów **nie będzie inicjalizacją głównego treningu**.

## Weryfikacja przed przekazaniem komendy

Pełny zestaw: **142 testy zaliczone, 6 CUDA pominiętych w izolacji**. Osobno **18 testów zaliczonych
z dostępem do GPU** (kontynuacja, diagnostyka, CSR, nadzorca), w tym zgodność wag i stanu AdamW
kontynuacji z nieprzerwanym przebiegiem, wznowienie, niezmienność źródła i odrzucanie zmienionego protokołu.
Na rzeczywistym pełnym grafie odczytano źródło po 300 krokach i wykonano pięć aktualizacji do 305,
w osobnym `runs/connectome_followup_smoke/fit/`. Pierwsza strata wyniosła 0,30271, zgodnie z końcem rodzica;
typowy czas aktualizacji wyniósł 0,38 s. Nie uruchomiono pełnego przedłużenia ani pełnego porównania
wydajności 32/128 w katalogu użytkownika — wykona je powyższa komenda.
