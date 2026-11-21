# Uruchomienie eksperymentów przed connectome

> **Dokument historyczny.** Wyniki i instrukcje poniżej dotyczą opisanej, zakończonej serii.
> Stan na 21 listopada 2026: pełny connectome przeszedł diagnostykę zapamiętania;
> plan po prezentacji zaczyna się od przygotowania długiego treningu. [Wyniki](wyniki_connectome.md) · [Dalszy plan](dalszy_plan.md).

Historyczna instrukcja ukończonej serii `preconnectome`. Nie trzeba ponawiać instalacji ani tych treningów na potrzeby obecnego etapu.

Kod jest przygotowany do przeprowadzenia całej procedury na laptopie z GPU. **Poprawę jakości i gotowość do connectome
potwierdzi dopiero raport z pełnych treningów.** Kontrole na małym grafie sprawdzają działanie narzędzi; nie dowodzą przewagi struktury mózgu.

## Instalacja i sprawdzenie GPU

Polecenia uruchamiaj z głównego katalogu tego repozytorium. Skopiuj także nowe pliki `train/`, `graphs/`, `scripts/`,
`experiments/` i konfigurację `rate_stable.yaml`, jeśli przenosisz projekt na drugi komputer.

Linux lub WSL, gdy nie masz jeszcze środowiska:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Przy istniejącym środowisku wystarczy aktywacja i instalacja wymagań. Na Windows możesz używać
`.venv\Scripts\python.exe` zamiast `python` w poniższych komendach; sam proces eksperymentów nie wymaga Bash.

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'BRAK CUDA')"
```

Jeżeli otrzymasz `BRAK CUDA`, zainstaluj wersję PyTorch dobraną do systemu, GPU i sterownika przez
[oficjalny instalator PyTorch](https://pytorch.org/get-started/locally/). Nie instaluj w ciemno innej wersji CUDA.
Ta instrukcja zakłada GPU obsługiwane przez backend CUDA w PyTorch; dla innego sprzętu potrzebne jest dopasowanie środowiska.

## Test przed długimi treningami

```bash
python -m pytest -q
python -m experiments.preconnectome --stage smoke --device cuda
```

`smoke` trenuje przez cztery kroki pięć małych modeli: graf bazowy i cztery grafy kontrolne.
Sprawdza zapis, odczyt grafu i checkpointu, pełną tabelę trójek oraz działanie ze sprzężeniem nóg.
To test wykonania na GPU; niska dokładność po czterech krokach jest oczekiwana.
Wyniki trafiają do `runs/preconnectome/smoke_cuda/`, a status do `smoke.json`.

## Cała procedura

```bash
python -m experiments.preconnectome --stage all --device cuda
```

Skrypt wykonuje kolejno:

1. Test techniczny grafu i jego czterech kontroli.
2. **15 treningów**: stały LR 0,003, cosine 0,003, cosine 0,001; każdy wariant po 5 ziaren i 10 000 kroków.
3. Wybór ustawień **wyłącznie na walidacji**. Wariant musi mieć co najmniej tak dobrą średnią i minimum oraz nie większe sd niż kontrola ze stałym LR.
4. **20 treningów potwierdzających**: wybrane ustawienia na `binary`, innym grafie (`graph.seed=1`), innym podziale (`split_seed=1`)
   oraz GRU jako punkt odniesienia; każdy po 5 ziaren i 10 000 kroków. GRU używa swoich ustawień optymalizatora: Adam, lr 0,003, cosine, hidden 60.
5. Ocenę `best.pt` wybranego na walidacji: 2048 epizodów, wszystkie dozwolone trójki dla Rate, metryki per bit i test ze sprzężeniem przewidzianych nóg.
   Oceniane są wybrany wariant, kontrola stałego LR i cztery serie potwierdzające; testy przegranych kandydatów nie służą do strojenia.
6. Raport w `runs/preconnectome/report.md` i decyzję techniczną w `readiness.json`.

Pełna procedura obejmuje **35 długich treningów**, czyli 350 000 aktualizacji, oraz ewaluację.
Czas zależy od GPU i chłodzenia laptopa; wyników z innego sprzętu nie traktuj jako estymaty czasu.
Log pokazuje postęp co 100 kroków; czas biegu jest zapisywany w `telemetry.csv` i `results.json`.

Nie zmieniaj kodu, konfiguracji ani środowiska podczas serii. `suite.json` zamraża konfigurację i hash kodu,
a `selection.json` wynik wyboru na walidacji. `environment.json` każdego biegu zapisuje wersje bibliotek i sprzęt.

## Przerwanie i wznowienie

Możesz przerwać proces przez Ctrl+C i ponowić **tę samą komendę**:

```bash
python -m experiments.preconnectome --stage all --device cuda
```

Zakończone biegi są pomijane. Przerwany bieg wraca do ostatniego checkpointu, zapisywanego co 100 kroków,
z odtworzonym optymalizatorem, harmonogramem i RNG. Wiersze logu po tym punkcie są usuwane, aby nie dublować pomiarów.
Na CPU test potwierdza identyczne wyniki wznowienia; na GPU operacje równoległe mogą uniemożliwić identyczność bitową.

Pojedynczy bieg można wznowić tak:

```bash
python -m train.train --resume runs/preconnectome/rate_const10k/seed0
```

Zachowaj oryginalny katalog i konfigurację. Nie ma automatycznej zmiany liczby kroków przy wznawianiu cosine.
Historyczne checkpointy bez stanu optymalizatora służą do ewaluacji, nie do dokładnego wznowienia.

Jeśli GPU zgłosi brak pamięci, uruchom **nową serię** z mniejszą porcją instrukcji:

```bash
python -m experiments.preconnectome --stage all --device cuda --root runs/preconnectome_mb64 --microbatch 64
```

To zachowuje batch 64 epizodów i akumuluje ważone gradienty, ograniczając aktywacje przechowywane jednocześnie.
Przy kolejnych wywołaniach tej serii zachowaj te same `--root` i `--microbatch`.
NaN/Inf zatrzymują trening, pozostawiają ostatni poprawny checkpoint i zapisują `failure.json`; skrypt nie udaje wtedy udanego przebiegu.

## Interpretacja raportu

`ready_for_connectome_data` oznacza spełnienie roboczej bramki: pełny budżet, wszystkie ziarna, działające kontrole,
osiągalne wyjścia, brak zapisanych awarii oraz stabilność na grafie podstawowym, drugim grafie i drugim podziale.
Progi ustalone przed serią: średnia walidacyjna ≥ 0,75, minimum ≥ 0,50, odchylenie standardowe ≤ 0,15.
To kryteria organizujące kolejny etap, nie test istotności i nie dowód biologicznej przewagi.

`needs_review` wskazuje niespełnione warunki. Nie odrzucaj słabych ziaren ani nie poprawiaj progów po zobaczeniu testów.
Wtedy kolejną próbą jest analiza telemetrii oraz kontrolowana ablacja LR parametrów dynamiki, dostępna przez
`train.gain_lr_scale` i `train.dynamics_lr_scale`. `model.train_gain=false` umożliwia osobny eksperyment ze stałym gain.
Takie rozszerzenie wymaga nowej serii i nowego wyboru wyłącznie na walidacji.

Raport pokazuje średnie, rozrzut i minimum; `best_evaluation.json` zawiera także pełną tabelę trójek i metryki rollout.
`test_x` na `onehot_signed` jest kontrolą ograniczenia kodowania. Uogólnianie na nowe X oceniaj na `rate_confirm_binary`.
Wynik „cały epizod ze sprzężeniem” wymaga poprawności wszystkich instrukcji, także wypełniaczy podziału — nie jest tą samą metryką co maskowane `exact`.

Do dalszej pracy przekaż `report.md`, `readiness.json` i ewentualne `failure.json`. Na tej podstawie można rozstrzygnąć,
czy pozostał problem dynamiki, czy przechodzimy do danych connectome. Dane biologiczne, licencja i mapowanie ról wymagają osobnego potwierdzenia.

## Dodatkowe narzędzia

```bash
python -m scripts.inspect_graph --config experiments/configs/rate_stable.yaml
python -m scripts.summarize_runs runs/preconnectome --checkpoint best --bits
python -m scripts.eval_checkpoints "runs/preconnectome/rate_cos10k/seed*" --episodes 2048 --exhaustive --rollout --save
```

Ostatniej komendy używaj dla wariantu wskazanego w `selection.json`, po zamknięciu strojenia.
`--checkpoint best` nie podstawia wyników ostatniego kroku, jeśli nie ma oceny najlepszego checkpointu.
Narzędzia odrzucają agregację różnych protokołów w obrębie jednej serii.

Graf można wczytać z własnego, zweryfikowanego `GraphSpec` w formacie NPZ v2:

```yaml
model:
  name: rate
  reset_each_step: true
  inner_steps: 8
  graph:
    kind: npz
    path: data/podgraf.npz
    control: none
```

Każdy nowy bieg zapisuje własny `graph.npz`, jego hash i raport osiągalności. Do przeniesienia wytrenowanego Rate
potrzebny jest checkpoint **razem z tym plikiem grafu**. Nie jest to jeszcze importer biologicznego zbioru danych.

## Weryfikacja wykonana lokalnie

Przed przekazaniem procedury: **76 testów przeszło, 1 test CUDA pominięto z powodu braku GPU**.
Test integracyjny wykonał całą procedurę 35 biegów na miniaturowym grafie, sprawdził ponowne uruchomienie bez
nadpisania checkpointów i potwierdził, że skrócony trening nie otrzymuje statusu gotowości.

Osobno wykonano dwa kroki treningu na grafie 3616 neuronów i 95 188 krawędzi z docelowym batchem 64 epizodów,
zapis/odczyt checkpointu, pełną tabelę trójek i rollout. To weryfikacja wykonania kodu na CPU,
nie dowód poprawy jakości ani test wydajności GPU. Wyniki pełnej serii na laptopie opisuje
[analiza ukończonych eksperymentów z 17 listopada 2026](analiza_preconnectome.md).
