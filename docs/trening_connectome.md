# Pierwszy pilotaż pełnego MaleCNS

> **Archiwalna instrukcja ukończonego pilotażu i dokumentacja danych.** Pilotaż v2: 200 kroków,
> końcowe val exact 1,6655%, BCE 0,692623. Późniejsza diagnostyka osiągnęła 32/32 poprawne odpowiedzi
> i potwierdziła przyspieszenie 6,46×. [Wyniki](wyniki_connectome.md) · [Dalszy plan](dalszy_plan.md).
> Plan po prezentacji zaczyna się od przygotowania długiego treningu; poniższe komendy dotyczą historii.

## Stan i ustalenia w chwili przygotowania pilotażu

Stan na **21 listopada 2026**: importer i procedura pilotażu są wdrożone. Pełny graf pobrano i zaimportowano;
pierwsza próba CUDA utknęła po pomiarze i została zakończona. Dalsze uruchomienia używają wersji v2, opisanej poniżej.
To kolejny etap po `random_baseline_ready` (15/15 potwierdzeń).
Nie jest to pełna seria porównawcza ani trening małego fragmentu.

**Historyczny zakres checkpointu prezentacyjnego (D38):** ukończony pilotaż, analiza i diagnostyka D38,
potem prezentacja dotychczasowych prac. Dłuższy trening wykonamy po checkpoincie.
Konfiguracja i wyniki ukończonego pilotażu pozostają takie same.

Walidacja pierwszej wersji: **127 testów zaliczonych, 2 CUDA pominięte**. Sprawdzono m.in. schemat rzeczywistych danych,
kierunek i normalizację wag, zachowanie izolowanych neuronów, wznawianie pobrania, zgodność hashy i dokładne
wznowienie krótkiego treningu. Na **rzeczywistym pełnym grafie na CPU** wykonano kalibrację i jedną aktualizację
AdamW dla jednej instrukcji: skończona strata 0,71244 i norma gradientu 1,46667 przed clippingiem.
Gain 8 dał początkowe nasycenie **0,97%** i niezerowy wpływ obu wejść na każdy odczyt. To test techniczny,
nie wynik nauczenia zadania ani pomiar wydajności GPU. Lokalny zapis: `data/malecns_v1/processed/cpu_smoke.json`.

## Naprawa po zatrzymaniu pierwszej próby — 21 listopada 2026

Zachowany katalog `runs/connectome_pilot/` zawiera pomiar 155,21 s/krok i plan 200 kroków w 8,68 h.
Właściwy trening po ponad 11 h miał tylko checkpoint kroku 0 oraz puste logi. Proces zajmował GPU,
ale kolejne odczyty pokazywały 0% użycia GPU i aktywny wątek autograd na CPU. Zamknięcie terminala zakończyło proces.
Nie ustalono konkretnej funkcji biblioteki odpowiedzialnej za blokadę; nie raportujemy tej próby jako wyniku jakościowego.

Wersja v2 używa `fixed_csr`: macierz grafu i jej transpozycja są przygotowane raz w CSR,
a gradient wejścia obliczany przez mnożenie przez transpozycję. Synapsy nadal są zamrożone.
Domyślny backend historycznych konfiguracji pozostaje COO. Na pełnym grafie GPU porównano wyjścia i wszystkie gradienty:
największa różnica bezwzględna gradientu wyniosła 2,98×10⁻⁸. Jedna pełna aktualizacja w teście trwała 81,5 s;
to pojedynczy pomiar, nie gwarancja czasu całego biegu. Nowy pomiar przed pilotażem ustali szacunek.

Pomiar i trening uruchamiane są w oddzielnych procesach. Proces nadzorujący wymusza zakończenie pracownika,
jeśli przez **15 minut** nie zmieni się zapis postępu (`--no-progress-timeout 900`). Dla `Ctrl+C` wysyła zakończenie
pracownika, a po 3 s bez reakcji wymusza jego zamknięcie. Tak samo obsługuje SIGHUP po zamknięciu terminala.
Ostatni zapisany checkpoint pozostaje dostępny.
Zawieszenie systemu/sterownika może wymagać interwencji poza Pythonem; nadzorca nie gwarantuje obsługi każdej awarii sprzętu.
Przerwany etap może pozostawić `worker_failure.json` z przyczyną. Nie zmieniamy ani nie nadpisujemy poprzedniego pilotażu.

**Uruchamiaj nowy domyślny katalog `runs/connectome_pilot_v2/`.** Zmieniony kod ma inny hash;
nie używaj starego `--root runs/connectome_pilot` ani starego checkpointu do pozornego kontynuowania tej samej serii.

Sprawdzono również właściwą pętlę `train.run` na pełnym grafie GPU: jeden krok, zapis checkpointu,
wyjście procesu, wznowienie w nowym procesie pod nadzorcą i kolejne dwa kroki do końca. Ten test techniczny
używał batcha 8 (zamiast docelowych 64) i 4 epizodów walidacyjnych; kroki trwały około 10–11 s.
Wynik: `runs/connectome_recovery_check/rate_full_malecns_pilot/seed0/results.json`.
Nie traktujemy trzech kroków ani małej walidacji jako dowodu jakości pilotażu.

Weryfikacja v2: **136 testów CPU zaliczonych, 4 pominięte ze względu na CUDA w izolacji**;
osobno **16 testów modułów CSR/importu/pilotażu zaliczonych z dostępem do GPU**, w tym porównanie gradientów.
Przetestowano też rzeczywisty SIGHUP do nadzorcy, Ctrl+C oraz wymuszenie zakończenia pracownika bez postępu.
[Zapis diagnozy i testów pełnego grafu](diagnostics/connectome_recovery_2026-11-21.json).

## Uruchomienie w nowym terminalu

```bash
cd /home/patryk-mikos/PycharmProjects/Intelligent-fly
source /home/patryk-mikos/.miniforge3/etc/profile.d/conda.sh
conda activate base
python -m pip install -r requirements-connectome.txt
python -c 'import torch; assert torch.cuda.is_available(), "PyTorch nie widzi CUDA"; print(torch.cuda.get_device_name(0))'
python -m experiments.connectome_pilot --stage all --device cuda
```

`requirements-connectome.txt` dodaje czytnik Arrow; nie reinstaluje PyTorch. Dane są już w lokalnym `data/malecns_v1/`.
Na innym komputerze komenda pobierze trzy oficjalne pliki (łącznie około 1,11 GB), sprawdzi przypięte SHA-256 i wykona import.
Potrzebny jest dodatkowy RAM na import i budowę macierzy; nie wystarcza sam rozmiar pliku na dysku.

Komenda kolejno:

1. Sprawdza gotowy graf lub przygotowuje go z oficjalnych plików.
2. Na całym grafie sprawdza osiągalność i czułość odczytu na oba wejścia; kalibruje gain wśród 1, 2, 4, 8.
3. Sprawdza porcje 1, 8, 32, 128 instrukcji, włącznie z backward i utworzeniem stanu AdamW.
4. W osobnym procesie mierzy jedną aktualizację rozgrzewki i trzy pełne aktualizacje, walidację, diagnostykę i zapis checkpointu.
5. Zapisuje wybrane ustawienia i w kolejnym, nowym procesie uruchamia **jeden pilotaż do 200 kroków** od początku.

Wagi zmienione podczas pomiaru nie są punktem startowym pilotażu. O jakości ustawień decyduje wyłącznie
późniejszy trening/walidacja; wybór podczas pomiaru opiera się na sygnale, nasyceniu, pamięci i koszcie.
Żadne testy końcowe nie są używane do kalibracji ani w pilotażu.

## Parametry i automatyczny limit kosztu

Rate, `binary`, `teacher`, reset co instrukcję, `tanh`, 8 aktualizacji wewnętrznych, sekwencje po 16 instrukcji.
AdamW: LR **0,003**, weight decay **0,05** na wszystkie uczone parametry, clip **1,0**. Efektywny batch:
**64 epizody**, czyli 1024 instrukcje, z akumulacją gradientów. Seed modelu i podziału: 0.
Indywidualne wagi synaps są zamrożone; uczone są wejście, czucie, odczyt, bias, alpha i globalny gain.
Walidacja: 512 epizodów co **25** aktualizacji, `independent_v2`; checkpoint co **5** aktualizacji.
Postęp jest wypisywany po każdej aktualizacji oraz zapisywany przed/po obliczeniu każdej porcji w `progress.json`.

Wybierany jest największy gain spośród kandydatów z nasyceniem ≤15% i średnią zmianą każdego logitu >1e-8
po podmianie każdego z obu wejść na inne przykłady treningowe. Są to **robocze warunki diagnostyczne**, nie gwarancja nauczenia arytmetyki.
Porcjowanie wybiera największą sprawdzoną porcję mieszczącą się w 80% całkowitej pamięci GPU; OOM większej porcji
pozwala wybrać poprzednią. Docelowy batch nie zmienia się. Ostateczna pamięć jest sprawdzana również po pełnym kroku i walidacji.

Domyślny **szacowany budżet pilotażu to 12 godzin**. Po pomiarze liczba kroków zostaje ograniczona do najwyżej 200
w wielokrotnościach 25, tak aby szacowany koszt się zmieścił. Jeśli nie mieści się nawet 25 kroków lub diagnostyka
nie przejdzie, skrypt zapisuje `needs_review` i nie rozpoczyna treningu. Nie zmniejsza grafu ani nie ukrywa problemu.
Limit dotyczy **oszacowania**, nie zegara: nie obejmuje importu, samego pomiaru, inicjalnej kopii grafu, przerw i spowolnienia laptopa.
Czas całej komendy poznamy dopiero po pomiarze GPU. Nie przenosimy czasu z małego grafu.

Inny limit można ustalić przed pierwszym uruchomieniem, np. `--max-pilot-hours 4` (potem używać tej samej komendy).
Po zapisaniu `suite.json` parametry są zamknięte; zmiana wymaga nowego katalogu `--root`.
Krótki pilotaż ma stały LR. Reguła redukcji po 20–30k + 5k stabilizacji pozostaje kandydatem na późniejszy długi trening.

## Przerywanie i odczyt wyników

`Ctrl+C` zatrzymuje pracę. Wznowienie: aktywuj to samo środowisko i ponów dokładnie tę samą komendę.

- Pobieranie wznawia pliki `.part`; gotowe dane są sprawdzane po hashu.
- Przerwany import lub niedokończony pomiar jest wykonywany ponownie. Zakończony pomiar jest zachowany.
- Trening wraca do ostatniego checkpointu, z optymalizatorem i RNG. Można utracić pracę od ostatniego zapisu (do 5 kroków).
- Ukończony pilotaż nie jest trenowany drugi raz. Blokada pliku odrzuca drugi równoczesny proces do tego samego katalogu.
- Nie zmieniaj kodu ani konfiguracji w trakcie serii. Zmiana kodu jest wykrywana przy wznowieniu.

Pliki v2 w `runs/connectome_pilot_v2/`:

| Plik | Znaczenie |
|---|---|
| `suite.json` | Zamknięta konfiguracja pomiaru, pochodzenie grafu, hash kodu i limit kosztu |
| `feasibility.json` | Kalibracja, porcjowanie, pamięć, czas i wybrane ustawienia |
| `pilot_selection.json` | Konfiguracja zamknięta przed właściwym treningiem |
| `rate_full_malecns_pilot/seed0/metrics.csv` | Przebieg straty i walidacji |
| `rate_full_malecns_pilot/seed0/telemetry.csv` | Gain, nasycenie, gradienty i LR |
| `rate_full_malecns_pilot/seed0/last.pt` | Punkt wznowienia |
| `pilot_report.json`, `report.md` | Wynik ukończonego pilotażu |
| `activity.json`, `rate_full_malecns_pilot/seed0/progress.json` | Ostatni rzeczywiście osiągnięty etap obliczeń |
| `worker_failure.json` | Przyczyna ostatniego zatrzymania pracownika, jeśli wystąpiło |

Podgląd po pomiarze / podczas treningu:

```bash
cat runs/connectome_pilot_v2/feasibility.json
tail -n 12 runs/connectome_pilot_v2/rate_full_malecns_pilot/seed0/metrics.csv
```

Po zakończeniu:

```bash
cat runs/connectome_pilot_v2/report.md
```

Status `pilot_complete` oznacza ukończenie krótkiego biegu, **nie zaliczenie jakości connectome**.
Analizujemy uczenie, nasycenie i koszt przed długą serią. Nie wymagamy 95% po zaledwie 200 krokach.
Nie wykonujemy jeszcze pełnych testów ani dodatkowego treningu na własnych przewidywaniach.

## Co dokładnie oznacza pełny graf

Źródło: [oficjalny eksport MaleCNS v1.0](https://male-cns.janelia.org/download/), HHMI Janelia/FlyEM,
University of Cambridge, MRC LMB i Google Research; dane CC BY 4.0. Używamy trzech tabel Feather:
adnotacji, neurotransmiterów i połączeń `minconf-0.5`. Wersja, źródłowe URL i SHA-256 są zapisane w manifeście.

Import zachowuje **wszystkie 166 700 neuronów z niepustą adnotacją `superclass`**, w tym **217 izolowanych**,
i wszystkie **25 582 938 połączeń** między nimi. Nie wybieramy regionu, nie stosujemy dodatkowego progu liczby synaps,
zachowujemy 101 pętli własnych. To cały sklasyfikowany connectome; nie wszystkie segmenty surowej rekonstrukcji.

Surowa tabela ma 151 856 684 wiersze połączeń. Wykluczamy 126 273 746 wierszy z co najmniej jednym końcem poza
zbiorem sklasyfikowanych neuronów; zachowane połączenia odpowiadają 124 177 617 synapsom z 311 833 243 w tabeli.
W adnotacjach są dodatkowo 44 877 niesklasyfikowane wiersze. Te liczby i kryteria zapisujemy jawnie, nie nazywamy tego
wybranym małym podgrafem ani pełną symulacją ciała muchy.

Wagi są proporcjonalne do liczby synaps, normalizowane do sumy modułów 1 na wejściu każdego neuronu.
Kierunek: neuron presynaptyczny → postsynaptyczny. Uproszczony znak: acetylocholina +1; GABA, glutaminian i histamina −1.
**To założenie modelowe, nie ustalenie znaku każdego połączenia na podstawie receptorów.** Nieznane i modulujące NT
otrzymują robocze +1, aby zachować wszystkie krawędzie: dotyczy to 3718 neuronów i 1 023 803 krawędzi.
Ten wybór wymaga późniejszej kontroli wrażliwości; nie przypisujemy tym neuronom pewnej biologicznej polaryzacji.

Interfejs jest sztucznie uczony, a grupy dobierane z adnotacji przed wynikami:

- Ekran: 6091 neuronów `ol_sensory` / `visual`.
- Stan: 622 neurony `vnc_sensory` / `mechanosensory_proprioceptive`, z `entryNerve` w ProLN, MesoLN, MetaLN.
- Wyjścia: `vnc_motor`, podklasy fl/ml/hl i strona somaSide L/R; kolejność bitów: fl_L, fl_R, ml_L, ml_R, hl_L, hl_R.
  Liczebności: 68, 67, 58, 58, 66, 64. Uczony skalarny odczyt bitu nie modeluje skurczu mięśnia.

Wszystkie neurony sześciu grup wyjściowych są osiągalne z obu wejść w 8 aktualizacjach: najkrótsze drogi
od wejścia wzrokowego wymagają 4–5 aktualizacji, a od czucia 2–3. Osiągalność nie wystarcza do zagwarantowania jakości uczenia.

Dokładny import i mapowanie ID: `data/malecns_v1/processed/manifest.json`, `body_ids.npy`, `graph_report.json`.
Dane i wygenerowane wyniki są wyłączone z Git. Starsze serie grafu losowego pozostają niezmienionym archiwum;
nowa implementacja zmienia hash kodu, więc nie służy do wznawiania ich dawnych checkpointów.
