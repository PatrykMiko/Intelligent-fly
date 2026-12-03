# Długi trening MaleCNS od zera z early stoppingiem

Instrukcja dla osoby uruchamiającej pierwszy długi trening na laptopie z GPU NVIDIA. Wybierz swój system poniżej. Polecenia pobiorą kod z `main`, przygotują pełny graf MaleCNS v1.0 i rozpoczną jeden trening (seed 0). Podłącz zasilacz. Na czas treningu wyłącz automatyczne usypianie przy zasilaniu sieciowym i pozostaw otwartą pokrywę. Dla WSL2 ustawiasz to w Windows.

## Ubuntu

Przykład instalacji dla Pythona 3.12 i sterownika NVIDIA obsługującego CUDA 12.8. Sprawdź kartę przez `nvidia-smi`. Jeśli już masz środowisko z działającym PyTorch CUDA, możesz je aktywować i pominąć tworzenie venv oraz instalację torch. W nowym terminalu:

```bash
cd ~
sudo apt update && sudo apt install -y git python3-venv
git clone --branch main https://github.com/PatrykMiko/Intelligent-fly.git
cd Intelligent-fly
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt -r requirements-connectome.txt
python -m scripts.prepare_connectome
python -m experiments.connectome_long --check
systemd-inhibit --what=sleep:idle --why="Trening MaleCNS" python -u -m experiments.connectome_long
```

## Windows z WSL2 / Ubuntu

Zainstaluj sterownik NVIDIA w Windows. W PowerShellu uruchom `wsl -l -v` i sprawdź, czy Ubuntu ma wersję 2, następnie otwórz terminal Ubuntu. Tam wykonaj poniższe polecenia. Projekt i zapisy treningu znajdą się w katalogu domowym Linuksa.

```bash
cd ~
nvidia-smi
sudo apt update && sudo apt install -y git python3-venv
git clone --branch main https://github.com/PatrykMiko/Intelligent-fly.git
cd Intelligent-fly
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt -r requirements-connectome.txt
python -m scripts.prepare_connectome
python -m experiments.connectome_long --check
python -u -m experiments.connectome_long
```

## Windows bez WSL (PowerShell)

Zainstaluj Git, 64-bitowy Python 3.12 z launcherem `py` i sterownik NVIDIA. Otwórz PowerShell. Poniższe polecenia używają Pythona z venv bez aktywowania skryptów PowerShell.

```powershell
cd $HOME
nvidia-smi
git clone --branch main https://github.com/PatrykMiko/Intelligent-fly.git
cd Intelligent-fly
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-connectome.txt
.\.venv\Scripts\python.exe -m scripts.prepare_connectome
.\.venv\Scripts\python.exe -m experiments.connectome_long --check
.\.venv\Scripts\python.exe -u -m experiments.connectome_long
```

Jeśli repozytorium masz już sklonowane, przed pierwszym treningiem wejdź do katalogu projektu i użyj `git switch main` oraz `git pull --ff-only origin main` zamiast ponownego klonowania. Polecenia instalacyjne zakładają zgodny sterownik. Przy innym sterowniku dobierz wariant PyTorch z oficjalnej tabeli. [Wersje PyTorch i CUDA](https://pytorch.org/get-started/previous-versions/) · [CUDA w WSL2](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl)

## Pierwsze uruchomienie

Przygotowanie pobiera około 1,1 GB surowych danych i sprawdza ich sumy kontrolne. Po przerwaniu pobierania ponów tę samą komendę. Mając gotowy katalog `data/malecns_v1/processed/` z projektu, możesz go skopiować pod tę samą ścieżkę. Komenda przygotowania zweryfikuje pliki. Kontrola `--check` potwierdza zgodność grafu oraz wypisuje GPU, VRAM i wersję PyTorch. Po każdej komendzie z błędem usuń jego przyczynę przed przejściem dalej.

Trening zaczyna od świeżych wag i optymalizatora AdamW, z gain 8 i LR 0,003. Każda aktualizacja obejmuje 1024 instrukcje w porcjach po 32. Co 100 aktualizacji model ocenia 512 epizodów walidacyjnych. Pierwsza ocena zapisuje model. Kolejne nadpisują `best.pt`, gdy strata walidacyjna spadnie o **więcej niż 0,001** względem ostatniej zakwalifikowanej poprawy. Po **20 ocenach z rzędu** bez takiej poprawy trening się kończy. Najwcześniejszy stop wypada w kroku 2100, limit w kroku 5000.

Wcześniejszy pomiar na RTX 4050 Laptop sugeruje około 20–24 h dla pełnego limitu. Na innym GPU sprawdź czas kroków wypisywany w terminalu. Po pierwszych dwóch walidacjach różnica wartości `seconds` dla kroków 100 i 200 w `telemetry.csv` przybliża czas kolejnych 100 aktualizacji razem z oceną. Po kroku 200 do limitu pozostaje 48 takich odcinków.

## Przerwanie i wznowienie

Naciśnij Ctrl+C i poczekaj na powrót do wiersza poleceń. `last.pt` jest zapisywany co 25 aktualizacji. Wznowienie odtwarza wagi, optymalizator, stan losowania i licznik early stoppingu. Zachowaj tę samą wersję kodu i konfiguracji przez cały bieg. W nowym terminalu uruchom:

| System | Katalog i komenda wznowienia |
|---|---|
| Ubuntu | `cd ~/Intelligent-fly`, potem `systemd-inhibit --what=sleep:idle --why="Trening MaleCNS" .venv/bin/python -u -m experiments.connectome_long` |
| WSL2 | `cd ~/Intelligent-fly`, potem `.venv/bin/python -u -m experiments.connectome_long` |
| Windows PowerShell | `cd "$HOME/Intelligent-fly"`, potem `.\.venv\Scripts\python.exe -u -m experiments.connectome_long` |

Po 30 minutach bez zmiany zapisu postępu nadzorca zatrzyma proces. Ponowne wywołanie komendy podejmie pracę z ostatniego zapisu. Ukończony bieg wypisze ścieżkę podsumowania.

## Co przekazać po zakończeniu

Skopiuj katalog `runs/connectome_long_es_v1/`. W podkatalogu `rate_full_malecns_es/seed0/` są `results.json` (przyczyna zakończenia, krok i walidacja najlepszego oraz ostatniego modelu), `metrics.csv` (przebieg straty, poprawność całych liczb i bitów), `telemetry.csv`, `best.pt` i `last.pt`. Do pierwszej analizy wystarczą trzy pliki JSON/CSV z wynikami i telemetrią. Zachowaj checkpointy wraz z `graph.npz` do dalszej oceny.
