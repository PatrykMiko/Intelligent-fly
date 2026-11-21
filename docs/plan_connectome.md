# Plan badawczy pełnego connectomu

**Bieżąca kolejność wykonania i parametry są w [dalszym planie działania](dalszy_plan.md).**
Ten dokument opisuje zakres badań po przygotowaniach, nie historyczne polecenia uruchamiania.
[Wyniki do 21 listopada 2026](wyniki_connectome.md): pilotaż i diagnostyka ukończone, 32/32 przykładów
zapamiętane, porcja 32 przyspiesza pełny batch około 6,46×. Plan po prezentacji zaczyna się od przygotowania
pierwszego dłuższego treningu całego grafu. Nie ma obowiązkowego etapu trenowania fragmentu.

## Parametry startowe i budżet pilotażu

Ta sekcja zachowuje cel wcześniejszych odnośników. Pilotaż 200 kroków i jego diagnostyka zostały wykonane;
[archiwalny protokół oraz zakres importu](trening_connectome.md) dokumentują ich parametry.
Nie ponawiamy tych komend, aby rozpocząć długi trening. Nowa gałąź ma odziedziczyć oryginalny pilotaż
po kroku 200, używać porcji 32 i wykonać 5000 dodatkowych aktualizacji. [Bieżąca specyfikacja](dalszy_plan.md).

## Co oznacza pełny connectome

Używamy MaleCNS v1.0: wszystkich 166 700 neuronów z niepustą adnotacją `superclass` oraz 25 582 938
połączeń między nimi, bez wyboru regionu i dodatkowego progu synaps. Zachowane neurony izolowane i pętle własne.
Niesklasyfikowane segmenty są wyłączone i rozliczone w manifeście. Wersja, licencja CC BY 4.0 i hashe danych
są zapisane w [instrukcji importu](trening_connectome.md#co-dokładnie-oznacza-pełny-graf).

Wagi wynikają z liczby synaps i normalizacji sumy modułów wejściowych. Znaki z neurotransmiterów są
uproszczeniem; niejasne etykiety mają robocze +1. Interfejs ekranu/stanu/bitów jest sztuczny i uczony.
Nie utożsamiamy wyniku arytmetycznego z fizjologią ani pełną symulacją ciała muchy.

## Badania po uzyskaniu działającej procedury

| Badanie | Pytanie | Warunek przygotowania |
|---|---|---|
| Powtórzenia treningu | Czy jakość i stabilność powtarzają się w nowych inicjalizacjach? | Zamknięte ustawienia i budżet; plan kilku ziaren |
| Dopasowane grafy kontrolne | Czy struktura biologiczna wnosi korzyść? | Porównywalna skala, dostęp wejść/wyjść, opis zachowanych własności |
| Zakres uczenia | Co daje odczyt, wejście i dynamika? | Te same dane i budżet porównania |
| Modele odniesienia | Jaka jest jakość i koszt względem MLP/GRU/rezerwuaru? | Jawne dopasowanie parametrów, obliczeń i strojenia |
| Generalizacja | Czy model działa na nowych parach, X i stanach? | Wybór procedury na train/val, potem testy końcowe |
| Rollout | Jak kumulują się błędy własnych odpowiedzi? | Odrębne metryki całej sekwencji i końcowego stanu |

Liczbę ziaren i kontrolnych grafów ustalimy według kosztu i zmienności pierwszych dłuższych biegów.
Przykładowa duża siatka eksperymentów nie jest zatwierdzonym budżetem; nie uruchamiamy wszystkich wariantów naraz.

Trzy podstawowe zakresy uczenia: sam odczyt; wejście i odczyt przy stałej dynamice; obecny Rate z uczoną
dynamiką. Indywidualne synapsy w głównym badaniu pozostają zamrożone. Uczony globalny gain zmienia
ich efektywną skalę i musi być jawnie rozliczony. Ablacje znaków/regionów i przypisania bitów są dalszymi,
uzasadnianymi wynikami wariantami, nie warunkiem uruchomienia pierwszego długiego treningu.

## Uczciwe porównanie topologii

Mały graf losowy służył opracowaniu procedury i będzie opisany w publikacji. Nie zastępuje grafów kontrolnych
pełnej skali. Kontrole powinny jasno określać zachowanie liczby neuronów/krawędzi, skierowanych stopni,
znaków, rozkładu wag i dostępności wejść/wyjść. Istniejące implementacje kontroli trzeba zweryfikować
pod kątem kosztu oraz tych własności przy 25,6 mln krawędzi przed uruchomieniem dużej serii.

Raportujemy wszystkie ziarna, koszt, dobór ustawień i niepewność. Brak wykrytej różnicy nie dowodzi
równoważności. Wynik pojedynczego connectomu nie rozstrzyga przewagi anatomii.

## Sekwencje i kumulacja błędów

Początkowy model korzysta z prawdziwego stanu wejściowego (`teacher`) i resetuje stan neuronów.
Rollout przekazuje własne odpowiedzi: nawet dobra poprawność kroku może dawać słabe całe sekwencje.
Mierzymy poprawność kroku, całego epizodu, końcowego stanu i długość poprawnego prefiksu.
Długość 16 jest punktem odniesienia; 8/32/64 to dalsze warianty do zapisania przed oceną.

Jeśli potrzebna będzie poprawa, analizujemy bity/przeniesienia i próbkowanie danych train.
Trening na własnych odpowiedziach wymaga odrębnego celu, sposobu przekazywania bitów i gradientu;
nie jest realizowany przez samo włączenie opcji oceny rollout. Błędny stan i kolejna instrukcja
nie wystarczają ogólnie do odtworzenia poprawnej historii. Pamięć `init_only` to osobny problem.

## Publikacja

Docelowy wkład ma wynikać z ustalenia, kiedy i dlaczego struktura pomaga lub nie pomaga.
Samo uruchomienie arytmetyki lub zapamiętanie 32 przykładów nie wystarczy do mocnego wniosku badawczego.
[Hipotezy](hipotezy.md), [przegląd literatury z 16 listopada](literatura_pprai.md) i [decyzje](decyzje.md)
zachowują kontekst. Ta aktualizacja nie jest ponownym przeglądem literatury ani zasad konferencji.
