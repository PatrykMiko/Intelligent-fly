# Literatura i ocena perspektyw publikacji na PP-RAI

**Aktualizacja stanu projektu, 21 listopada 2026:** pełny connectome jest zaimportowany, pilotaż
i diagnostyka ukończone; potwierdzono zapamiętanie 32 przykładów oraz szybsze porcjowanie. Nadal brak
wyniku generalizacji po długim treningu i dopasowanych kontroli anatomii. [Wyniki](wyniki_connectome.md),
[dalszy plan](dalszy_plan.md), [plan badań](plan_connectome.md). Ta edycja aktualizuje stan naszego projektu;
nie weryfikuje ponownie literatury, terminów ani zasad konferencji.

Stan przeglądu: **16 listopada 2026**. Ukierunkowany przegląd prac o connectome jako architekturze sieci, reservoir computing i obliczeniach arytmetycznych. Nie jest to przegląd systematyczny ani dowód, że znaleźliśmy wszystkie podobne prace. Ocena szans jest oceną merytoryczną, nie prognozą decyzji recenzentów. Proponowane poniżej eksperymenty nie są jeszcze wykonane.

## Ocena

**Projekt może dostarczyć materiału na publikację PP-RAI, ale samo uruchomienie dodawania na connectome muchy ma za małą nowość.** Potrzebny jest wynik wyjaśniający, co daje anatomia przy ograniczonym uczeniu parametrów, z kontrolą wpływu interfejsu i dynamiki. Graf losowy przygotował metodę, a krótka diagnostyka pełnego connectomu potwierdziła zdolność dopasowania małego zbioru. Nadal nie mamy dowodu przewagi anatomii ani generalizacji pełnego modelu.

Najbliższa znaleziona praca z października 2026 już łączy MaleCNS, dodawanie i porównanie z przetasowanymi grafami. Zamrożenie indywidualnych wag odróżnia nas od niej, lecz samo również nie jest nowym pomysłem: connectome jako stały rezerwuar ma wcześniejszą literaturę. [Cho i in., 2026](https://arxiv.org/abs/2610.10014), [Damicelli i in., 2022](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010639).

## Najbliższe prace i ich znaczenie

| Praca i status | Ustalenie istotne dla projektu | Konsekwencja dla naszego artykułu |
|---|---|---|
| Cho, Kang, Kim, **A Drosophila Whole-Connectome Network Can Learn Human-Designed Cognitive Tasks**, 2026; preprint arXiv, zgłoszony 7 października. [Tekst i metody](https://arxiv.org/html/2610.10014v1) | MaleCNS jest maską rekurencji; uczony jest osobny skalar każdej krawędzi, a wejście i odczyt są stałe. Dodawanie obejmuje pary o sumie do 100. Autorzy raportują 92,77% wobec 67,93% dla przetasowań zachowujących stopnie. | Bardzo bliski poprzednik. Nasz kierunek to ograniczenie plastyczności i ustalenie źródła sprawności, nie pierwsza demonstracja arytmetyki na MaleCNS. Nie porównujemy procentów bezpośrednio: zadania i protokoły są inne. |
| Damicelli, Hilgetag, Goulas, **Brain connectivity meets reservoir computing**, 2022; PLOS Computational Biology, publikacja recenzowana. [Artykuł](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010639) | Bio-Echo State Networks wykorzystują connectomy różnych gatunków do zadań pamięciowych. Wyniki podkreślają znaczenie różnorodności i losowości połączeń; biologiczne inspiracje nie oznaczają automatycznej przewagi. | Stały graf biologiczny jako rezerwuar to istniejąca metoda. Musimy zbadać konkretną, nową zależność. |
| Suárez i in., **Connectome-based reservoir computing with the conn2res toolbox**, 2024; Nature Communications, publikacja recenzowana. [Artykuł](https://pmc.ncbi.nlm.nih.gov/articles/PMC10803782/) | Narzędzie łączy biologiczną architekturę, różne dynamiki i zadania. W klasycznym wariancie uczony jest tylko odczyt. | Potrzebny jest wariant z uczeniem samego odczytu. Nasz obecny Rate uczy też wejście i dynamikę, więc nie jest takim wariantem. |
| Lappalainen i in., **Connectome-constrained networks predict neural activity across the fly visual system**, 2024; Nature, publikacja recenzowana. [Artykuł](https://www.nature.com/articles/s41586-024-07939-3) | Model układu wzrokowego muchy łączy anatomię z uczeniem właściwości neuronów i synaps; predykcje aktywności zestawiono z eksperymentami. Liczby synaps i znaki pozostają ustalone, ale uczone są m.in. współczynniki skalowania. | Ograniczona liczba uczonych parametrów w biologicznej sieci również ma precedens. Nasza arytmetyka bada zdolność modelu obliczeniowego; bez danych biologicznych nie dowodzi zdolności rzeczywistej muchy. |
| Kim, Bassett, **A neural machine code and programming framework for the reservoir computer**, 2023; Nature Machine Intelligence, publikacja recenzowana. [Artykuł](https://www.nature.com/articles/s42256-023-00668-8) | Autorzy przedstawiają sposób programowania i składania obliczeń w sieciach rezerwuarowych. | Ogólne hasło „rezerwuar jako komputer” jest już obecne w literaturze. Nowość musi wynikać z pytania i wyników naszego badania. |
| Dhiman, **Topological Sensitivity in Connectome-Constrained Neural Networks**, 2026; preprint arXiv. [Praca](https://arxiv.org/abs/2604.04033) | W badaniu opartym na flyvis część pozornych korzyści connectome znika po poprawieniu inicjalizacji i zastosowaniu kontroli zachowującej stopnie. | Uczciwe modele kontrolne są warunkiem interpretacji. To ostrzeżenie metodologiczne z określonego eksperymentu, a nie dowód, że anatomia nigdy nie pomaga. |

Wartości podane dla prac innych autorów są ich raportowanymi wynikami, nie rezultatami naszej reprodukcji. Dwie prace z 2026 traktujemy jako preprinty; nie potwierdzono ich publikacji po recenzji.

## Pytanie, które warto postawić

**Czy anatomia connectome muchy daje mierzalną korzyść w arytmetyce przy zamrożonych indywidualnych wagach połączeń, i jaka część wyniku pochodzi z uczenia interfejsu oraz dynamiki?**

To propozycja pozycjonowania, nie potwierdzona luka w całej literaturze. Roboczy tytuł: *Arithmetic under constrained plasticity in a Drosophila connectome: separating topology, interfaces and dynamics*.

Obecny model zamraża macierz W, ale uczy globalny gain, więc efektywne połączenia gain × W zmieniają skalę. Uczy także bias i alpha każdego neuronu oraz wejście i odczyt. W artykule trzeba opisać ten zakres dokładnie; określenie „uczymy tylko wyjście” byłoby niezgodne z kodem. Zob. [models/rate.py](../models/rate.py).

## Minimalny przekonujący zestaw eksperymentów

1. **Prawdziwy graf i jawny import.** Zapisać wersję danych, filtrowanie, orientację krawędzi, mapowanie liczby synaps na wagi, przypisanie znaków oraz wybór neuronów wejściowych i ruchowych. Zgodnie z aktualną decyzją najpierw mierzymy pamięć i czas pełnego connectome. Podgraf pozostaje dopuszczalnym rozwiązaniem przy ograniczeniach lub potrzebie diagnostyki; wtedy zakres wniosków musi dotyczyć podgrafu. Nie jest obowiązkowym etapem projektu ani warunkiem publikacji.

2. **Skrzyżować strukturę z zakresem uczenia.** Porównać connectome i przetasowane grafy dla trzech wariantów: uczony tylko odczyt; uczone wejście i odczyt przy stałej dynamice; obecny Rate z uczoną dynamiką. Osobno sprawdzić stały i uczony gain. Pomocniczo, na rozmiarze mieszczącym się na GPU, można dodać wariant z uczonymi krawędziami. To nasza propozycja eksperymentu: ma odróżnić źródła poprawy, nie tylko wskazać zwycięzcę.

3. **Rzetelne grafy kontrolne.** Zachować skierowane stopnie, liczbę neuronów i dostęp do wejścia/wyjścia. Jasno ustalić, co kontrola robi ze znakami, wagami, samopętlami i sumami wag. Nie każda kontrola musi zachowywać wszystko, ale każda powinna odpowiadać na jedno opisane pytanie. Losować kilka niezależnych grafów, nie tylko kilka inicjalizacji jednego grafu. Obecne kontrole wymagają przeglądu przed użyciem do wnioskowania biologicznego.

4. **Modele odniesienia i koszt.** Uwzględnić MLP, GRU oraz klasyczny losowy rezerwuar. Raportować liczbę uczonych parametrów, dokładność, czas treningu i zużycie pamięci. Zapewnić porównywalny budżet doboru hiperparametrów. Jeden wspólny gain może stawiać grafy w różnych reżimach dynamiki, więc identyczne ustawienia nie wystarczają do wykazania uczciwości porównania.

5. **Generalizacja i interfejs.** Jako główną reprezentację do testowania niewidzianych wartości przyjąć binary. One-hot pozostawić jako osobny eksperyment diagnostyczny: niewidziany kanał wejściowy nie jest czystym testem rozumienia arytmetyki. Zmierzyć dokładność całej liczby i błędy bitów, a jako dodatkową oś wybrać np. efektywność próbkową. Powtórzyć przypisania bitów do nóg, identyczne w porównywanych warunkach, aby nie pomylić szczęśliwego mapowania z wpływem anatomii.

6. **Powtarzalność i niepewność.** Praktyczny pilot to co najmniej pięć inicjalizacji i kilka niezależnych przetasowań; docelową liczbę dobrać do wariancji i budżetu. Rozdzielić zmienność grafu, inicjalizacji i podziału danych. Raportować wielkości efektów i przedziały niepewności, uwzględniając tę hierarchię. Kolejne kroki epizodów nie są niezależnymi replikacjami treningu. Testy oceniać po wyborze ustawień na walidacji.

7. **Jeden wynik wyjaśniający.** Przykładowo: przewaga anatomii występuje wyłącznie przy stałym interfejsie; pojawia się przy małej liczbie przykładów; albo znika po dopasowaniu dynamiki. Wyłączanie regionów może pomóc, jeśli ma kontrolę o podobnej wielkości i stopniach. Wynik zerowy wymaga dostatecznie wąskiej niepewności i wcześniej ustalonej granicy praktycznie istotnej różnicy.

Powyższe liczby i zestaw eksperymentów są rekomendacją dla tego projektu, nie formalnymi wymogami konferencji.

## Ograniczenia obecnych wyników

- Wariant `reset_each_step=true` z prawdziwym poprzednim stanem nóg bada niezależne przejścia arytmetyczne. Nie demonstruje wewnętrznej pamięci długich sekwencji. Rollout z przewidzianymi nogami bada sprzężenie przez zewnętrzny stan, co trzeba odróżnić od pamięci rekurencyjnej.
- Zadanie modulo 64 ma małą, skończoną przestrzeń wejść. Wysoki wynik nie wystarcza do stwierdzenia ogólnego rozumowania arytmetycznego.
- Ukończona seria `final_confirmation` potwierdziła procedurę na małym grafie losowym. Nie zastępuje porównań na danych biologicznych;
  nie dowodzi też niezawodności długich sekwencji (całe rollouty 16 kroków: średnio 60,0–74,5% zależnie od grupy).
- Historyczne hipotezy pozostają dziennikiem projektu. Kryterium „różnica mniejsza niż jedno odchylenie standardowe” nie wystarcza do stwierdzenia równoważności metod. Brak istotności również jej nie dowodzi. Przed nową serią należy zapisać osobny protokół analizy i odróżnić hipotezy powstałe po zobaczeniu wyników od zaplanowanych wcześniej.

## Dopasowanie do PP-RAI

Oficjalny opis edycji 2026 obejmuje szeroko AI/ML. Regular papers miały 10–12 stron i musiały przedstawiać oryginalne wyniki naukowe; były recenzowane. Komitet decydował o publikacji w Springer lub skróconej wersji w AGH University Press. Extended abstracts obejmowały także badania wstępne, były recenzowane i prezentowane jako postery. [Zasady zgłoszeń PP-RAI 2026](https://pp-rai2026.informatyka.agh.edu.pl/submission/).

To punkt odniesienia dla poziomu opracowania, a nie aktualny nabór: edycja 2026 już minęła. W tym przeglądzie nie znaleziono potwierdzonego CFP 2027; przed zgłoszeniem trzeba sprawdzić zasady docelowej edycji.

| Materiał gotowy do zgłoszenia | Ocena merytoryczna |
|---|---|
| Wizualizacja i informacja, że sieć na grafie muchy nauczyła się liczyć | Za mało jako główny wkład pełnego artykułu wobec znalezionej literatury. |
| Pilotaż na prawdziwym connectome z kontrolami i precyzyjnym pytaniem | Sensowny kierunek na extended abstract/poster, zależnie od wyników i CFP. |
| Powtarzalne badanie struktury, interfejsu i dynamiki, z nowym wnioskiem i udostępnionym protokołem | Wiarygodna podstawa do zgłoszenia regular paper; akceptacja pozostaje niepewna. |

**Rekomendacja po ukończeniu krótkiej diagnostyki:** po checkpoincie prezentacyjnym wykonać pierwszy długi trening pełnego grafu, a po uzyskaniu działającej procedury zamknąć protokół porównań. Priorytetem publikacyjnym jest kontrolowany eksperyment z jasnym wnioskiem. Pełna skala sieci i atrakcyjna wizualizacja mogą uzupełniać pracę, ale same nie rozwiązują problemu nowości.

## Rola grafu losowego i zakres dalszych obliczeń

Mały graf losowy opisujemy w metodach jako etap opracowania i weryfikacji procedury treningu. Najważniejsze decyzje oraz
wyniki trafią do tekstu głównego, a pełna historia strojenia do dodatku lub repozytorium. Nie przedstawiamy wyników użytych
do opracowania procedury jako niezależnego końcowego potwierdzenia.

Wpływ anatomii badamy osobno na pełnym connectomie i dopasowanych grafach kontrolnych. Proponowany zestaw obejmuje
trzy zakresy uczenia (sam odczyt; wejście i odczyt; wejście, odczyt i dynamika), kilka niezależnych przetasowań oraz
powtórzenia inicjalizacji. Przykład (1 connectome + 3 przetasowania) × 3 zakresy uczenia × 5 inicjalizacji oznacza 60 treningów,
plus modele odniesienia. Jest to przykład planowania kosztu, nie zatwierdzony obowiązkowy budżet ani wymaganie konferencji.
Ostateczny zakres ustalimy na podstawie kosztu i zmienności dłuższych treningów, przed oceną testów. Generalizacja, błędy bitów i rollout mogą korzystać
z gotowych checkpointów. Wyłączanie regionów i trening fragmentów są opcjonalnymi analizami, nie obowiązkowym etapem.
