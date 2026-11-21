// Checkpoint 2: model only. Completed results are separate from the planned long run.
export type Slide = { id: string; chapter: string; title: string; body: string; notes: string; source: string; planned?: boolean };
const list = (items: string[]) => `<ul class="points">${items.map(x => `<li>${x}</li>`).join('')}</ul>`;
const metric = (n: string, label: string, detail = '') => `<div class="metric"><strong>${n}</strong><span>${label}</span>${detail ? `<small>${detail}</small>` : ''}</div>`;
const callout = (text: string) => `<div class="callout">${text}</div>`;
const image = (name: string, alt: string) => `<img class="chart" src="./public/${name}" alt="${alt}" />`;

export const slides: Slide[] = [
  {
    id: 'cel', chapter: '01 / Przypomnienie', title: 'Mucha, która liczy',
    body: `<p class="lead">Czy sieć o ustalonych połączeniach może nauczyć się arytmetyki?</p>
      <div class="task-flow">
        <div class="task-input"><span class="eyebrow">WEJŚCIE</span><strong>37 <em>+ 13</em></strong><span>stan na 6 bitach + instrukcja na ekranie 8×8</span></div>
        <span class="arrow">→</span><div class="network"><span class="eyebrow">MODEL RATE</span><strong>Stały graf</strong><span>uczone wejścia, odczyt<br />i dynamika neuronów</span></div>
        <span class="arrow">→</span><div class="task-output"><span class="eyebrow">WYJŚCIE</span><strong>50</strong><span class="bits">1 1 0 0 1 0</span><span>bity od 32 do 1</span></div>
      </div>
      ${callout('Zadanie: <b>(stan ± X) mod 64</b>. Na tym etapie model dostaje prawdziwy stan przed każdą operacją.')}`,
    notes: 'Około 45 s. Przypomnienie: sześć bitów jest przypisanych do nóg, ekran koduje instrukcję. Przykład 37+13=50 ilustruje zadanie — nie jest predykcją modelu uruchomioną w przeglądarce. Uczymy interfejs oraz parametry neuronów, indywidualne synapsy pozostają zamrożone. Teacher i reset co instrukcję oznaczają, że nie pokazujemy tu pamięci ani samodzielnego rollout. To model obliczeniowy, nie dowód liczenia przez biologiczną muchę.',
    source: 'Zadanie i model: task/generator.py · models/rate.py',
  },
  {
    id: 'poprzednio', chapter: '02 / Poprzedni checkpoint', title: 'Stały graf już się uczył. Co nas blokowało?',
    body: `<div class="two-columns">
      <div><span class="eyebrow">WYNIK POKAZANY POPRZEDNIO</span>${metric('75,7%', 'dokładność na nowych parach', '±14,5 pp · 5 ziaren · Rate, one-hot')}
        <p class="support">Mały graf losowy: <b>3616 neuronów</b>.<br />Pomogły reset stanu i regularyzacja.</p></div>
      <div class="ruled"><span class="eyebrow">WYZWANIA NA KOLEJNY ETAP</span>${list(['Duży rozrzut między inicjalizacjami.', 'Dopracowanie kodowania binarnego i stabilności treningu.', 'Przejście z grafu losowego na prawdziwy connectome.'])}</div></div>
      ${callout('Modele odniesienia potwierdzały, że zadanie jest rozwiązywalne. Potrzebowaliśmy solidnej procedury dla Rate.')}`,
    notes: 'Około 60 s. Punkt odniesienia to dokładnie slajdy p-graph i p-conclusions z prezentacja/src/slides.ts: 0,757 ± 0,145, nowe pary, pięć ziaren. Cztery z pięciu inicjalizacji osiągały około 0,82, jedna startowała późno. Był to wariant one-hot; późniejsze wyniki binary po innym budżecie nie są kontrolowanym porównaniem jednej zmiany. Poprzednia prezentacja pokazywała też słabą pamięć init_only. Pozostaje osobnym pytaniem, nie próbujemy przypisać jej rozwiązania obecnym eksperymentom.',
    source: 'Poprzednia prezentacja: p-graph, p-conclusions · docs/eksperymenty.md, E30',
  },
  {
    id: 'procedura', chapter: '03 / Postęp — graf losowy', title: 'Najpierw ustabilizowaliśmy procedurę',
    body: `<p class="lead">Dłuższe uczenie, a redukcja kroku uczenia zależna od walidacji.</p>
      <div class="process"><div><span class="stage">01</span><h2>Uczenie</h2><strong>LR 0,003</strong><p>Kodowanie binary.<br />Dajemy modelowi czas na opanowanie zadania.</p></div>
      <div><span class="stage">02</span><h2>Warunek redukcji</h2><strong>3 × val ≥95%</strong><p>Sprawdzany od 20 tys. kroków.<br />Albo limit 30 tys. kroków.</p></div>
      <div><span class="stage">03</span><h2>Stabilizacja</h2><strong>LR 0,0003</strong><p>Jeszcze 5000 aktualizacji<br />z mniejszym krokiem uczenia.</p></div></div>
      ${callout('Procedurę ustaliliśmy przed końcowym potwierdzeniem. Testy nie służyły do wyboru ustawień.')}`,
    notes: 'Około 60 s. Po poprzednim checkpoincie wykonano serie binary, późnej stabilizacji i kontroli słabych ziaren. Sama wcześniejsza redukcja LR potrafiła utrwalić niedouczenie, szczególnie najstarszego bitu. Zakończona procedura czeka na trzy kolejne dobre walidacje po kroku 20 tys. lub limit 30 tys., a potem zawsze realizuje pełną stabilizację. 14 biegów obniżyło LR po jakości, jeden po limicie; nie twierdzimy, że wszystkie przeszły próg 95%.',
    source: 'docs/kontrola_slabych_ziaren.md · runs/final_confirmation/report.md',
  },
  {
    id: 'punkt-odniesienia', chapter: '04 / Postęp — potwierdzenie', title: 'Mamy sprawdzony punkt odniesienia',
    body: `<div class="two-columns split-small"><div>${metric('15 / 15', 'treningów spełniło warunki', 'od zera · 3 grupy × 5 ziaren')}
        <div class="mini-fact"><strong>4,07 pp</strong><span>największy spadek walidacji<br />w fazie stabilizacji</span></div></div>
      <div><table class="results"><caption>Nowe pary — cała odpowiedź poprawna</caption><thead><tr><th>Grupa</th><th>Średnia ± SD</th></tr></thead><tbody>
        <tr><td>Bazowy graf i podział</td><td>97,04% <small>±1,60 pp</small></td></tr>
        <tr><td>Nowy graf</td><td>96,97% <small>±0,98 pp</small></td></tr>
        <tr><td>Nowy podział danych</td><td>98,26% <small>±0,86 pp</small></td></tr>
      </tbody></table><p class="caption">Binary · checkpoint wybrany po walidacji · 5 ziaren na grupę</p></div></div>
      ${callout('Pozostało ograniczenie sekwencji: przy własnych przewidywaniach poprawne całe epizody 16 kroków to około <b>60–74%</b>.')}`,
    notes: 'Około 60 s. Wszystkie 15 treningów zaliczyło wcześniej określone warunki jakości i stabilności. Pokazujemy średnią i odchylenie standardowe między pięcioma ziarnami, nie przedział ufności. Nowy graf i nowy podział sprawdzają ograniczoną przenośność procedury. Nie jest to dowód dla dowolnego grafu ani przewaga nad GRU przy równym budżecie. Wyniku 97–98% nie przypisujemy connectomowi. Rollout to osobna, trudniejsza ocena.',
    source: 'runs/final_confirmation/report.md · docs/kontrola_slabych_ziaren.md',
  },
  {
    id: 'connectome', chapter: '05 / Postęp — pełny graf', title: 'Przeszliśmy na pełny MaleCNS',
    body: `<div class="metrics-row">${metric('166 700', 'sklasyfikowanych neuronów')}${metric('25,58 mln', 'połączeń między nimi')}${metric('727 344', 'uczonych parametrów')}</div>
      <div class="two-columns panels"><div><span class="eyebrow">ZACHOWUJEMY</span><h2>Topologię i indywidualne wagi synaps</h2><p>Wszystkie regiony zadeklarowanego zbioru, również neurony izolowane.</p></div>
      <div><span class="eyebrow">UCZYMY</span><h2>Wejścia, odczyt i dynamikę</h2><p>Bias, szybkość reakcji neuronów i globalne wzmocnienie sieci.</p></div></div>
      <p class="caption">Pełny graf = neurony z adnotacją superclass i połączenia między nimi. Wykluczenia oraz uproszczone znaki synaps są jawnie opisane.</p>`,
    notes: 'Około 60 s. MaleCNS v1.0, dane CC BY 4.0. Nie wycinamy pojedynczego regionu: zachowujemy cały zadeklarowany zbiór sklasyfikowanych neuronów, 217 izolowanych i 101 pętli własnych. Dokładna liczba krawędzi to 25 582 938. Nie oznacza to wszystkich segmentów surowej rekonstrukcji ani symulacji całego ciała. Mapujemy ekran na wzrok, stan na propriocepcję, wyjścia na grupy motoryczne. Znaki z neurotransmiterów i normalizacja są założeniami modelowymi. Wagi z losowego grafu nie były kopiowane.',
    source: 'docs/trening_connectome.md · dane: MaleCNS v1.0, HHMI Janelia/FlyEM, CC BY 4.0',
  },
  {
    id: 'pilot', chapter: '06 / Postęp — pierwszy pilotaż', title: 'Pełny graf działa. Jakość jeszcze niska.',
    body: `<div class="two-columns chart-layout"><div>${image('pilot.svg', 'Walidacja pilotażu oscyluje w pobliżu losowego poziomu, końcowo 1,67% po 200 aktualizacjach.')}</div>
      <div>${metric('1,67%', 'końcowa poprawność walidacji', '200 aktualizacji · BCE 0,69262')}
      <p class="support">Losowanie 6 bitów: <b>1,56%</b>.</p><p class="support">Uruchomiliśmy cały graf, zapis postępu i odzyskiwanie treningu po przerwaniu.</p></div></div>
      ${callout('Wykonalność nie wystarcza. Sprawdziliśmy osobno, czy sieć potrafi nauczyć się choć małego zbioru.')}`,
    notes: 'Około 60 s. Jedno ziarno, 512 epizodów walidacji. Najlepsza chwilowa exact 3,68% w kroku 125 nie utrzymała się. Równomierne losowanie daje 1/64; nie jest to formalny test istotności. Początkowa próba zablokowała się. Wersja CSR z przygotowaną transpozycją, nadzorca, checkpointy i wznowienie pozwoliły ukończyć pilotaż. Później wystąpiło uśpienie laptopa, a wznowienie zadziałało. To postęp techniczny, nie nauczenie całego zadania. Wykres ma oś 0–5%, celowo pokazując małe wartości.',
    source: 'runs/connectome_pilot_v2/…/metrics.csv i results.json · public/evidence.json',
  },
  {
    id: 'diagnostyka', chapter: '07 / Postęp — zdolność uczenia', title: 'Mały zbiór, cały connectome: 32 / 32',
    body: `<div class="two-columns chart-layout"><div>${image('memorization.svg', 'Dokładność na 32 stałych przykładach rośnie do 100% w krokach 550 i 575; próg 95% przekroczony w trzech kolejnych ocenach.')}</div>
      <div>${metric('100%', 'na stałych przykładach train', '4 stany × 8 instrukcji')}
      <div class="checks"><span>525 <b>31/32</b></span><span>550 <b>32/32</b></span><span>575 <b>32/32</b></span></div>
      <p class="support">Oba wejścia wpływają na wynik.<br />Gradienty przechodzą przez model.</p></div></div>
      ${callout('<b>Zapamiętanie potwierdzone.</b> Na osobnych 64 przykładach train: tylko 2 poprawne. Generalizacja pozostaje do zbadania.')}`,
    notes: 'Około 75 s. Cały biologiczny graf pozostaje obecny; zmniejszyliśmy wyłącznie zbiór przykładów. Cztery stany i osiem instrukcji tworzą 32 kombinacje wymagające obu wejść. Pierwszy limit 300 dał 50%, dlatego wykonaliśmy jawnie zaplanowaną kontynuację do maksymalnie 1000. Stop nastąpił w 575 po trzech ocenach >=95%. Strata 0,6922 → 0,3027 → 0,0480. Te kroki liczone są od początku diagnostyki, po 200 krokach pilotażu. Osobna próbka 64 przykładów nie jest końcowym testem, ale jasno pokazuje ograniczenie zapamiętania. Nie inicjalizujemy głównego treningu tą przeuczoną gałęzią.',
    source: 'runs/connectome_followup_v1/fit/history.json i results.json',
  },
  {
    id: 'wydajnosc', chapter: '08 / Postęp — koszt obliczeń', title: 'Pełny batch przyspieszył 6,46×',
    body: `<div class="two-columns chart-layout"><div>${image('throughput.svg', 'Porcja 32: 12,59 sekundy; porcja 128: 81,28 sekundy. Każda aktualizacja obejmuje 1024 instrukcje.')}</div>
      <div>${metric('12,59 s', 'na pełną aktualizację', 'wcześniej 81,28 s')}
      <p class="support"><b>1024 instrukcje</b> w obu wariantach.<br />Zmienia się tylko wielkość porcji.</p>
      <p class="support">Kontrola gradientów przeszła.<br />Maks. różnica: <b>9,3 × 10⁻¹⁰</b>.</p></div></div>
      ${callout('Ten sam model, dane i stan optymalizatora na starcie. Po jednej rozgrzewce, mediana z trzech pełnych aktualizacji.')}`,
    notes: 'Około 60 s. RTX 4050 Laptop GPU, FP32, ten sam graf. Batch 64 epizody razy 16 instrukcji: 1024. Przy porcji 32 akumulujemy gradient z 32 porcji i wykonujemy jedną aktualizację AdamW. Porcja 128 to osiem porcji. Gradienty porównaliśmy przed clippingiem na identycznym początkowym batchu. Nie twierdzimy, że trajektorie są bitowo identyczne po tysiącach kroków. Pomiar wskazuje szybszy wariant; trzy próbki nie gwarantują wydajności po całej dobie. Punkty na słupkach to poszczególne pomiary.',
    source: 'runs/connectome_followup_v1/benchmark.json · RTX 4050 Laptop GPU',
  },
  {
    id: 'stan', chapter: '09 / Obecny checkpoint', title: 'Gotowi na pierwszy długi trening',
    body: `<div class="two-columns panels status-panels"><div><span class="eyebrow done">POTWIERDZONE</span>${list(['Punkt odniesienia na grafie losowym.', 'Obliczenia i gradienty na pełnym connectomie.', 'Dopasowanie małego zbioru.', 'Wznawianie i niższy koszt pełnego batcha.'])}</div>
      <div><span class="eyebrow pending">DO SPRAWDZENIA</span>${list(['Uczenie na różnorodnych danych.', 'Generalizacja na nowe przykłady.', 'Stabilność długiego przebiegu.', 'Korzyść z biologicznej topologii.'])}</div></div>
      <p class="lead bottom-line">Teraz sprawdzimy, czy model nauczy się zadania poza zapamiętanymi przykładami.</p>`,
    notes: 'Około 45 s. To punkt graniczny między zakończoną diagnostyką a przyszłym eksperymentem. Mamy podstawy techniczne i dowód zdolności dopasowania małego zbioru. Nie mamy jeszcze dobrego wyniku walidacji po długim treningu, powtórzeń na pełnym connectomie ani dopasowanych kontroli topologii. Nie planujemy obowiązkowej kolejnej małej próby lub fragmentu, chyba że nowy problem ujawni się w długim biegu.',
    source: 'docs/wyniki_connectome.md · docs/dalszy_plan.md',
  },
  {
    id: 'dlugi-trening', chapter: '10 / Następny etap', title: '5000 nowych aktualizacji na całym grafie', planned: true,
    body: `<div class="metrics-row">${metric('200 → 5200', 'kontynuacja oryginalnego pilotażu')}${metric('32', 'instrukcje w jednej porcji', 'batch nadal 1024')}${metric('20–24 h', 'szacowany czas całości')}</div>
      <div class="two-columns"><div><h2>Różnorodne dane, stała procedura</h2>${list(['Nowe przykłady losowane z train.', 'AdamW, LR 0,003, ten sam model Rate.', 'Walidacja i telemetria w trakcie.'])}</div>
      <div class="ruled"><h2>Kontrola i odtwarzalność</h2>${list(['Osobny katalog i zapis pochodzenia.', 'Checkpointy oraz możliwość wznowienia.', 'Analiza wyniku przed przedłużeniem.'])}</div></div>
      <p class="caption">Plan, jeszcze nie wykonany. Start z pilotażu po 200 krokach — nie z modelu dopasowanego do 32 przykładów.</p>`,
    notes: 'Około 60 s. Pierwszy długi etap, nie obietnica końcowej jakości po 5000 krokach. Źródło: oryginalny last.pt po 200 wraz ze stanem AdamW i RNG. Łączny koniec na 5200. Proponowana walidacja 512 epizodów co 100 kroków, zapis co 25; szczegóły zamkniemy w nowej komendzie. Same aktualizacje przy 12,59 s to 17,49 h; do tego oceny, zapis i zapas: 20–24 h. To ekstrapolacja. Gałąź długiego treningu pozostaje do przygotowania. Nie przenosimy do tego budżetu reguły redukcji LR wymagającej minimum 20 tysięcy kroków.',
    source: 'Plan: docs/dalszy_plan.md · czas oszacowany z pomiaru pełnego batcha',
  },
  {
    id: 'dalej', chapter: '11 / Plan badań', title: 'Od działającego treningu do wniosku badawczego', planned: true,
    body: `<div class="roadmap"><div><span>01</span><h2>Długi trening</h2><p>Przebieg train/val,<br />błędy bitów, koszt.</p></div><div><span>02</span><h2>Powtarzalność</h2><p>Kolejne inicjalizacje<br />ustalonej procedury.</p></div><div><span>03</span><h2>Kontrole anatomii</h2><p>Dopasowane grafy,<br />zakres uczenia, baseline’y.</p></div><div><span>04</span><h2>Generalizacja</h2><p>Nowe pary, X i stany;<br />własne odpowiedzi w sekwencji.</p></div></div>
      <div class="research-question"><span class="eyebrow">DOCELOWE PYTANIE</span><p>Czy — i w jakich warunkach —<br /><b>struktura connectomu pomaga w obliczeniach?</b></p></div>
      <p class="caption">Kolejne serie po analizie pierwszego długiego biegu. Mały graf losowy nie zastępuje kontroli topologii pełnej skali.</p>`,
    notes: 'Około 60 s, potem pytania. Najpierw analizujemy długi przebieg. Jeśli obie straty spadają, możemy zaplanować dalsze uczenie; jeśli train jest dobry, a val słaby, badamy przeuczenie. Po ustaleniu procedury planujemy powtórzenia i kontrolowane porównania. Zakres uczenia: sam odczyt; wejścia i odczyt; obecna uczona dynamika. Końcowe testy nie służą do strojenia. Rollout mierzy kumulowanie błędów własnych odpowiedzi. Publikacyjny wniosek wymaga kontroli, nie samego uruchomienia dużego grafu.',
    source: 'docs/plan_connectome.md · docs/hipotezy.md · docs/dalszy_plan.md',
  },
];
