# Checkpoint 2 — model na pełnym connectomie

Samodzielna prezentacja przeglądarkowa, oparta na formie `../prezentacja/`: ciepłe tło, niebieski akcent
części modelowej, klawiatura, timer i notatki prelegenta. Oryginalna prezentacja pozostaje niezmieniona.
Nowa część obejmuje **11 slajdów, około 10–12 minut**, bez części OpenGL.

Stan danych: **21 listopada 2026**. Długi trening na różnorodnych danych jest **planem**, nie wykonanym wynikiem.
Zakończone są: punkt odniesienia na grafie losowym, import, pilotaż pełnego MaleCNS, diagnostyka zapamiętania
oraz porównanie wydajności. Slajdy przyszłych eksperymentów mają etykietę **PLAN**.

## Uruchomienie

Node 23.6+ (sprawdzono Node 24.22.3). Z nowego terminala:

```bash
cd /home/patryk-mikos/PycharmProjects/Intelligent-fly/prezentacja2
npm ci
npm start
```

Otwórz **http://localhost:4319**. Inny port niż pierwsza prezentacja (4318) pozwala korzystać z obu.
Serwer nasłuchuje lokalnie. `Ctrl+C` go zatrzymuje. Tryb aktualizacji podczas edycji: `npm run dev`;
po zmianach odśwież przeglądarkę. Slajdy, wykresy i style nie wymagają połączenia z internetem.

## Sterowanie i przenoszenie

- **← / →**, PageUp/PageDown lub spacja: nawigacja; Home/End: pierwszy/ostatni slajd.
- **N**: notatki prelegenta; Escape zamyka notatki.
- **F**: pełny ekran; **T** lub ↺: reset timera.
- Przyciski na dole zapewniają tę samą obsługę myszą.
- `http://localhost:4319/#diagnostyka` otwiera konkretny slajd.
- `http://localhost:4319/?only=wydajnosc` renderuje tylko wskazany slajd.

Wersja bez serwera, np. do skopiowania na inny komputer:

```bash
npm run build
```

Otwórz `dist/index.html` bezpośrednio w przeglądarce. Przenoś **cały katalog `dist/`** — zawiera także
style, skrypt i wykresy. Budowanie nie wymaga lokalnych danych `runs/` ani Pythona.
Drukowanie przeglądarką (Ctrl+P → PDF) korzysta z osobnego układu 16:9, jednego slajdu na stronę,
bez notatek i panelu sterowania. Włącz grafikę tła, jeśli przeglądarka jej nie drukuje domyślnie.

## Treść slajdów

| # | ID | Temat |
|---|---|---|
| 1 | `cel` | Przypomnienie: zadanie, wejścia i model |
| 2 | `poprzednio` | Wynik z poprzedniej prezentacji i ówczesne wyzwania |
| 3 | `procedura` | Doprowadzenie procedury uczenia do stabilności |
| 4 | `punkt-odniesienia` | 15 potwierdzeń na grafie losowym |
| 5 | `connectome` | Pełny MaleCNS: skala i zakres uczenia |
| 6 | `pilot` | Ukończony pilotaż 200 kroków i niska jakość |
| 7 | `diagnostyka` | Uczenie 32 przykładów na całym grafie, stop w kroku 575 |
| 8 | `wydajnosc` | Przyspieszenie pełnego batcha 6,46× |
| 9 | `stan` | Co potwierdziliśmy, co pozostaje otwarte |
| 10 | `dlugi-trening` | Plan 5000 dodatkowych aktualizacji, około 20–24 h |
| 11 | `dalej` | Powtarzalność, kontrole anatomii, generalizacja i rollout |

Treść oraz notatki: `src/slides.ts`. Układ: `src/app.css`. Obsługa: `src/app.js`.
`src/render.ts` jest wspólny dla serwera i eksportu offline.

## Wyniki i źródła

- Poprzedni checkpoint: `../prezentacja/src/slides.ts`, slajdy `p-graph` i `p-conclusions`.
  75,7% ±14,5 pp to Rate one-hot na małym grafie, pięć ziaren; nowsze wyniki binary mają inny protokół.
- [Punkt odniesienia na grafie losowym](../docs/kontrola_slabych_ziaren.md).
- [Wyniki pełnego connectomu](../docs/wyniki_connectome.md).
- [Dalszy plan](../docs/dalszy_plan.md) i [zakres badań](../docs/plan_connectome.md).
- `public/evidence.json`: metryki użyte w wykresach oraz ścieżki i SHA-256 źródłowych plików wyników.

Trzy wykresy SVG wygenerowano narzędziem Matplotlib z rzeczywistych zapisów pilotażu, diagnostyki i pomiaru.
Aby odtworzyć je w kopii z lokalnymi `runs/` i Pythonem z Matplotlib:

```bash
python scripts/figures.py
```

Ta komenda wyłącznie czyta wyniki i tworzy zasoby prezentacji; nie trenuje modelu.
Nie przedstawiamy zapamiętania 32 przykładów jako generalizacji, a szybszego porcjowania jako poprawy jakości.
Przykład 37 + 13 = 50 na pierwszym slajdzie objaśnia zadanie; nie jest inferencją uruchamianą w przeglądarce.

## Sprawdzenie przed przekazaniem

Zweryfikowano w Chromium wszystkie 11 slajdów przy oknach 1280×720, 1366×768, 1920×1080 i 390×844:
brak przepełnienia treści, nachodzenia na stopki i brakujących wykresów. Sprawdzono klawiaturę,
przyciski, notatki, timer, pojedynczy slajd, nieznany identyfikator, otwarcie wersji offline i PDF
(11 stron, proporcje 16:9). Nie odnotowano błędów JavaScript. Wersja na wąskim ekranie skaluje całą planszę;
do wygodnego prezentowania użyj monitora lub projektora w orientacji poziomej.
