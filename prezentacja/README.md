# Mucha, która liczy: prezentacja (punkt kontrolny)

Slajdy w przeglądarce. Część 1: model (Patryk, do 10 min), część 2: OpenGL od podstaw (Wojciech), część 3: demo.

Wymaga Node 23.6+ (uruchamia TypeScript bez kompilacji; na Node 22 dodaj `--experimental-strip-types`).

```sh
npm install        # raz, instaluje serwer (hono)
npm start          # http://localhost:4318
```

- ← → / spacja: kolejny slajd, `F`: pełny ekran, `N`: notatki prelegenta, `T`: reset timera.
- Timer w lewym dolnym rogu liczy od otwarcia strony; ↺ albo `T` go zeruje.
- `?only=w-phong` pokazuje jeden slajd (np. do zrzutów ekranu).
- Treść wszystkich slajdów: `src/slides.ts`. Obrazki: `public/` (np. `public/fly_ours.png`; można podmienić na zrzut z aplikacji).
- Liczby Patryka pochodzą z `docs/skrypt_punkt_kontrolny.md` i `docs/wyniki_auto.md` w repo PatrykMiko/Intelligent-fly.
