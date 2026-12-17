from pathlib import Path
from typing import Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request

import cv2
import matplotlib.pyplot as plt
import numpy as np


TRYB_ZRODLA: str = "auto"

URL_OBRAZU: str = (
    "https://commons.wikimedia.org/wiki/Special:FilePath/"
    "Felis_catus-cat_on_snow.jpg?width=960"
)

SCIEZKA_LOKALNA: str = "obraz_lokalny.jpg"

MAX_SZEROKOSC_PX: int = 1024

USER_AGENT: str = (
    "PodstawyOperacjiNaObrazachPython/1.0 "
    "(https://commons.wikimedia.org/; skrypt edukacyjny)"
)


def pobierz_obraz_z_url(url: str, timeout: int = 15) -> np.ndarray:
    sparsowany = urllib.parse.urlparse(url)
    if sparsowany.scheme not in ("http", "https") or not sparsowany.netloc:
        raise ValueError(f"Nieprawidłowy adres URL: {url}")

    zapytanie = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT},
    )

    try:
        with urllib.request.urlopen(zapytanie, timeout=timeout) as odpowiedz:
            dane_binarne = odpowiedz.read()
    except urllib.error.HTTPError as blad:
        raise RuntimeError(
            f"Błąd HTTP podczas pobierania obrazu ({blad.code}: {blad.reason})."
        ) from blad
    except urllib.error.URLError as blad:
        raise RuntimeError(
            f"Brak połączenia lub błąd sieciowy podczas pobierania obrazu: {blad.reason}"
        ) from blad
    except TimeoutError as blad:
        raise RuntimeError(
            f"Przekroczono limit czasu ({timeout} s) podczas pobierania obrazu."
        ) from blad

    if not dane_binarne:
        raise ValueError("Pobrana odpowiedź z serwera jest pusta.")

    bufor = np.frombuffer(dane_binarne, dtype=np.uint8)
    obraz_bgr = cv2.imdecode(bufor, cv2.IMREAD_COLOR)

    if obraz_bgr is None:
        raise ValueError(
            "Nie udało się zdekodować pobranych danych jako obrazu rastrowego."
        )

    return obraz_bgr


def wczytaj_obraz_lokalny(sciezka: str) -> np.ndarray:
    plik = Path(sciezka)
    if not plik.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku lokalnego: {plik.resolve()}")

    try:
        dane_binarne = plik.read_bytes()
    except OSError as blad:
        raise RuntimeError(f"Nie udało się odczytać pliku '{sciezka}': {blad}") from blad

    bufor = np.frombuffer(dane_binarne, dtype=np.uint8)
    obraz_bgr = cv2.imdecode(bufor, cv2.IMREAD_COLOR)

    if obraz_bgr is None:
        raise ValueError(
            f"Plik '{sciezka}' istnieje, ale nie jest poprawnym obrazem obsługiwanym przez OpenCV."
        )

    return obraz_bgr


def ogranicz_szerokosc(obraz_bgr: np.ndarray, max_szerokosc: int = MAX_SZEROKOSC_PX) -> np.ndarray:
    wysokosc, szerokosc = obraz_bgr.shape[:2]
    if szerokosc <= max_szerokosc:
        return obraz_bgr

    skala = max_szerokosc / float(szerokosc)
    nowa_wysokosc = max(1, int(round(wysokosc * skala)))
    print(
        f"[INFO] Obraz ma szerokość {szerokosc} px (> {max_szerokosc} px). "
        f"Przeskalowano wstępnie do {max_szerokosc}x{nowa_wysokosc} px."
    )
    return cv2.resize(obraz_bgr, (max_szerokosc, nowa_wysokosc), interpolation=cv2.INTER_AREA)


def wczytaj_obraz(
    tryb: str = TRYB_ZRODLA,
    url: str = URL_OBRAZU,
    sciezka_lokalna: str = SCIEZKA_LOKALNA,
) -> Tuple[np.ndarray, str]:
    tryb = tryb.strip().lower()
    if tryb not in ("auto", "url", "lokalny"):
        raise ValueError(
            f"Nieznany tryb źródła '{tryb}'. Dozwolone wartości: 'auto', 'url', 'lokalny'."
        )

    if tryb == "url":
        obraz = pobierz_obraz_z_url(url)
        return ogranicz_szerokosc(obraz), f"URL ({url})"

    if tryb == "lokalny":
        obraz = wczytaj_obraz_lokalny(sciezka_lokalna)
        return ogranicz_szerokosc(obraz), f"plik lokalny ({sciezka_lokalna})"

    try:
        print(f"[INFO] Pobieranie obrazu z URL: {url}")
        obraz = pobierz_obraz_z_url(url)
        return ogranicz_szerokosc(obraz), f"URL ({url})"
    except Exception as blad_url:
        print(f"[OSTRZEŻENIE] Nie udało się pobrać obrazu z URL: {blad_url}")
        print(f"[INFO] Próba wczytania obrazu lokalnego (fallback): {sciezka_lokalna}")
        try:
            obraz = wczytaj_obraz_lokalny(sciezka_lokalna)
            return ogranicz_szerokosc(obraz), f"plik lokalny - fallback ({sciezka_lokalna})"
        except Exception as blad_lokalny:
            raise RuntimeError(
                "Nie udało się wczytać obrazu ani z adresu URL, ani z pliku lokalnego.\n"
                f"  - Błąd URL: {blad_url}\n"
                f"  - Błąd lokalny: {blad_lokalny}\n"
                "Wskazówka: sprawdź połączenie z internetem / poprawność URL "
                f"lub wgraj plik '{sciezka_lokalna}' do katalogu roboczego."
            ) from blad_lokalny


def wyswietl_obraz(
    obraz: np.ndarray,
    tytul: str,
    czy_skala_szarosci: bool = False,
) -> None:
    wysokosc, szerokosc = obraz.shape[:2]
    kanaly = 1 if obraz.ndim == 2 else obraz.shape[2]

    plt.figure(figsize=(8, 6))
    if czy_skala_szarosci or obraz.ndim == 2:
        plt.imshow(obraz, cmap="gray", vmin=0, vmax=255)
    else:
        obraz_rgb = cv2.cvtColor(obraz, cv2.COLOR_BGR2RGB)
        plt.imshow(obraz_rgb)

    plt.title(f"{tytul}\nRozdzielczość: {szerokosc} × {wysokosc} px | Kanały: {kanaly}")
    plt.xlabel("Szerokość [px]")
    plt.ylabel("Wysokość [px]")
    plt.tight_layout()
    plt.show()


def przetworz_obraz(obraz_bgr: np.ndarray) -> np.ndarray:
    wysokosc, szerokosc = obraz_bgr.shape[:2]

    nowa_szerokosc = max(1, int(szerokosc * 0.5))
    nowa_wysokosc = max(1, int(wysokosc * 0.5))
    obraz_zmniejszony = cv2.resize(
        obraz_bgr,
        (nowa_szerokosc, nowa_wysokosc),
        interpolation=cv2.INTER_AREA,
    )

    obraz_szary = cv2.cvtColor(obraz_zmniejszony, cv2.COLOR_BGR2GRAY)
    obraz_obrocony = cv2.rotate(obraz_szary, cv2.ROTATE_90_CLOCKWISE)

    return obraz_obrocony


def wyswietl_macierz_obrazu(obraz: np.ndarray, rozmiar_wycinka: int = 10) -> None:
    print("\n" + "=" * 65)
    print("INFORMACJE O MACIERZY OBRAZU WYNIKOWEGO")
    print("=" * 65)
    print(f"Kształt macierzy (shape): {obraz.shape}  -> (wysokość, szerokość)")
    print(f"Typ danych (dtype):       {obraz.dtype}")
    print(f"Liczba wymiarów (ndim):   {obraz.ndim}")
    print(f"Liczba pikseli (size):    {obraz.size}")
    print(
        f"Wartości pikseli:         min={obraz.min()}, max={obraz.max()}, "
        f"średnia={obraz.mean():.2f}"
    )

    print("\nSkrócony podgląd całej macierzy NumPy:")
    with np.printoptions(edgeitems=4, threshold=50, linewidth=100):
        print(obraz)

    w = min(rozmiar_wycinka, obraz.shape[0])
    k = min(rozmiar_wycinka, obraz.shape[1])
    print(f"\nFragment macierzy (lewy górny narożnik {w}×{k} pikseli):")
    with np.printoptions(linewidth=120):
        print(obraz[:w, :k])
    print("=" * 65)


def main() -> Optional[np.ndarray]:
    try:
        obraz_oryginalny, zrodlo = wczytaj_obraz(
            tryb=TRYB_ZRODLA,
            url=URL_OBRAZU,
            sciezka_lokalna=SCIEZKA_LOKALNA,
        )
    except Exception as blad:
        print(f"\n[BŁĄD] {blad}")
        return None

    wys_orig, szer_orig = obraz_oryginalny.shape[:2]
    print(f"[OK] Pomyślnie wczytano obraz ze źródła: {zrodlo}")
    print(
        f"     Wymiary wejściowe: {szer_orig} × {wys_orig} px "
        f"| shape={obraz_oryginalny.shape} | dtype={obraz_oryginalny.dtype}"
    )

    wyswietl_obraz(
        obraz_oryginalny,
        tytul="Obraz wejściowy (oryginał)",
        czy_skala_szarosci=False,
    )

    obraz_wynikowy = przetworz_obraz(obraz_oryginalny)
    wys_wyn, szer_wyn = obraz_wynikowy.shape[:2]
    print(
        f"[OK] Zakończono przetwarzanie. "
        f"Wymiary wynikowe: {szer_wyn} × {wys_wyn} px (po skalowaniu 50% i obrocie o 90°)."
    )

    wyswietl_obraz(
        obraz_wynikowy,
        tytul="Obraz wynikowy (50% rozdzielczości, skala szarości, obrót 90° w prawo)",
        czy_skala_szarosci=True,
    )

    wyswietl_macierz_obrazu(obraz_wynikowy, rozmiar_wycinka=10)

    return obraz_wynikowy


if __name__ == "__main__":
    main()
