"""Detekcja obiektów na nagraniu z drona FPV.

Czyta film klatka po klatce (OpenCV), wykrywa obiekty modelem z Hugging Face
i zapisuje nowy film z ramkami wokół wykrytych obiektów.
"""

import sys

import cv2
import torch
from PIL import Image
from transformers import pipeline

# ---------- USTAWIENIA (zmieniaj tutaj) ----------
FILM_WEJSCIOWY = "PICT0001.AVI"        # film do przetworzenia
FILM_WYJSCIOWY = "wynik.AVI"      # tu zapisze się wynik
MODEL = "PekingU/rtdetr_r50vd"    # inne: "hustvl/yolos-small", "hustvl/yolos-tiny"
PROG_PEWNOSCI = 0.5               # pokazuj tylko obiekty z pewnością >= 50%
CO_ILE_KLATEK = 1                 # 1 = każda klatka, 2 = co druga (szybciej)
POKAZ_PODGLAD = True              # okno z podglądem na żywo (wyjście: klawisz q)
# --------------------------------------------------


def zaladuj_model():
    """Ładuje model z Hugging Face. Używa karty graficznej, jeśli jest dostępna."""
    if torch.cuda.is_available():
        urzadzenie = 0
        print(f"Używam GPU: {torch.cuda.get_device_name(0)}")
    else:
        urzadzenie = -1
        print("UWAGA: nie wykryto GPU, używam CPU (będzie wolno).")
    return pipeline("object-detection", model=MODEL, device=urzadzenie)


def wykryj(detektor, klatka):
    """Zwraca listę wykrytych obiektów dla jednej klatki (obraz z OpenCV)."""
    # OpenCV trzyma kolory jako BGR, a model oczekuje RGB
    obraz = Image.fromarray(cv2.cvtColor(klatka, cv2.COLOR_BGR2RGB))
    wyniki = detektor(obraz)
    return [w for w in wyniki if w["score"] >= PROG_PEWNOSCI]


def narysuj_ramki(klatka, wyniki):
    """Rysuje ramki i podpisy na klatce."""
    for w in wyniki:
        b = w["box"]
        lewo, gora = int(b["xmin"]), int(b["ymin"])
        prawo, dol = int(b["xmax"]), int(b["ymax"])
        napis = f'{w["label"]} {w["score"]:.2f}'

        cv2.rectangle(klatka, (lewo, gora), (prawo, dol), (0, 255, 0), 2)
        cv2.putText(
            klatka,
            napis,
            (lewo, max(gora - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
    return klatka


def main():
    wejscie = sys.argv[1] if len(sys.argv) > 1 else FILM_WEJSCIOWY

    detektor = zaladuj_model()

    wideo = cv2.VideoCapture(wejscie)
    if not wideo.isOpened():
        print(f"Nie mogę otworzyć pliku: {wejscie}")
        return

    szerokosc = int(wideo.get(cv2.CAP_PROP_FRAME_WIDTH))
    wysokosc = int(wideo.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = wideo.get(cv2.CAP_PROP_FPS) or 30
    liczba_klatek = int(wideo.get(cv2.CAP_PROP_FRAME_COUNT))

    zapis = cv2.VideoWriter(
        FILM_WYJSCIOWY,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (szerokosc, wysokosc),
    )

    numer = 0
    ostatnie_wyniki = []

    while True:
        ok, klatka = wideo.read()
        if not ok:
            break  # koniec filmu

        # Detekcja tylko co N-tą klatkę, w pozostałych używamy poprzednich wyników
        if numer % CO_ILE_KLATEK == 0:
            ostatnie_wyniki = wykryj(detektor, klatka)

        klatka = narysuj_ramki(klatka, ostatnie_wyniki)
        zapis.write(klatka)

        if POKAZ_PODGLAD:
            cv2.imshow("Detekcja FPV (q = wyjscie)", klatka)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        numer += 1
        if numer % 30 == 0:
            print(f"Przetworzono {numer}/{liczba_klatek} klatek")

    wideo.release()
    zapis.release()
    cv2.destroyAllWindows()
    print(f"Gotowe! Wynik zapisany w: {FILM_WYJSCIOWY}")


if __name__ == "__main__":
    main()
