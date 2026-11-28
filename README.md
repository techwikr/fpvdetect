# Detekcja obiektów na nagraniu z drona FPV

Skrypt w Pythonie, który wykrywa obiekty (np. ludzi, samochody) na filmie z drona FPV
i zapisuje nowy film z ramkami wokół wykrytych obiektów.

**Użyte technologie:** Python, OpenCV, Hugging Face Transformers (RT-DETR), PyTorch.

## Jak uruchomić

```bash
python -m venv venv
venv\Scripts\activate
# zainstaluj PyTorch z CUDA według instrukcji na pytorch.org, potem:
pip install -r requirements.txt
```

Wrzuć film jako `lot.mp4` do folderu projektu i uruchom:

```bash
python main.py
# lub z własnym plikiem:
python main.py moj_film.mp4
```

Wynik zapisze się w pliku `wynik.mp4`.

## Ustawienia

Na górze `main.py` możesz zmienić model, próg pewności i to, co ile klatek
wykonywana jest detekcja (szybsze działanie).

## blurred image

![Przykład działania](images/wynik_zblurowany.png)


## Ograniczenia

Model uczył się na zbiorze COCO, więc rozpoznaje m.in. ludzi, samochody, rowery i ptaki,
ale nie zna drzew ani bramek FPV.

## Plany

- [ ] Fine-tuning na własnych zdjęciach bramek FPV
- [ ] Interfejs w Gradio
- [ ] Wersja działająca w czasie rzeczywistym
