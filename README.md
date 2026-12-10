# Text Detection and Extraction with OpenCV

Read an image, extract its text with Tesseract OCR, and draw a box around every detected word.

## 1. Install Tesseract (system program, not a pip package)
| OS | Command |
|----|---------|
| Ubuntu / Debian | `sudo apt install tesseract-ocr` |
| macOS | `brew install tesseract` |
| Windows | Install from the UB Mannheim builds, then add the install folder to PATH |

## 2. Install Python packages
```bash
pip install -r requirements.txt
```

## 3. Run
Put your image here (default name `script.jpeg`), then:
```bash
python text_detection.py                       # uses script.jpeg
python text_detection.py photo.png --preprocess --min-conf 40
python text_detection.py photo.png --no-show   # no plot window
```
Output: text printed in the terminal, plus `detected_text.jpg` with boxes.

| Option | Meaning |
|--------|---------|
| `--preprocess` | grayscale + Otsu threshold before OCR (helps on noisy scans) |
| `--min-conf N` | skip words below confidence N |
| `--lang` | Tesseract language code (default `eng`) |
| `--output` | output image path |
