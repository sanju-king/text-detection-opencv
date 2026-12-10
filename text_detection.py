"""Text detection and extraction with OpenCV and Tesseract OCR.

Reads an image, prints the extracted text, draws a box around every detected
word, shows the result, and saves the annotated image.

Usage:
    python text_detection.py                      # uses script.jpeg
    python text_detection.py my_image.png
    python text_detection.py my_image.png --preprocess --min-conf 40 --no-show

Needs the Tesseract OCR program installed on your system (see README).
"""
import argparse
import sys

import cv2
import matplotlib.pyplot as plt
import pytesseract
from pytesseract import Output


def parse_args():
    p = argparse.ArgumentParser(description="Detect and extract text from an image.")
    p.add_argument("image", nargs="?", default="script.jpeg", help="input image (default: script.jpeg)")
    p.add_argument("--output", default="detected_text.jpg", help="annotated image path (default: detected_text.jpg)")
    p.add_argument("--lang", default="eng", help="Tesseract language code (default: eng)")
    p.add_argument("--preprocess", action="store_true", help="grayscale + Otsu threshold before OCR")
    p.add_argument("--min-conf", type=float, default=0, help="skip words below this confidence (default: 0)")
    p.add_argument("--no-show", action="store_true", help="do not open a plot window")
    return p.parse_args()


def prepare_for_ocr(image, preprocess):
    if preprocess:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def draw_word_boxes(image, data, min_conf):
    annotated = image.copy()
    count = 0
    for i, word in enumerate(data["text"]):
        if not word.strip():
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            continue
        if conf < 0 or conf < min_conf:
            continue
        x, y = int(data["left"][i]), int(data["top"][i])
        w, h = int(data["width"][i]), int(data["height"][i])
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 0, 0), 2)
        count += 1
    return annotated, count


def main():
    args = parse_args()

    image = cv2.imread(args.image)
    if image is None:
        sys.exit(f"Error: unable to load image '{args.image}'. Check the path.")

    ocr_image = prepare_for_ocr(image, args.preprocess)

    try:
        text = pytesseract.image_to_string(ocr_image, lang=args.lang)
        data = pytesseract.image_to_data(ocr_image, lang=args.lang, output_type=Output.DICT)
    except pytesseract.TesseractNotFoundError:
        sys.exit("Error: Tesseract is not installed or not on PATH. See README for install steps.")

    print("Extracted Text:")
    print(text.strip())

    annotated, count = draw_word_boxes(image, data, args.min_conf)
    print(f"\nDetected {count} words.")

    if cv2.imwrite(args.output, annotated):
        print(f"Annotated image saved as {args.output}")
    else:
        print("Error: unable to save the annotated image.")

    if not args.no_show:
        plt.figure(figsize=(12, 7))
        plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        plt.title("Text Detection and Extraction")
        plt.axis("off")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
