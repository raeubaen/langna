#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, io
import sys
import json
from PIL import Image
import fitz  # PyMuPDF
from paddleocr import PaddleOCR
import numpy as np

import cv2

# ----------------------------
# CONFIGURAZIONE OCR
# ----------------------------
ocr = PaddleOCR(
    lang='en',           # non influenza testo, può leggere qualsiasi cosa
    use_angle_cls=True,
    det=True,
    rec=True,
    det_db_thresh=0.1,      # default 0.3 → più sensibile
    det_db_box_thresh=0.3,  # default 0.6 → accetta box con conf minore
)


def pdf_to_images(pdf_path):
    images = []
    doc = fitz.open(pdf_path)
    for page in doc:
        pix = page.get_pixmap()  # render page to image
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(img)
    doc.close()
    return images

# ----------------------------
# ROI (opzionale)
# ----------------------------
def select_roi(img):

    img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    cv2.namedWindow("Select ROI", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Select ROI", 800, 600)  # Resize to your desired window size
    # Select ROI
    r = cv2.selectROI("Select ROI", img, fromCenter=False, showCrosshair=False)

    cv2.destroyAllWindows()

    roi = {"x": int(r[0]), "y": int(r[1]), "w": int(r[2]), "h": int(r[3])}
    with open("roi.json", "w") as f:
        json.dump(roi, f)
    print("ROI salvata in roi.json")
    return roi

def save_ocr_txt(ocr_results, output_txt_path):
  with open(output_txt_path, "w", encoding="utf-8") as f:
      for page_idx, page_lines in enumerate(ocr_results):
          f.write(f"--- PAGE {page_idx + 1} ---\n")
          for line in page_lines:
              text = line.get('text', '').strip()
              if text:
                  f.write(text + "\n")
          f.write("\n")
  print(f"OCR text saved to: {output_txt_path}")

def apply_roi(img, roi):
    x, y, w, h = roi['x'], roi['y'], roi['w'], roi['h']
    return img.crop((x, y, x + w, y + h))

def pil_to_pixmap(pil_image):
    """
    Converte una PIL.Image in un Pixmap PyMuPDF.
    Funziona con Pillow >=10 e PyMuPDF >=1.20.
    """
    # Assicurati che l'immagine sia RGB
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")
    
    # Salva PIL in un buffer PNG
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    buf.seek(0)
    
    # Apri il buffer come Pixmap PyMuPDF
    img = fitz.open("png", buf)  # PyMuPDF >1.20 supporta file-like objects
    pix = img[0].get_pixmap()
    img.close()
    return pix


# ----------------------------
# OCR con PaddleOCR
# ----------------------------
def ocr_paddle_image(img_path):
    result = ocr.ocr(img_path, cls=False, rec=True)
    chars = []
    for page in result:             # result può contenere più pagine
        for line in page:           # linea = [box, (text, score)]
            if len(line) != 2:
                continue  # salta eventuali strutture non standard
            box, rec_res = line
            text, score = rec_res
            x1 = min([p[0] for p in box])
            y1 = min([p[1] for p in box])
            x2 = max([p[0] for p in box])
            y2 = max([p[1] for p in box])
            chars.append({
                'text': text,
                'conf': score,
                'bbox': (x1, y1, x2, y2)
            })
    return chars

# ----------------------------
# Funzione per creare PDF selezionabile
# ----------------------------
def create_pdf_from_paddleocr(pil_images, all_chars_pages, output_pdf, fontname="Times-Roman"):
    """
    Creates a PDF from OCR results:
    - Text is invisible but selectable
    - Bounding boxes are visible
    - Comments with OCR text are inserted
    """
    import fitz  # PyMuPDF

    doc = fitz.open()
    
    for i, pil_img in enumerate(pil_images):
        # Ensure RGB
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        width, height = pil_img.size

        # Create page
        page = doc.new_page(width=width, height=height)

        # Insert the image
        pix = pil_to_pixmap(pil_img)
        page.insert_image(page.rect, pixmap=pix)

        # Add OCR overlay
        for char in all_chars_pages[i]:
            text = char['text']
            bbox = char['bbox']
            conf = char['conf']

            x1, y1, x2, y2 = bbox
            rect = fitz.Rect(x1, y1, x2, y2)

            # Draw bounding box (green/yellow)
            color = (0, 1, 0) if conf >= 0.5 else (1, 1, 0)
            page.draw_rect(rect, color=color, width=1)

            # Insert invisible but selectable text
            bbox_width = x2 - x1
            bbox_height = y2 - y1



            # Start with estimated fontsize
            fontsize = max(bbox_height * 0.8, 1)

            # Load font
            font = fitz.Font(fontname)

            # Compute text width in points
            text_width_pts = font.text_length(text, fontsize)

            # Scale fontsize to fit bbox width
            if text_width_pts > 0:
                scale_factor = bbox_width / text_width_pts
                fontsize_scaled = fontsize * scale_factor
            else:
                fontsize_scaled = fontsize

            # Insert invisible selectable text
            page.insert_text(
                (x1, y2-(y2-y1)/2),
                text,
                fontsize=fontsize_scaled,
                fontname=fontname,
                render_mode=3  # invisible but selectable
            )

            # Add a PDF comment/annotation
            page.add_text_annot(rect.tl, text)  # top-left corner of the word

    # Save PDF
    doc.save(output_pdf)
    print(f"PDF saved: {output_pdf}")
    



# ----------------------------
# Pipeline principale
# ----------------------------
def run_pipeline(input_files, roi=None):
    if isinstance(input_files, str):
        input_files = [input_files]

    all_chars_pages = []
    pil_images = []

    for f in input_files:
        if f.lower().endswith(".pdf"):
            images = pdf_to_images(f)  # convert PDF to PIL images
        else:
            images = [Image.open(f)]

        for img in images:
            if roi:
                img = apply_roi(img, roi)
            pil_images.append(img)

            # OCR works on temporary PNG
            temp_path = "temp.png"
            img.save(temp_path)
            chars = ocr_paddle_image(temp_path)
            all_chars_pages.append(chars)

    output_txt = "output_ocr.txt"
    save_ocr_txt(all_chars_pages, output_txt)

    output_pdf = "output.pdf"
    create_pdf_from_paddleocr(pil_images, all_chars_pages, output_pdf)



# ----------------------------
# MAIN
# ----------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python ocr_pipeline_web.py file1.png [file2.jpg ...]")
        sys.exit(1)


    input_files = sys.argv[1:]

    use_roi = input("Vuoi selezionare ROI? (y/n): ").lower() == "y"
    roi_data = None
    if use_roi:
        first_file = input_files[0]
        if first_file.lower().endswith(".pdf"):
            # Convert the first PDF page to PIL image for ROI selection
            images = pdf_to_images(first_file)  # returns list of PIL images
            pil_img_for_roi = images[0]         # first page
        else:
            pil_img_for_roi = Image.open(first_file)

        print(pil_img_for_roi)
        roi_data = select_roi(pil_img_for_roi)

    run_pipeline(input_files, roi_data)
