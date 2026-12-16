import re
from pathlib import Path
import fitz


def clean_text(text):
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    return text.strip()


def load_txt(file_path):
    path = Path(file_path)

    with open(path, "r", encoding="utf-8") as file:
        raw_text = file.read()

    document = {
        "page_content": clean_text(raw_text),
        "metadata": {
            "source": path.name,
            "file_type": path.suffix.lower()
        }
    }

    return [document]


def load_pdf(file_path):
    path = Path(file_path)

    documents = []

    # Open PDF
    pdf = fitz.open(path)

    # Extract each page separately
    for page_number, page in enumerate(pdf, start=1):

        raw_text = page.get_text()

        cleaned_text = clean_text(raw_text)

        # Skip pages without extractable text
        if not cleaned_text:
            continue

        document = {
            "page_content": cleaned_text,
            "metadata": {
                "source": path.name,
                "file_type": path.suffix.lower(),
                "page": page_number
            }
        }

        documents.append(document)

    pdf.close()

    return documents