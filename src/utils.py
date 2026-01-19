from email import message_from_bytes

import fitz
from huggingface_hub import InferenceClient
from loguru import logger

from src.config import settings


def extract_text_from_pdf(content_bytes):
    """Extracts text from each page of a PDF."""
    text = ""
    # Open the PDF from memory
    with fitz.open(stream=content_bytes, filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()
    return text


def extract_text_from_eml(content_bytes):
    """Extracts the body (plain text or HTML) from an EML file."""
    msg = message_from_bytes(content_bytes)
    text_content = []

    if msg.is_multipart():
        for part in msg.walk():
            # Look for the text body parts
            content_type = part.get_content_type()
            content_disposition = str(part.get("Content-Disposition"))

            if content_type == "text/plain" and "attachment" not in content_disposition:
                text_content.append(part.get_payload(decode=True).decode(errors='ignore'))
    else:
        text_content.append(msg.get_payload(decode=True).decode(errors='ignore'))
    
    return "\n".join(text_content)


CANDIDATE_LABELS=["requires action or response", "greeting, gratitude, or small talk"]
MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli" # "facebook/bart-large-mnli"

def classify_text(text_to_classify: str):
    with InferenceClient(api_key=settings.HF_TOKEN) as hf_client:
        logger.debug(f"{text_to_classify=}")


        ans = hf_client.zero_shot_classification(
            text_to_classify,
            CANDIDATE_LABELS,
            model=MODEL_NAME
        )

        logger.debug(f"{ans=}")

        return "productive" if ans[0].label == "requires action or response" else "unproductive"
