import base64
import binascii
from typing import Annotated

import magic
from fastapi import Body, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import InferenceTimeoutError
from huggingface_hub.errors import HfHubHTTPError
from loguru import logger
from pydantic import BaseModel

from src.utils import classify_text, extract_text_from_eml, extract_text_from_pdf

app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class FileUpload(BaseModel):
    filename: str
    base64_data: str

# Define allowed MIME types
ALLOWED_TYPES = {
    "text/plain": "txt",
    "application/pdf": "pdf",
    "message/rfc822": "eml"
}

@app.post("/upload")
def upload_file(payload: FileUpload):
    try:
        # 1. Decode the base64 string
        # This handles strings with or without the "data:image/png;base64," header
        if "," in payload.base64_data:
            header, encoded = payload.base64_data.split(",")
        else:
            encoded = payload.base64_data
            
        decoded_file = base64.b64decode(encoded)
        
        # 2. Identify the file type using magic bytes
        mime_type = magic.from_buffer(decoded_file, mime=True)
        
        logger.debug(f"{mime_type=}")
        
        # 3. Validation Logic
        if mime_type not in ALLOWED_TYPES:
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported file type: {mime_type}. Only txt, pdf, and eml are allowed."
            )
        
        file_info = {
            "filename": payload.filename,
            "detected_mime": mime_type,
            "extension": ALLOWED_TYPES[mime_type],
            "file_size_bytes": len(decoded_file)
        }

        logger.debug(f"{file_info=}")

        match file_info["extension"]:
            case "pdf":
                text = extract_text_from_pdf(decoded_file)
            case "eml":
                text = extract_text_from_eml(decoded_file)
            case "txt":
                text = decoded_file.decode("utf8") # Just convert utf8

        ans = classify_text(text)

        return ans

    except binascii.Error as err:
        logger.debug(f"{payload.base64_data=}")
        raise HTTPException(status_code=400, detail="Invalid base64 data or file corruption.")


@app.post("/text")
def text(text_to_classify: Annotated[str, Body(..., embed=True)]):
    try:
        text_to_classify = text_to_classify.strip()

        if not len(text_to_classify):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="String cannot be empty.")

        ans = classify_text(text_to_classify)

        return ans
    
    except InferenceTimeoutError as err:
        #If the model is unavailable or the request times out.
        logger.error(err)

        raise HTTPException(status_code=408, detail="Connection with huggingface has timed out.")

    except HfHubHTTPError as err:
        # If the request fails with an HTTP error status code other than HTTP 503.
        logger.error(err)

        raise HTTPException(status_code=err.response.status_code, detail=err.response.text)