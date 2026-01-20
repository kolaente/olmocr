"""
Simple REST API for olmOCR.

Usage:
    python -m olmocr.api

Then POST a PDF to get OCR text:
    curl -X POST -F "file=@document.pdf" http://localhost:8000/ocr
"""

import asyncio
import json
import os
import tempfile
from contextlib import asynccontextmanager
from typing import Optional

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pypdf import PdfReader

from olmocr.data.renderpdf import render_pdf_to_base64png
from olmocr.prompts.prompts import build_no_anchoring_v4_yaml_prompt

# ============================================================================
# CONFIGURATION - Edit these values or set environment variables
# ============================================================================

CONFIG = {
    "server": os.getenv("OLMOCR_SERVER", "https://api.deepinfra.com/v1/openai"),
    "api_key": os.getenv("OLMOCR_API_KEY", ""),  # Set via env var or edit here
    "model": os.getenv("OLMOCR_MODEL", "allenai/olmOCR-2-7B-1025"),
    "temperature": float(os.getenv("OLMOCR_TEMPERATURE", "0.1")),
    "max_tokens": int(os.getenv("OLMOCR_MAX_TOKENS", "4096")),
    "target_image_dim": int(os.getenv("OLMOCR_IMAGE_DIM", "1288")),
    "max_concurrent": int(os.getenv("OLMOCR_MAX_CONCURRENT", "10")),
}

# Global HTTP client and semaphore
http_client: Optional[httpx.AsyncClient] = None
semaphore: Optional[asyncio.Semaphore] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup resources."""
    global http_client, semaphore
    http_client = httpx.AsyncClient(timeout=300)
    semaphore = asyncio.Semaphore(CONFIG["max_concurrent"])
    yield
    await http_client.aclose()


app = FastAPI(
    title="olmOCR API",
    description="Simple API for PDF OCR using olmOCR",
    version="1.0.0",
    lifespan=lifespan,
)


def parse_yaml_response(content: str) -> dict:
    """Parse YAML front matter response from the model."""
    import yaml

    result = {
        "primary_language": None,
        "is_rotation_valid": True,
        "rotation_correction": 0,
        "is_table": False,
        "is_diagram": False,
        "natural_text": content,
    }

    if content.startswith("---\n"):
        try:
            end_index = content.find("\n---", 4)
            if end_index != -1:
                front_matter_str = content[4:end_index]
                text = content[end_index + 4 :].strip()
                front_matter = yaml.safe_load(front_matter_str) or {}
                result.update(front_matter)
                result["natural_text"] = text
        except yaml.YAMLError:
            pass

    return result


async def ocr_single_page(pdf_path: str, page_num: int) -> dict:
    """Process a single page of a PDF."""
    async with semaphore:
        # Render page to base64 PNG
        image_base64 = render_pdf_to_base64png(
            pdf_path,
            page_num=page_num,
            target_longest_image_dim=CONFIG["target_image_dim"],
        )

        # Build request
        prompt = build_no_anchoring_v4_yaml_prompt()
        request_body = {
            "model": CONFIG["model"],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{image_base64}"},
                        },
                    ],
                }
            ],
            "temperature": CONFIG["temperature"],
            "max_tokens": CONFIG["max_tokens"],
        }

        # Build headers
        headers = {"Content-Type": "application/json"}
        if CONFIG["api_key"]:
            headers["Authorization"] = f"Bearer {CONFIG['api_key']}"

        # Make request
        url = CONFIG["server"].rstrip("/")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"

        response = await http_client.post(url, json=request_body, headers=headers)
        response.raise_for_status()
        data = response.json()

        # Extract content
        content = data["choices"][0]["message"]["content"]
        return parse_yaml_response(content)


async def ocr_pdf(pdf_path: str) -> dict:
    """Process all pages of a PDF."""
    reader = PdfReader(pdf_path)
    num_pages = len(reader.pages)

    # Process pages concurrently
    tasks = [ocr_single_page(pdf_path, page_num) for page_num in range(1, num_pages + 1)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Collect text from all pages
    pages = []
    all_text = []

    for i, result in enumerate(results, 1):
        if isinstance(result, Exception):
            pages.append({"page": i, "error": str(result)})
        else:
            pages.append({"page": i, **result})
            if result.get("natural_text"):
                all_text.append(result["natural_text"])

    return {
        "num_pages": num_pages,
        "text": "\n\n".join(all_text),
        "pages": pages,
    }


@app.get("/")
async def root():
    """Health check and info endpoint."""
    return {
        "service": "olmOCR API",
        "status": "running",
        "config": {
            "server": CONFIG["server"],
            "model": CONFIG["model"],
            "target_image_dim": CONFIG["target_image_dim"],
        },
    }


@app.post("/ocr")
async def ocr_endpoint(file: UploadFile = File(...)):
    """
    Process a PDF file and return OCR text.

    Args:
        file: PDF file to process

    Returns:
        JSON with extracted text and per-page metadata
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    # Save uploaded file to temp location
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        result = await ocr_pdf(tmp_path)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)


@app.post("/ocr/text")
async def ocr_text_only(file: UploadFile = File(...)):
    """
    Process a PDF and return just the combined text.

    Args:
        file: PDF file to process

    Returns:
        Plain text response
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        result = await ocr_pdf(tmp_path)
        return {"text": result["text"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)


def main():
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="olmOCR API Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--server", help="Override inference server URL")
    parser.add_argument("--api-key", help="Override API key")
    parser.add_argument("--model", help="Override model name")
    args = parser.parse_args()

    # Override config from CLI args
    if args.server:
        CONFIG["server"] = args.server
    if args.api_key:
        CONFIG["api_key"] = args.api_key
    if args.model:
        CONFIG["model"] = args.model

    print(f"Starting olmOCR API on {args.host}:{args.port}")
    print(f"  Server: {CONFIG['server']}")
    print(f"  Model: {CONFIG['model']}")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
