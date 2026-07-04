import google.generativeai as genai
import easyocr
import cv2
import os
import re
import json
import uuid
import numpy as np
import pandas as pd

from datetime import datetime
from tempfile import NamedTemporaryFile

from dotenv import load_dotenv

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse

# ---------------------------------------------------
# FastAPI Initialization
# ---------------------------------------------------

app = FastAPI(
    title="AI Invoice Extractor API",
    description="Invoice OCR + Gemini AI",
    version="2.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------
# Configuration
# ---------------------------------------------------

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

reader = None
use_gemini = False

# ---------------------------------------------------
# Initialize Gemini
# ---------------------------------------------------

def initialize_gemini():
    global use_gemini

    if not GEMINI_API_KEY:
        print("❌ GEMINI_API_KEY not found.")
        return

    try:
        genai.configure(api_key=GEMINI_API_KEY)

        model = genai.GenerativeModel("gemini-2.5-flash")

        model.generate_content("Hello")

        print("✅ Gemini initialized successfully")

        use_gemini = True

    except Exception as e:
        print("❌ Gemini initialization failed")
        print(e)
        use_gemini = False


# ---------------------------------------------------
# Initialize EasyOCR
# ---------------------------------------------------

def initialize_ocr():
    global reader

    print("Loading EasyOCR...")

    reader = easyocr.Reader(
        ['en'],
        gpu=False
    )

    print("✅ EasyOCR Ready")
# ---------------------------------------------------
# Image Preprocessing
# ---------------------------------------------------

def preprocess_image(image):
    """Improve OCR accuracy"""
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        denoised = cv2.fastNlMeansDenoising(
            gray,
            None,
            10,
            7,
            21
        )

        binary = cv2.adaptiveThreshold(
            denoised,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2
        )

        kernel = np.ones((1, 1), np.uint8)

        processed = cv2.erode(
            cv2.dilate(binary, kernel, iterations=1),
            kernel,
            iterations=1
        )

        return [gray, binary, processed]

    except Exception:
        return [image]


# ---------------------------------------------------
# OCR
# ---------------------------------------------------
def process_image(image_path):

    image = cv2.imread(image_path)

    if image is None:
        print("❌ OpenCV could not read the image.")
        return ""

    print("✅ Image loaded successfully")

    # Ensure OCR reader is initialized in worker processes
    if reader is None:
        try:
            print("OCR reader not initialized — initializing now...")
            initialize_ocr()
        except Exception as e:
            print("Failed to initialize OCR reader:", e)
            return ""

    all_text = ""

    for img in preprocess_image(image):

        try:
            if reader is None:
                raise RuntimeError("OCR reader is None")

            result = reader.readtext(img, detail=0)

            print("OCR Result:", result)

            # result may be a list of strings or tuples depending on detail
            if isinstance(result, list):
                try:
                    all_text += " ".join([r for r in result if isinstance(r, str)]) + "\n"
                except Exception:
                    # Fallback: stringify entries
                    all_text += " ".join([str(r) for r in result]) + "\n"
            else:
                all_text += str(result) + "\n"

        except Exception as e:
            print("OCR Error:", e)

    print("Final OCR Text:", all_text)

    return all_text.strip()

# ---------------------------------------------------
# Invoice Number
# ---------------------------------------------------

def extract_invoice_number(text):

    patterns = [

        r"(?:invoice|bill|receipt).*?(\d{3,10})",

        r"(?:invoice no|invoice number|inv no).*?(\d+)",

        r"\b\d{6,10}\b"

    ]

    candidates = []

    for pattern in patterns:

        matches = re.findall(
            pattern,
            text,
            re.IGNORECASE
        )

        candidates.extend(matches)

    if len(candidates):

        return max(candidates, key=len)

    return "N/A"


# ---------------------------------------------------
# Date
# ---------------------------------------------------

def extract_date(text):

    patterns = [

        r"\d{2}/\d{2}/\d{4}",

        r"\d{2}-\d{2}-\d{4}",

        r"\d{2}/\d{2}/\d{2}",

        r"\d{2}-\d{2}-\d{2}"

    ]

    for pattern in patterns:

        match = re.search(pattern, text)

        if match:
            return match.group()

    return "N/A"


# ---------------------------------------------------
# Time
# ---------------------------------------------------

def extract_time(text):

    match = re.search(

        r"\d{1,2}:\d{2}(?::\d{2})?\s?(AM|PM)?",

        text,

        re.IGNORECASE

    )

    if match:

        return match.group()

    return "N/A"


# ---------------------------------------------------
# GST
# ---------------------------------------------------

def extract_gst(text):

    match = re.search(

        r"[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][0-9A-Z]Z[0-9A-Z]",

        text

    )

    if match:

        return match.group()

    return "N/A"


# ---------------------------------------------------
# Amount Extraction
# ---------------------------------------------------

def extract_amount(text, keyword):

    pattern = rf"{keyword}[:\s₹RsINR.]*(\d[\d,]*\.?\d*)"

    match = re.search(
        pattern,
        text,
        re.IGNORECASE
    )

    if not match:
        return "N/A"

    value = match.group(1)

    if value is None:
        return "N/A"

    return value.replace(",", "")


# ---------------------------------------------------
# Product Extraction
# ---------------------------------------------------

def extract_products(text):

    products = []

    pattern = re.finditer(

        r"(\d+)\s+(.+?)\s+(\d+\.\d{2})\s+(\d+\.\d{2})",

        text

    )

    for match in pattern:

        qty, name, unit, total = match.groups()

        products.append({

            "product_name": name,

            "quantity": qty,

            "unit_price": unit,

            "total_price": total

        })

    return products


# ---------------------------------------------------
# Structured Extraction
# ---------------------------------------------------

def extract_fields(text):

    lines = [

        line.strip()

        for line in text.split("\n")

        if line.strip()

    ]

    return {

        "invoice_info": {

            "invoice_number": extract_invoice_number(text),

            "invoice_date": extract_date(text),

            "invoice_time": extract_time(text)

        },

        "company_info": {

            "name": lines[0] if lines else "N/A",

            "gst_number": extract_gst(text)

        },

        "financial_info": {

            "subtotal": extract_amount(text, "subtotal"),

            "tax_amount": extract_amount(text, "gst|tax|vat"),

            "total_amount": extract_amount(text, "grand total|total|amount due"),

            "payment_method": "N/A"

        },

        "products": extract_products(text)

    }
# ---------------------------------------------------
# Gemini Enhancement
# ---------------------------------------------------

def enhance_with_gemini(ocr_text, data):

    if not use_gemini:
        return data

    try:

        model = genai.GenerativeModel("gemini-2.5-flash")

        prompt = f"""
You are an Invoice AI.

OCR TEXT:

{ocr_text}

Current JSON:

{json.dumps(data,indent=2)}

Instructions

1. Correct OCR mistakes.
2. Do not invent data.
3. Keep same JSON structure.
4. Return ONLY JSON.
"""

        response = model.generate_content(prompt)

        output = response.text.strip()

        if output.startswith("```json"):
            output = output.replace("```json","").replace("```","").strip()

        elif output.startswith("```"):
            output = output.replace("```","").strip()

        return json.loads(output)

    except Exception as e:

        print("Gemini Enhancement Failed")

        print(e)

        return data


# ---------------------------------------------------
# Enhancement Wrapper
# ---------------------------------------------------

def enhance_data(ocr_text,data):

    return enhance_with_gemini(
        ocr_text,
        data
    )


# ---------------------------------------------------
# Health Check
# ---------------------------------------------------

@app.get("/api/health")
async def health():

    return {

        "status":"running",

        "ocr":"ready",

        "gemini":"connected" if use_gemini else "disabled",

        "version":"2.0.0",

        "timestamp":datetime.now().isoformat()

    }


# ---------------------------------------------------
# Models
# ---------------------------------------------------

@app.get("/api/models")
async def models():

    return {

        "active_model":"gemini-2.5-flash",

        "ocr":"EasyOCR"

    }


# ---------------------------------------------------
# Invoice Extraction
# ---------------------------------------------------

@app.post("/api/extract")
async def extract_invoice(

        file:UploadFile=File(...),

        use_ai:bool=True,

        output_format:str="json",

        save_to_file:bool=True

):

    content_type = file.content_type or ""

    if not content_type.startswith("image/"):

        raise HTTPException(
            status_code=400,
            detail="Only image files allowed."
        )

    extension=os.path.splitext(file.filename)[1].lower()

    temp_file=None

    try:

        temp_file=f"temp_{uuid.uuid4().hex}{extension}"

        with open(temp_file,"wb") as f:

            f.write(await file.read())

        ocr_text=process_image(temp_file)

        if not ocr_text:
            raise HTTPException(
                status_code=400,
                detail="Failed to extract text from image."
            )

        data=extract_fields(ocr_text)

        if use_ai:

            data=enhance_data(

                ocr_text,

                data

            )

        if save_to_file:

            filename=os.path.join(

                OUTPUT_DIR,

                f"invoice_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

            )

            with open(filename,"w") as f:

                json.dump(

                    data,

                    f,

                    indent=4

                )

            data["saved_file"]=filename

        if output_format=="pretty":

            return {

                "status":"success",

                "formatted":format_structured_data(data),

                "data":data,

                "ocr_text":ocr_text

            }

        return {

            "status":"success",

            "data":data,

            "ocr_text":ocr_text

        }

    finally:

        if temp_file and os.path.exists(temp_file):
            os.remove(temp_file)


# ---------------------------------------------------
# Excel Export
# ---------------------------------------------------

@app.post("/api/export-excel")
async def export_excel(request:Request):

    invoice=await request.json()

    with NamedTemporaryFile(

            delete=False,

            suffix=".xlsx"

    ) as tmp:

        with pd.ExcelWriter(

                tmp.name,

                engine="openpyxl"

        ) as writer:

            pd.DataFrame(

                invoice["invoice_info"].items(),

                columns=["Field","Value"]

            ).to_excel(

                writer,

                sheet_name="Invoice",

                index=False

            )

            pd.DataFrame(

                invoice["company_info"].items(),

                columns=["Field","Value"]

            ).to_excel(

                writer,

                sheet_name="Company",

                index=False

            )

            pd.DataFrame(

                invoice["financial_info"].items(),

                columns=["Field","Value"]

            ).to_excel(

                writer,

                sheet_name="Financial",

                index=False

            )

            if invoice["products"]:

                pd.DataFrame(

                    invoice["products"]

                ).to_excel(

                    writer,

                    sheet_name="Products",

                    index=False

                )

        return FileResponse(

            tmp.name,

            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",

            filename="invoice.xlsx"

        )
# ---------------------------------------------------
# Pretty Output
# ---------------------------------------------------

def format_structured_data(data):

    result = []

    result.append("========== INVOICE ==========\n")

    invoice = data.get("invoice_info", {})

    result.append(f"Invoice Number : {invoice.get('invoice_number','N/A')}")
    result.append(f"Invoice Date   : {invoice.get('invoice_date','N/A')}")
    result.append(f"Invoice Time   : {invoice.get('invoice_time','N/A')}\n")

    company = data.get("company_info", {})

    result.append("========== COMPANY ==========")
    result.append(f"Company Name : {company.get('name','N/A')}")
    result.append(f"GST Number   : {company.get('gst_number','N/A')}\n")

    finance = data.get("financial_info", {})

    result.append("========== FINANCIAL ==========")
    result.append(f"Subtotal : {finance.get('subtotal','N/A')}")
    result.append(f"Tax      : {finance.get('tax_amount','N/A')}")
    result.append(f"Total    : {finance.get('total_amount','N/A')}")
    result.append(f"Payment  : {finance.get('payment_method','N/A')}\n")

    products = data.get("products", [])

    result.append(f"========== PRODUCTS ({len(products)}) ==========")

    for i, product in enumerate(products, start=1):

        result.append(f"\nProduct {i}")

        result.append(f"Name     : {product.get('product_name','N/A')}")
        result.append(f"Quantity : {product.get('quantity','N/A')}")
        result.append(f"Unit     : {product.get('unit_price','N/A')}")
        result.append(f"Total    : {product.get('total_price','N/A')}")

    return "\n".join(result)


# ---------------------------------------------------
# Initialize Models
# ---------------------------------------------------

def initialize_models():

    print("\nInitializing AI Invoice Extractor...\n")

    initialize_gemini()

    initialize_ocr()

    print("\n=================================")
    print("Server Ready")
    print("=================================")

    print("Swagger UI")
    print("http://127.0.0.1:8000/api/docs")

    print("\nHealth Check")
    print("http://127.0.0.1:8000/api/health")

    print("\n=================================\n")


# Ensure models are initialized when FastAPI starts (important for uvicorn reload workers)
@app.on_event("startup")
async def startup_event():
    initialize_models()


# ---------------------------------------------------
# Main
# ---------------------------------------------------

if __name__ == "__main__":

    initialize_models()

    import uvicorn

    uvicorn.run(

        "extract_bill:app",

        host="0.0.0.0",

        port=8000,

        reload=True

    )