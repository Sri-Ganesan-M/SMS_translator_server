from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from IndicTransToolkit.processor import IndicProcessor
import uvicorn
import logging
import os

# --- Configuration ---
# Set up logging to see server activity
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# IMPORTANT: Replace with your actual Hugging Face token
# It's better to load this from an environment variable for security
HF_TOKEN = os.getenv("HF_TOKEN")

# A list of supported language codes for validation
SUPPORTED_LANG_CODES = [
    "eng_Latn", "hin_Deva", "tel_Telu", "mal_Mlym", "kan_Knda", "tam_Taml"
]

# Initialize the FastAPI app
app = FastAPI(
    title="IndicTrans2 Translation API",
    description="An API to serve a fine-tuned IndicTrans2 model.",
    version="1.1.0",
)

# This dictionary will hold our loaded model to prevent reloading on every request
model_cache = {}

# --- Pydantic Models (Data Validation) ---
class TranslationRequest(BaseModel):
    text: str = Field(..., min_length=1, description="The message to be translated.")
    source_language: str = Field(..., description="Language code of the input message.")
    target_language: str = Field(..., description="Language code to translate the message into.")

class TranslationResponse(BaseModel):
    translated_text: str

# --- Model Loading Logic ---
@app.on_event("startup")
def load_model():
    """
    Loads the model, tokenizer, and processor into the `model_cache`
    when the server starts.
    """
    logger.info("Server starting up. Loading translation model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Use your fine-tuned model path or the base model
    # For production, you'd upload your fine-tuned model to Hugging Face
    # and use its name here, e.g., "YourUsername/sms_finetuned_any_to_any_model_final"
    model_name = "ai4bharat/indictrans2-en-indic-dist-200M"

    try:
        # Load using the token, as confirmed working in your notebook
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True, token=HF_TOKEN
        )
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, trust_remote_code=True, token=HF_TOKEN
        )

        model_cache["tokenizer"] = tokenizer
        model_cache["model"] = model
        model_cache["model"].to(device)
        model_cache["model"].eval()
        model_cache["processor"] = IndicProcessor(inference=True)
        model_cache["device"] = device
        
        logger.info(f"Model '{model_name}' loaded successfully on device: {device}")
    except Exception as e:
        logger.error(f"Fatal error during model loading: {e}", exc_info=True)
        raise

# --- API Endpoints ---
@app.get("/", tags=["Health Check"])
def read_root():
    """A simple endpoint to check if the server is running."""
    return {"status": "ok", "message": "Translation API is online."}

@app.post("/translate", response_model=TranslationResponse, tags=["Translation"])
def translate_message(request: TranslationRequest):
    logger.info(f"Received request: {request.text[:50]}... | To: {request.target_language}")

    if request.source_language not in SUPPORTED_LANG_CODES:
        raise HTTPException(status_code=400, detail="Invalid source language code.")
    if request.target_language not in SUPPORTED_LANG_CODES:
        raise HTTPException(status_code=400, detail="Invalid target language code.")

    try:
        ip = model_cache["processor"]
        tokenizer = model_cache["tokenizer"]
        model = model_cache["model"]
        device = model_cache["device"]

        # 1. Pre-process the input message
        preprocessed_input = ip.preprocess_batch(
            [request.text], src_lang=request.source_language, tgt_lang=request.target_language
        )

        # 2. Tokenize the text for the model
        inputs = tokenizer(preprocessed_input, return_tensors="pt", padding=True).to(device)

        # 3. Generate the translation
        with torch.no_grad():
            output_tokens = model.generate(
                **inputs, max_length=256, num_beams=5, early_stopping=True, use_cache=False
            )

        # 4. Decode and clean up the output
        decoded_text = tokenizer.batch_decode(
            output_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )

        # 5. Post-process for the final result
        final_translation = ip.postprocess_batch(decoded_text, lang=request.target_language)

        logger.info("Translation successful.")
        return {"translated_text": final_translation[0]}

    except Exception as e:
        logger.error(f"Error during translation: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="An internal error occurred during translation.")