from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import os
import shutil
from deepface import DeepFace
from PIL import Image

import uvicorn

app = FastAPI()

# Allow CORS for front-end communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Directory to temporarily store uploaded files
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

def validate_image(file: UploadFile):
    """
    Validate that the uploaded file is an image and is not corrupted.
    """
    try:
        # Check file content type
        if file.content_type not in ["image/jpeg", "image/png"]:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file type: {file.content_type}. Only JPEG and PNG are supported."
            )
        
        # Check if the file is a valid image using PIL
        file.file.seek(0)  # Reset file pointer to the beginning
        Image.open(file.file).verify()
        file.file.seek(0)  # Reset file pointer to the beginning again for further processing
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file. Please upload a valid JPEG or PNG image."
        )

@app.post("/compare-faces/")
async def compare_faces(
    id_photo: UploadFile = File(...),
    live_photo: UploadFile = File(...)
):
    """
    Endpoint to compare ID photo and live photo for face authentication.
    """
    try:
        # Validate that both images are uploaded
        if not id_photo or not live_photo:
            raise HTTPException(
                status_code=400,
                detail="Both ID photo and live photo are required."
            )
        
        # Validate the uploaded images
        validate_image(id_photo)
        validate_image(live_photo)

        # Save ID photo
        id_photo_path = os.path.join(UPLOAD_DIR, id_photo.filename)
        with open(id_photo_path, "wb") as buffer:
            shutil.copyfileobj(id_photo.file, buffer)
        
        # Save live photo
        live_photo_path = os.path.join(UPLOAD_DIR, live_photo.filename)
        with open(live_photo_path, "wb") as buffer:
            shutil.copyfileobj(live_photo.file, buffer)

        # Perform face verification using DeepFace
        result = DeepFace.verify(
            img1_path=id_photo_path,
            img2_path=live_photo_path,
            model_name="Facenet",
            enforce_detection=True
        )

        # Calculate similarity and determine match
        similarity = 1 - result['distance']
        is_match = similarity >= 0.7  # Default threshold for verification

        # Clean up temporary files
        os.remove(id_photo_path)
        os.remove(live_photo_path)

        return JSONResponse({
            "match": is_match,
            "message": "✅ Verified!" if is_match else "❌ Not matched",
            "similarity_score": round(similarity, 2)
        })

    except HTTPException as http_err:
        # Handle validation errors with proper status codes
        raise http_err
    except Exception as e:
        # Handle other unexpected errors
        error_msg = str(e).lower()
        if "face could not be detected" in error_msg:
            raise HTTPException(
                status_code=400,
                detail="⚠️ No face detected! Please look directly at the camera."
            )
        raise HTTPException(
            status_code=500,
            detail=f"⚠️ Server error: {str(e)}"
        )
    
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)