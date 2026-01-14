from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from app.model import predict_image


app = FastAPI(title="Plant Disease Detection API")


def log_prediction(filename, predicted_class, confidence):
    print(f"{filename}: {predicted_class} ({confidence:.2f})")


@app.get("/")
def home():
    return {"message": "Plant Disease Detection API is running!"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        img_bytes = await file.read()
        predicted_class, confidence = predict_image(img_bytes)
        log_prediction(file.filename, predicted_class, confidence)
        return JSONResponse({
            "filename": file.filename,
            "predicted_class": predicted_class,
            "confidence": confidence
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
