import pickle
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# تهيئة التطبيق
app = FastAPI(title="نظام التنبؤ بأسعار المنازل API")

# السماح للواجهة الأمامية بالاتصال بالسيرفر دون قيود CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# تعريف هيكلية البيانات المتوقعة من الفرونت إند (تطابق ميزات California Housing)


class HouseInputs(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float


# تحميل الموديل عند بدء تشغيل السيرفر
MODEL_PATH = "house_model.pkl"
model = None

try:
    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)
    print("✅ تم تحميل نموذج الذكاء الاصطناعي بنجاح!")
except FileNotFoundError:
    print(f"❌ تحذير: لم يتم العثور على الملف '{MODEL_PATH}' في المجلد الحالي.")


@app.post("/predict")
def predict(data: HouseInputs):
    global model
    if model is None:
        raise HTTPException(
            status_code=500, detail="نموذج الذكاء الاصطناعي غير محمل على السيرفر. تأكد من وجود ملف house_model.pkl")

    try:
        # ترتيب البيانات في مصفوفة نمباي ثنائية الأبعاد
        input_array = np.array([[
            data.MedInc,
            data.HouseAge,
            data.AveRooms,
            data.AveBedrms,
            data.Population,
            data.AveOccup,
            data.Latitude,
            data.Longitude
        ]])

        # التنبؤ باستخدام XGBoost
        prediction = model.predict(input_array)

        # تحويل السعر الحقيقي (الضرب في 100 ألف دولار حسب طبيعة الداتا سيت)
        final_price = float(prediction[0]) * 100000

        return {"predicted_price": final_price}

    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"حدث خطأ أثناء المعالجة: {str(e)}")


@app.get("/")
def index():
    return {"message": "FastAPI Server هو الآن يعمل بنجاح!"}
