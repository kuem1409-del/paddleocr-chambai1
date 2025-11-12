from fastapi import FastAPI, File, UploadFile
from paddleocr import PaddleOCR
import uvicorn

app = FastAPI()

# Khởi tạo 1 lần thôi, tiếng Việt + xoay ảnh tự động
ocr = PaddleOCR(use_angle_cls=True, lang='vi', use_gpu=False, det_limit_side_len=960, rec_batch_num=6)

@app.post("/ocr")
async def ocr_image(file: UploadFile = File(...)):
    contents = await file.read()
    result = ocr.ocr(contents, cls=True)
    
    text = ""
    for line in result[0]:
        text += line[1][0] + "\n"
    
    return {"text": text.strip() if text.strip() else "(Không đọc được chữ)"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
