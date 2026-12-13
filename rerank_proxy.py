from fastapi import FastAPI, Request
import httpx, uvicorn

app = FastAPI()
INFINITY_URL = "http://localhost:7997/rerank"

async def _forward(request: Request):
    body = await request.body()
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(INFINITY_URL, content=body,
                                 headers={"Content-Type": "application/json"})
    return resp.json()

@app.post("/v1/rerank")   # если в Dify base URL указан с /v1
async def rerank_v1(request: Request): return await _forward(request)

@app.post("/rerank")      # если base URL указан без /v1
async def rerank_plain(request: Request): return await _forward(request)

@app.get("/health")
async def health(): return {"status": "ok"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8100)  # 0.0.0.0 — важно для Docker