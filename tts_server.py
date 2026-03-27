"""
HKNU TTS Server
- 모델  : faster-qwen3-tts (로컬 실행)
- 프레임: FastAPI + uv
- 기능  : 문장 단위 스트리밍 / 순차 처리 / 생성 시간 로깅
"""

import asyncio
import io
import json
import logging
import re
import threading
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

from dotenv import load_dotenv
from faster_qwen3_tts import FasterQwen3TTS

load_dotenv()


# ── 로깅 ──────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("tts_server")


# ── 설정 ──────────────────────────────────────────────────────────────────────

import argparse
import os

HOST           = os.getenv("TTS_HOST", "0.0.0.0")
MODEL_ID       = os.getenv("TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-0.6B-Base")
LANGUAGE       = os.getenv("TTS_LANGUAGE", "Korean")
CHUNK_SIZE     = int(os.getenv("TTS_CHUNK_SIZE", "4"))
REF_AUDIO_PATH = os.getenv("TTS_REF_AUDIO", "Topaz.wav")
REF_TEXT       = os.getenv("TTS_REF_TEXT", "하층 구역 어딘가에 거대한 병기 공장이 있었다는 사실도 알고 계시죠? 그곳엔... 정말 많은 병기가 잠들어 있어요. 군단의 선발대 정도는 거뜬히 부술 정도로요.")

# 문장 경계 부호 (, 제외)
SENTENCE_END_RE = re.compile(r'[.。?？!！"""」』\n]')

# 이모지 제거
EMOJI_RE = re.compile(
    "[\U00010000-\U0010ffff"
    "\U0001f600-\U0001f64f"
    "\U0001f300-\U0001f5ff"
    "\U0001f680-\U0001f6ff"
    "\U0001f1e0-\U0001f1ff"
    "\u2600-\u26ff\u2700-\u27bf]+",
    flags=re.UNICODE,
)

# TTS 최소 의미 글자 수 (이 미만이면 스킵)
MIN_TTS_LEN = 2


# ── 오디오 변환 ────────────────────────────────────────────────────────────────

def to_wav_bytes(audio: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf.read()


def clean_for_tts(text: str) -> Optional[str]:
    """이모지 제거 후 의미 있는 텍스트만 반환. 짧으면 None."""
    text = EMOJI_RE.sub("", text).strip()
    if len(text) < MIN_TTS_LEN:
        return None
    return text


# ── TTS 엔진 ──────────────────────────────────────────────────────────────────

class TTSEngine:
    def __init__(self):
        self.model: Optional[FasterQwen3TTS] = None

    def load(self):
        logger.info(f"모델 로딩: {MODEL_ID}")
        t = time.time()
        self.model = FasterQwen3TTS.from_pretrained(MODEL_ID)
        logger.info(f"모델 로딩 완료: {time.time()-t:.2f}s")

    def stream(self, text: str):
        """동기 제너레이터 → (ndarray, sr, timing) 순서로 yield"""
        yield from self.model.generate_voice_clone_streaming(
            text=text,
            language=LANGUAGE,
            ref_audio=REF_AUDIO_PATH,
            ref_text=REF_TEXT,
            chunk_size=CHUNK_SIZE,
        )

    def generate(self, text: str) -> tuple[np.ndarray, int]:
        """전체 오디오 한 번에 반환"""
        audio_list, sr = self.model.generate_voice_clone(
            text=text,
            language=LANGUAGE,
            ref_audio=REF_AUDIO_PATH,
            ref_text=REF_TEXT,
        )
        return audio_list[0], sr


engine = TTSEngine()

# 전역 락: TTS는 한 번에 하나만 실행 (다른 요청은 대기)
tts_lock = asyncio.Semaphore(1)


# ── 동기 제너레이터 → 비동기 이터레이터 변환 ────────────────────────────────

async def async_stream(text: str) -> AsyncIterator[bytes]:
    """
    blocking 제너레이터를 별도 스레드에서 돌리고
    각 청크를 WAV bytes 로 변환해 비동기로 yield.
    """
    q: asyncio.Queue = asyncio.Queue(maxsize=8)
    loop = asyncio.get_running_loop()

    def _run():
        try:
            for audio, sr, _ in engine.stream(text):
                fut = asyncio.run_coroutine_threadsafe(q.put(to_wav_bytes(audio, sr)), loop)
                fut.result(timeout=10.0)
        except Exception as e:
            asyncio.run_coroutine_threadsafe(q.put(e), loop).result(timeout=5.0)
        finally:
            asyncio.run_coroutine_threadsafe(q.put(None), loop).result(timeout=5.0)

    t = threading.Thread(target=_run, daemon=True)
    t.start()

    while True:
        item = await q.get()
        if item is None:
            break
        if isinstance(item, Exception):
            raise item
        yield item


# ── 문장 버퍼 ─────────────────────────────────────────────────────────────────

class SentenceBuffer:
    """LLM 스트리밍 텍스트를 받아 문장 부호에서 잘라 반환"""

    def __init__(self):
        self._buf = ""

    def push(self, chunk: str) -> list[str]:
        self._buf += chunk
        sentences = []
        while m := SENTENCE_END_RE.search(self._buf):
            sentence = self._buf[: m.end()].strip()
            self._buf = self._buf[m.end():]
            cleaned = clean_for_tts(sentence)
            if cleaned:
                logger.info(f"[문장 분리] {cleaned!r}")
                sentences.append(cleaned)
        return sentences

    def flush(self) -> Optional[str]:
        s = self._buf.strip()
        self._buf = ""
        return clean_for_tts(s) if s else None


# ── Lifespan ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.load()
    # 레퍼런스 오디오 캐시 워밍업 (첫 사용자 지연 방지)
    logger.info("레퍼런스 오디오 캐시 워밍업 시작...")
    try:
        for _ in engine.stream("안녕하세요."):
            pass
        logger.info("레퍼런스 오디오 캐시 워밍업 완료")
    except Exception as e:
        logger.warning(f"캐시 워밍업 실패 (무시): {e}")
    yield
    logger.info("서버 종료")


# ── FastAPI ────────────────────────────────────────────────────────────────────

app = FastAPI(title="HKNU TTS Server", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── HTTP 엔드포인트 (단발 요청) ────────────────────────────────────────────────

class TTSRequest(BaseModel):
    text: str


@app.post("/tts")
async def tts_one_shot(req: TTSRequest) -> Response:
    """텍스트 전체를 받아 WAV 파일로 반환"""
    if not req.text.strip():
        raise HTTPException(400, "text가 비어있습니다.")

    logger.info(f"[HTTP] 합성 시작: {len(req.text)}자 | {req.text!r}")
    t = time.time()

    async with tts_lock:
        audio, sr = await asyncio.to_thread(engine.generate, req.text)

    elapsed = time.time() - t
    logger.info(f"[HTTP] 합성 완료: {elapsed:.3f}s | {req.text!r}")

    return Response(content=to_wav_bytes(audio, sr), media_type="audio/wav")


# ── WebSocket 엔드포인트 (스트리밍) ───────────────────────────────────────────

@app.websocket("/tts/ws")
async def tts_ws(websocket: WebSocket):
    """
    스트리밍 TTS WebSocket.

    클라이언트 → 서버 (JSON):
      {"type": "text",  "text": "LLM이 보내는 텍스트 청크"}
      {"type": "flush"}   ← 버퍼 남은 것 즉시 처리
      {"type": "done"}    ← 세션 종료

    서버 → 클라이언트:
      binary frame                        : WAV 오디오 청크
      {"type": "sentence_done", "sentence": "...", "elapsed": 1.23}
      {"type": "all_done"}
    """
    await websocket.accept()
    logger.info(f"WebSocket 연결: {websocket.client}")
    buf = SentenceBuffer()

    async def send_tts(sentence: str):
        t = time.time()

        async with tts_lock:
            async for wav_chunk in async_stream(sentence):
                await websocket.send_bytes(wav_chunk)

        elapsed = time.time() - t
        logger.info(f"[TTS 완료] {elapsed:.3f}s ← {sentence!r}")
        await websocket.send_json({
            "type": "sentence_done",
            "sentence": sentence,
            "elapsed": round(elapsed, 3),
        })

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            t = msg.get("type", "")

            if t == "text":
                for sentence in buf.push(msg.get("text", "")):
                    await send_tts(sentence)

            elif t == "flush":
                if s := buf.flush():
                    await send_tts(s)
                await websocket.send_json({"type": "all_done"})

            elif t == "done":
                if s := buf.flush():
                    await send_tts(s)
                await websocket.send_json({"type": "all_done"})
                break

    except WebSocketDisconnect:
        logger.info(f"WebSocket 종료: {websocket.client}")
    except Exception:
        logger.exception("WebSocket 오류")
        await websocket.close(code=1011)


# ── 헬스체크 ──────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL_ID}


# ── 실행 ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=int(os.getenv("TTS_PORT", "8765")))
    args = parser.parse_args()
    logger.info(f"TTS 서버 시작: {HOST}:{args.port}")
    uvicorn.run("tts_server:app", host=HOST, port=args.port, reload=False, log_level="info")


if __name__ == "__main__":
    main()
