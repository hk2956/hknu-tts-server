"""
HKNU TTS Server
- 모델  : faster-qwen3-tts (로컬 실행)
- 프레임: FastAPI + uv
- 기능  : 문장 단위 스트리밍 / 순차 처리 / 생성 시간 로깅
"""

import argparse
import asyncio
import io
import json
import logging
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

import librosa
import numpy as np
import soundfile as sf
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from faster_qwen3_tts import FasterQwen3TTS
from pydantic import BaseModel

load_dotenv()


# ── 로깅 ──────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("tts_server")


# ── 설정 ──────────────────────────────────────────────────────────────────────

HOST           = os.getenv("TTS_HOST", "0.0.0.0")
MODEL_ID       = os.getenv("TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-0.6B-Base")
LANGUAGE       = os.getenv("TTS_LANGUAGE", "Korean")
CHUNK_SIZE     = int(os.getenv("TTS_CHUNK_SIZE", "4"))
SPEED          = float(os.getenv("TTS_SPEED", "1.0"))
REF_AUDIO_PATH = os.getenv("TTS_REF_AUDIO", "Topaz.wav")
REF_TEXT       = os.getenv("TTS_REF_TEXT", "하층 구역 어딘가에 거대한 병기 공장이 있었다는 사실도 알고 계시죠? 그곳엔... 정말 많은 병기가 잠들어 있어요. 군단의 선발대 정도는 거뜬히 부술 정도로요.")
# 클라이언트가 아무 메시지도 안 보낼 때 연결을 끊는 대기 시간 (초)
WS_IDLE_TIMEOUT = int(os.getenv("TTS_WS_IDLE_TIMEOUT", "60"))
# 허용할 CORS 출처 (쉼표 구분). 미설정 시 전체 허용
_cors_env = os.getenv("TTS_CORS_ORIGINS", "")
CORS_ORIGINS: list[str] = [o.strip() for o in _cors_env.split(",") if o.strip()] or ["*"]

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

# 단독 자모 (ㅎㅎ, ㅋㅋ, ㅠㅠ 등) 및 ASCII 이모티콘 (^^, ~~ 등) 제거
JAMO_RE = re.compile(r'[\u3131-\u318E]+')
ASCII_EMOTICON_RE = re.compile(r'\^+|~{2,}')

# TTS 최소 의미 글자 수 (이 미만이면 스킵)
MIN_TTS_LEN = 2


# ── 오디오 변환 ────────────────────────────────────────────────────────────────

def to_wav_bytes(audio: np.ndarray, sr: int) -> bytes:
    if SPEED != 1.0:
        audio = librosa.effects.time_stretch(audio.astype(np.float32), rate=SPEED)
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf.read()


def clean_for_tts(text: str) -> Optional[str]:
    """이모지·단독자모·ASCII 이모티콘 제거 후 의미 있는 텍스트만 반환. 짧으면 None."""
    text = EMOJI_RE.sub("", text)
    text = JAMO_RE.sub("", text)
    text = ASCII_EMOTICON_RE.sub("", text).strip()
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

# 현재 활성 WebSocket 연결 수
active_connections = 0


# ── 동기 제너레이터 → 비동기 이터레이터 변환 ────────────────────────────────

async def async_stream(text: str) -> AsyncIterator[bytes]:
    """
    blocking 제너레이터를 별도 스레드에서 돌리고
    각 청크를 WAV bytes 로 변환해 비동기로 yield.
    """
    q: asyncio.Queue = asyncio.Queue()  # 무제한 큐 - 스레드 블로킹 없음
    loop = asyncio.get_running_loop()
    cancelled = threading.Event()
    def _run():
        try:
            for audio, sr, _ in engine.stream(text):
                if cancelled.is_set():
                    break
                asyncio.run_coroutine_threadsafe(q.put(to_wav_bytes(audio, sr)), loop)
        except Exception as e:
            asyncio.run_coroutine_threadsafe(q.put(e), loop)
        finally:
            asyncio.run_coroutine_threadsafe(q.put(None), loop)

    t = threading.Thread(target=_run, daemon=True)
    t.start()

    try:
        while True:
            item = await q.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item
    except Exception:
        cancelled.set()
        raise


# ── 문장 버퍼 ─────────────────────────────────────────────────────────────────

class SentenceBuffer:
    """LLM 스트리밍 텍스트를 받아 문장 부호에서 잘라 반환"""

    MIN_LEN = 5  # 이 미만이면 다음 문장에 붙임

    def __init__(self):
        self._buf = ""
        self._pending = ""  # 짧은 문장 임시 보관

    def push(self, chunk: str) -> list[str]:
        self._buf += chunk
        sentences = []
        while m := SENTENCE_END_RE.search(self._buf):
            sentence = self._buf[: m.end()].strip()
            self._buf = self._buf[m.end():]
            cleaned = clean_for_tts(sentence)
            if not cleaned:
                continue
            if len(cleaned) < self.MIN_LEN:
                self._pending += cleaned + " "
            else:
                if self._pending:
                    cleaned = self._pending.strip() + " " + cleaned
                    self._pending = ""
                logger.debug(f"[문장 분리] {cleaned!r}")
                sentences.append(cleaned)
        return sentences

    def flush(self) -> Optional[str]:
        s = self._buf.strip()
        self._buf = ""
        combined = (self._pending + s).strip()
        self._pending = ""
        return clean_for_tts(combined) if combined else None


# ── Lifespan ───────────────────────────────────────────────────────────────────

def _warmup_sync():
    for _ in engine.stream("안녕하세요."):
        pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.load()
    # 레퍼런스 오디오 캐시 워밍업 (첫 사용자 지연 방지)
    # asyncio.to_thread 로 감싸서 이벤트 루프 블로킹 방지
    logger.info("레퍼런스 오디오 캐시 워밍업 시작...")
    try:
        await asyncio.to_thread(_warmup_sync)
        logger.info("레퍼런스 오디오 캐시 워밍업 완료")
    except Exception as e:
        logger.warning(f"캐시 워밍업 실패 (무시): {e}")
    yield
    logger.info("서버 종료")


# ── FastAPI ────────────────────────────────────────────────────────────────────

app = FastAPI(title="HKNU TTS Server", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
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
    global active_connections
    await websocket.accept()
    active_connections += 1
    logger.info(f"WebSocket 연결: {websocket.client} (현재 접속: {active_connections}명)")
    buf = SentenceBuffer()
    session_gen = [0]
    pending: list[asyncio.Task] = []
    session_start: list[float] = []   # 첫 text 수신 시각
    sentence_count = [0]              # 세션 내 처리 문장 수
    first_sent = [False]              # 첫 문장 전송 여부
    batch_buf: list[str] = []         # 2번째 문장 이후 배치 버퍼

    async def send_tts(sentence: str, gen: int):
        wait_start = time.time()
        async with tts_lock:
            if session_gen[0] != gen:
                return
            wait_elapsed = time.time() - wait_start
            t = time.time()
            async for wav_chunk in async_stream(sentence):
                if session_gen[0] != gen:
                    return
                await websocket.send_bytes(wav_chunk)
        if session_gen[0] != gen:
            return
        elapsed = time.time() - t
        sentence_count[0] += 1
        wait_info = f" (대기 {wait_elapsed:.2f}s)" if wait_elapsed > 0.1 else ""
        logger.info(f"[TTS 완료] {elapsed:.3f}s{wait_info} ← {sentence!r}")
        await websocket.send_json({
            "type": "sentence_done",
            "sentence": sentence,
            "elapsed": round(elapsed, 3),
        })

    def launch_tts(sentence: str):
        """send_tts를 백그라운드 태스크로 실행 → 메시지 루프 비차단"""
        task = asyncio.create_task(send_tts(sentence, session_gen[0]))
        pending.append(task)

    def enqueue_sentence(sentence: str):
        """첫 문장은 즉시, 이후는 2문장씩 묶어서 TTS"""
        if not first_sent[0]:
            first_sent[0] = True
            launch_tts(sentence)
        else:
            batch_buf.append(sentence)
            if len(batch_buf) >= 2:
                launch_tts(" ".join(batch_buf))
                batch_buf.clear()

    def flush_batch():
        """배치 버퍼에 남은 문장 처리"""
        if batch_buf:
            launch_tts(" ".join(batch_buf))
            batch_buf.clear()

    def cancel_all():
        """진행 중·대기 중인 TTS 태스크 전부 중단"""
        session_gen[0] += 1
        for task in pending:
            task.cancel()
        pending.clear()

    try:
        while True:
            pending[:] = [t for t in pending if not t.done()]

            try:
                raw = await asyncio.wait_for(
                    websocket.receive_text(), timeout=WS_IDLE_TIMEOUT
                )
            except asyncio.TimeoutError:
                logger.warning(f"WebSocket 유휴 타임아웃 ({WS_IDLE_TIMEOUT}s): {websocket.client}")
                await websocket.close(code=1001)
                return
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                logger.warning(f"잘못된 JSON 수신: {raw!r}")
                await websocket.send_json({"type": "error", "message": "잘못된 JSON 형식입니다."})
                continue
            t = msg.get("type", "")

            if t == "text":
                if not session_start:
                    session_start.append(time.time())
                for sentence in buf.push(msg.get("text", "")):
                    enqueue_sentence(sentence)

            elif t == "flush":
                if s := buf.flush():
                    enqueue_sentence(s)
                flush_batch()
                first_sent[0] = False
                gen_snap = session_gen[0]
                tasks_snap = list(pending)
                t0 = session_start[0] if session_start else time.time()
                n = sentence_count[0]
                session_start.clear()
                sentence_count[0] = 0
                pending.clear()
                async def _flush_done(tasks=tasks_snap, gen=gen_snap, t0=t0, n=n):
                    await asyncio.gather(*tasks, return_exceptions=True)
                    if session_gen[0] == gen:
                        total = time.time() - t0
                        logger.info(f"[세션 완료] {sentence_count[0] + n}문장 / {total:.2f}s ← {websocket.client}")
                        await websocket.send_json({"type": "all_done"})
                asyncio.create_task(_flush_done())

            elif t == "cancel":
                cancel_all()
                buf = SentenceBuffer()
                batch_buf.clear()
                first_sent[0] = False
                logger.debug(f"[Cancel] 세션 취소: gen={session_gen[0]}")

            elif t == "ping":
                await websocket.send_json({"type": "pong"})

            elif t == "done":
                if s := buf.flush():
                    enqueue_sentence(s)
                flush_batch()
                first_sent[0] = False
                gen_snap = session_gen[0]
                tasks_snap = list(pending)
                t0 = session_start[0] if session_start else time.time()
                n = sentence_count[0]
                session_start.clear()
                sentence_count[0] = 0
                pending.clear()
                await asyncio.gather(*tasks_snap, return_exceptions=True)
                if session_gen[0] == gen_snap:
                    total = time.time() - t0
                    logger.info(f"[세션 완료] {n}문장 / {total:.2f}s ← {websocket.client}")
                    await websocket.send_json({"type": "all_done"})
                break

    except WebSocketDisconnect:
        logger.info(f"WebSocket 종료: {websocket.client}")
    except Exception:
        logger.exception("WebSocket 오류")
        await websocket.close(code=1011)
    finally:
        cancel_all()
        active_connections -= 1
        logger.info(f"WebSocket 해제: {websocket.client} (현재 접속: {active_connections}명)")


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
