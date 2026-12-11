"""
Bridge between a browser page (mic + speaker) and run_live().

Browser -> Python : binary frames, int16 mono 16 kHz PCM (mic)
Python -> Browser : binary frames, int16 mono 24 kHz PCM (bot voice)
                    text frame "clear" = stop playback now (barge-in)

Requires:  pip install websockets
"""
import asyncio

import websockets

HOST = "127.0.0.1"
PORT = 8765


class BrowserBridge:
    def __init__(self, host: str = HOST, port: int = PORT):
        self.host, self.port = host, port
        self.in_q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self.client = None
        self.server = None

    async def start(self):
        self.server = await websockets.serve(self._handler, self.host, self.port)

    async def _handler(self, ws, path=None):      # `path` for older websockets versions
        self.client = ws
        try:
            async for msg in ws:
                if isinstance(msg, (bytes, bytearray)):
                    if self.in_q.full():
                        self.in_q.get_nowait()    # drop oldest, never build up lag
                    self.in_q.put_nowait(bytes(msg))
        finally:
            if self.client is ws:
                self.client = None

    @property
    def connected(self) -> bool:
        return self.client is not None

    async def send_audio(self, data: bytes):
        ws = self.client
        if ws is not None:
            try:
                await ws.send(data)
            except Exception:
                pass

    async def send_clear(self):
        ws = self.client
        if ws is not None:
            try:
                await ws.send("clear")
            except Exception:
                pass

    async def stop(self):
        if self.server is not None:
            self.server.close()
            try:
                await self.server.wait_closed()
            except Exception:
                pass
            self.server = None


# ---------------------------------------------------------------------
# Browser side: mic capture (AudioWorklet) + playback + level meter.
# Embedded with streamlit.components.v1.html(mic_html(), height=MIC_HEIGHT)
# ---------------------------------------------------------------------
MIC_HEIGHT = 150

_HTML = r"""
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, "Segoe UI", Roboto, sans-serif; }
  .card {
    background: linear-gradient(135deg, #111827, #1f2937);
    color: #e5e7eb; border-radius: 16px; padding: 16px 18px;
    display: flex; flex-direction: column; gap: 14px;
    border: 1px solid rgba(255,255,255,.08);
  }
  .row { display: flex; align-items: center; gap: 12px; }
  button {
    border: 0; border-radius: 10px; padding: 10px 16px; font-size: 14px; font-weight: 600;
    cursor: pointer; color: #fff; background: #6366f1; transition: background .15s, transform .05s;
  }
  button:hover { background: #4f46e5; }
  button:active { transform: scale(.98); }
  button:disabled { cursor: default; opacity: .9; }
  button.on { background: #16a34a; }
  .status { display: flex; align-items: center; gap: 8px; font-size: 13px; color: #cbd5e1; }
  .dot { width: 10px; height: 10px; border-radius: 50%; background: #6b7280; flex: none; }
  .dot.ok   { background: #22c55e; box-shadow: 0 0 0 4px rgba(34,197,94,.22); }
  .dot.wait { background: #f59e0b; box-shadow: 0 0 0 4px rgba(245,158,11,.2); }
  .dot.err  { background: #ef4444; box-shadow: 0 0 0 4px rgba(239,68,68,.2); }
  .meter { height: 8px; background: #0b1220; border-radius: 99px; overflow: hidden; }
  .bar { height: 100%; width: 0%; border-radius: 99px;
         background: linear-gradient(90deg, #22c55e, #a3e635); transition: width .08s linear; }
  .label { font-size: 11px; letter-spacing: .06em; text-transform: uppercase; color: #94a3b8; }
</style>

<div class="card">
  <div class="row">
    <button id="btn">🎤 Enable browser mic</button>
    <div class="status"><span id="dot" class="dot"></span><span id="st">Mic not enabled</span></div>
  </div>
  <div>
    <div class="label" style="margin-bottom:6px;">Mic level</div>
    <div class="meter"><div id="bar" class="bar"></div></div>
  </div>
</div>

<script>
const WS_URL = "__WS_URL__";
const btn = document.getElementById("btn");
const st  = document.getElementById("st");
const dot = document.getElementById("dot");
const bar = document.getElementById("bar");

let ac = null, ws = null, nextT = 0, sources = [], analyser = null;

function setStatus(kind, text) {
  dot.className = "dot " + kind;
  st.textContent = text;
}

const WORKLET = `
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.t = 0; this.acc = 0; this.cnt = 0;
    this.buf = new Int16Array(640);       // 40 ms at 16 kHz
    this.n = 0;
  }
  process(inputs) {
    const x = inputs[0][0];
    if (!x) return true;
    for (let i = 0; i < x.length; i++) {
      this.acc += x[i]; this.cnt++; this.t += 1;
      if (this.t >= this.ratio) {         // box-average decimation
        let s = this.acc / this.cnt;
        s = Math.max(-1, Math.min(1, s));
        this.buf[this.n++] = s < 0 ? s * 32768 : s * 32767;
        this.t -= this.ratio; this.acc = 0; this.cnt = 0;
        if (this.n === this.buf.length) {
          this.port.postMessage(this.buf.slice().buffer);
          this.n = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor("capture", Capture);
`;

function playPcm24k(arrayBuf) {
  const i16 = new Int16Array(arrayBuf);
  const f32 = new Float32Array(i16.length);
  for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768;
  const ab = ac.createBuffer(1, f32.length, 24000);
  ab.copyToChannel(f32, 0);
  const src = ac.createBufferSource();
  src.buffer = ab;
  src.connect(ac.destination);
  const t = Math.max(ac.currentTime + 0.05, nextT);
  src.start(t);
  nextT = t + ab.duration;
  sources.push(src);
  src.onended = () => { sources = sources.filter(s => s !== src); };
}

function clearPlayback() {
  sources.forEach(s => { try { s.stop(); } catch (e) {} });
  sources = [];
  nextT = 0;
}

function connect() {
  ws = new WebSocket(WS_URL);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => setStatus("ok", "Connected. Speak naturally.");
  ws.onmessage = (e) => {
    if (typeof e.data === "string") { if (e.data === "clear") clearPlayback(); }
    else playPcm24k(e.data);
  };
  ws.onclose = () => {
    setStatus("wait", "Mic ready. Press Start in the app.");
    clearPlayback();
    setTimeout(connect, 1000);
  };
  ws.onerror = () => { try { ws.close(); } catch (e) {} };
}

function drawLevel() {
  if (analyser) {
    const data = new Uint8Array(analyser.fftSize);
    analyser.getByteTimeDomainData(data);
    let sum = 0;
    for (let i = 0; i < data.length; i++) { const v = (data[i] - 128) / 128; sum += v * v; }
    const rms = Math.sqrt(sum / data.length);
    bar.style.width = Math.min(100, rms * 400) + "%";
  }
  requestAnimationFrame(drawLevel);
}

btn.onclick = async () => {
  btn.disabled = true;
  setStatus("wait", "Requesting microphone…");
  try {
    ac = new (window.AudioContext || window.webkitAudioContext)();
    await ac.resume();
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true,
               noiseSuppression: true, autoGainControl: true }
    });
    const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
    await ac.audioWorklet.addModule(url);
    const node = new AudioWorkletNode(ac, "capture");
    const srcNode = ac.createMediaStreamSource(stream);
    srcNode.connect(node);
    analyser = ac.createAnalyser();
    analyser.fftSize = 512;
    srcNode.connect(analyser);
    node.port.onmessage = (e) => {
      if (ws && ws.readyState === 1) ws.send(e.data);
    };
    btn.textContent = "✓ Mic enabled";
    btn.classList.add("on");
    setStatus("wait", "Mic ready. Press Start in the app.");
    connect();
    drawLevel();
  } catch (err) {
    setStatus("err", err.message || "Could not access microphone");
    btn.disabled = false;
  }
};
</script>
"""


def mic_html(host: str = HOST, port: int = PORT) -> str:
    return _HTML.replace("__WS_URL__", f"ws://{host}:{port}")