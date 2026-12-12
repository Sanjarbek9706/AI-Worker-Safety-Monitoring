'use client';

import { useEffect, useRef, useState } from 'react';
import { io } from 'socket.io-client';

const API = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:3001';

type Severity = 'danger' | 'warning' | 'info';
type Detection = { label: string; confidence: number; bbox: [number, number, number, number] };
type SafetyEvent = { title: string; detail: string; severity: Severity };
type Alert = SafetyEvent & { time: string };

const BAD = new Set(['fire', 'no_helmet', 'no_vest', 'no_gloves', 'no_boots', 'no_goggle']);
const BEEP_INTERVAL_MS = 2500;

export default function Home() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const runningRef = useRef(false);
  const audioRef = useRef<AudioContext | null>(null);
  const lastBeepRef = useRef(0);

  const [running, setRunning] = useState(false);
  const [active, setActive] = useState<SafetyEvent[]>([]);
  const [log, setLog] = useState<Alert[]>([]);
  const [error, setError] = useState('');

  useEffect(() => {
    const socket = io(API);
    socket.on('alert', (a: Alert) => setLog((prev) => [a, ...prev].slice(0, 30)));
    return () => {
      socket.disconnect();
    };
  }, []);

  function beep(danger: boolean) {
    const ctx = audioRef.current;
    const now = Date.now();
    if (!ctx || now - lastBeepRef.current < BEEP_INTERVAL_MS) return;
    lastBeepRef.current = now;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = danger ? 'sawtooth' : 'square';
    osc.frequency.value = danger ? 880 : 520;
    gain.gain.value = 0.15;
    osc.connect(gain).connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + (danger ? 0.8 : 0.35));
  }

  function draw(detections: Detection[]) {
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext('2d')!;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.font = '14px system-ui';
    for (const d of detections) {
      const [x, y, w, h] = [d.bbox[0] * 640, d.bbox[1] * 480, d.bbox[2] * 640, d.bbox[3] * 480];
      const color = BAD.has(d.label) ? '#dc2626' : '#16a34a';
      const text = `${d.label} ${d.confidence.toFixed(2)}`;
      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.strokeRect(x, y, w, h);
      ctx.fillStyle = color;
      ctx.fillRect(x, Math.max(y - 20, 0), ctx.measureText(text).width + 8, 20);
      ctx.fillStyle = '#fff';
      ctx.fillText(text, x + 4, Math.max(y - 5, 15));
    }
  }

  async function loop() {
    const grab = document.createElement('canvas');
    grab.width = 640;
    grab.height = 480;
    while (runningRef.current) {
      grab.getContext('2d')!.drawImage(videoRef.current!, 0, 0, 640, 480);
      const blob = await new Promise<Blob | null>((r) => grab.toBlob(r, 'image/jpeg', 0.8));
      if (!blob) continue;
      const form = new FormData();
      form.append('image', blob, 'frame.jpg');
      try {
        const res = await fetch(`${API}/api/detect`, { method: 'POST', body: form });
        if (!res.ok) throw new Error((await res.json()).message ?? res.statusText);
        const data: { detections: Detection[]; events: SafetyEvent[] } = await res.json();
        if (!runningRef.current) break;
        draw(data.detections);
        const alerts = data.events.filter((e) => e.severity !== 'info');
        setActive(alerts);
        if (alerts.length) beep(alerts.some((e) => e.severity === 'danger'));
        setError('');
      } catch (e) {
        setError(`Xato: ${e instanceof Error ? e.message : 'backend javob bermadi'}`);
        await new Promise((r) => setTimeout(r, 1000));
      }
    }
  }

  async function start() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
      videoRef.current!.srcObject = stream;
      await videoRef.current!.play();
      audioRef.current ??= new AudioContext();
      runningRef.current = true;
      setRunning(true);
      loop();
    } catch {
      setError("Kameraga ruxsat berilmadi");
    }
  }

  function stop() {
    runningRef.current = false;
    setRunning(false);
    setActive([]);
    (videoRef.current?.srcObject as MediaStream | null)?.getTracks().forEach((t) => t.stop());
    if (videoRef.current) videoRef.current.srcObject = null;
    canvasRef.current?.getContext('2d')?.clearRect(0, 0, 640, 480);
  }

  const level: Severity | '' = active.some((e) => e.severity === 'danger')
    ? 'danger'
    : active.length
      ? 'warning'
      : '';

  return (
    <main>
      <section>
        <h1>안전 AI — 실시간 모니터링</h1>
        <div className={`stage ${level}`}>
          <video ref={videoRef} muted playsInline />
          <canvas ref={canvasRef} width={640} height={480} />
          {level && (
            <div className={`banner ${level}`}>
              ⚠ 경고: {active.map((e) => e.title).join(' · ')}
            </div>
          )}
        </div>
        <p>
          {running ? (
            <button className="stop" onClick={stop}>중지</button>
          ) : (
            <button onClick={start}>카메라 시작</button>
          )}
        </p>
        {error && <div className="error">{error}</div>}
      </section>

      <section className="log">
        <h1>이벤트 기록</h1>
        <ul>
          {log.map((a, i) => (
            <li key={i} className={a.severity}>
              <b>{a.title}</b> — {a.detail}
              <br />
              <small>{new Date(a.time).toLocaleTimeString()}</small>
            </li>
          ))}
        </ul>
      </section>
    </main>
  );
}
