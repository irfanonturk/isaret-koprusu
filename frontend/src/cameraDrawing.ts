import type { Tracking } from "./types";
import type { OverlayTracking } from "./handOverlay";
const EDGES = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  [5, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  [9, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  [13, 17],
  [0, 17],
  [17, 18],
  [18, 19],
  [19, 20],
];
export function captureFrame(
  video: HTMLVideoElement,
  canvas: HTMLCanvasElement,
  fullFrame?: HTMLCanvasElement,
): string | null {
  if (video.readyState < 2 || !video.videoWidth || !video.videoHeight)
    return null;
  const scale = Math.min(480 / video.videoWidth, 640 / video.videoHeight);
  canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
  canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  if (fullFrame) {
    if (fullFrame.width !== video.videoWidth)
      fullFrame.width = video.videoWidth;
    if (fullFrame.height !== video.videoHeight)
      fullFrame.height = video.videoHeight;
    fullFrame.getContext("2d")!.drawImage(video, 0, 0);
  }
  ctx.drawImage(fullFrame || video, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.7).split(",")[1];
}
export function drawTracking(
  canvas: HTMLCanvasElement,
  tracking: Tracking | OverlayTracking,
  showPoints: boolean,
  showTrail: boolean,
  history: Map<string, [number, number][]>,
) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const { width: w, height: h } = canvas;
  ctx.clearRect(0, 0, w, h);
  for (const hand of tracking.hands) {
    const points = hand.landmarks;
    const wrist = points[0];
    if (!wrist) continue;
    const key = "overlayId" in hand ? String(hand.overlayId) : hand.side;
    const trail = history.get(key) || [];
    trail.push([wrist[0], wrist[1]]);
    if (trail.length > 14) trail.shift();
    history.set(key, trail);
    const colorIndex =
      "colorIndex" in hand ? hand.colorIndex : hand.side === "Left" ? 0 : 1;
    const color = colorIndex === 0 ? "#62e8c7" : "#c0adff";
    if (showTrail && trail.length > 1) {
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(2, w / 180);
      ctx.globalAlpha = 0.5;
      ctx.beginPath();
      trail.forEach((p, i) =>
        i ? ctx.lineTo(p[0] * w, p[1] * h) : ctx.moveTo(p[0] * w, p[1] * h),
      );
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
    if (!showPoints) continue;
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(2, w / 240);
    ctx.lineCap = "round";
    for (const [a, b] of EDGES) {
      if (!points[a] || !points[b]) continue;
      ctx.beginPath();
      ctx.moveTo(points[a][0] * w, points[a][1] * h);
      ctx.lineTo(points[b][0] * w, points[b][1] * h);
      ctx.stroke();
    }
    for (const point of points) {
      ctx.beginPath();
      ctx.arc(point[0] * w, point[1] * h, Math.max(3, w / 150), 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = "#152238";
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }
  for (const side of history.keys())
    if (
      !tracking.hands.some(
        (h) => ("overlayId" in h ? String(h.overlayId) : h.side) === side,
      )
    )
      history.delete(side);
}
