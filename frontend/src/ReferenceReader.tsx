import { useEffect, useRef, useState } from "react";
import {
  getDocument,
  GlobalWorkerOptions,
  type PDFDocumentProxy,
  type RenderTask,
} from "pdfjs-dist";
import workerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import { LoaderCircle, ZoomIn } from "lucide-react";
import { normalizeSearch } from "./text";
import type { ReferenceEntry } from "./types";
GlobalWorkerOptions.workerSrc = workerUrl;
export function ReferenceReader({
  page,
  heading,
  url,
  crop,
  entry,
}: {
  page: number;
  heading: string;
  url: string;
  crop?: [number, number, number, number];
  entry?: ReferenceEntry;
}) {
  const host = useRef<HTMLDivElement>(null),
    [document, setDocument] = useState<PDFDocumentProxy | null>(null),
    [error, setError] = useState(""),
    [loading, setLoading] = useState(true),
    [zoom, setZoom] = useState(1),
    [width, setWidth] = useState(450);
  useEffect(() => {
    let active = true;
    setError("");
    const task = getDocument({
      url,
      disableAutoFetch: true,
      disableStream: true,
    });
    task.promise
      .then((pdf) => {
        if (active) setDocument(pdf);
      })
      .catch((reason) => {
        console.error("Yerel kaynak okuyucu:", reason);
        if (active)
          setError(
            "Yerel kaynak açılamadı. Kurulumu ve başvuru dosyasını kontrol edin.",
          );
      });
    return () => {
      active = false;
      void task.destroy();
    };
  }, [url]);
  useEffect(() => {
    if (!host.current) return;
    const observer = new ResizeObserver((entries) =>
      setWidth(Math.max(220, entries[0].contentRect.width - 24)),
    );
    observer.observe(host.current);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    if (!document) return;
    let cancelled = false;
    let render: RenderTask | undefined;
    setLoading(true);
    setError("");
    host.current?.replaceChildren();
    async function draw() {
      try {
        const source = await document!.getPage(page);
        if (cancelled) return;
        const base = source.getViewport({ scale: 1 });
        const ratio = Math.min(3, Math.max(2, window.devicePixelRatio || 1));
        if (entry?.panels.length) {
          const content = window.document.createDocumentFragment();
          for (const panel of entry.panels) {
            if (cancelled) return;
            const displayWidth =
              Math.min(
                width,
                panel.native_width > 280 ? 360 : 260,
                panel.native_width * 1.4,
              ) * zoom;
            const viewport = source.getViewport({
              scale:
                (displayWidth /
                  (base.width * (panel.crop[2] - panel.crop[0]))) *
                ratio,
            });
            const canvas = window.document.createElement("canvas");
            canvas.width = Math.ceil(
              viewport.width * (panel.crop[2] - panel.crop[0]),
            );
            canvas.height = Math.ceil(
              viewport.height * (panel.crop[3] - panel.crop[1]),
            );
            canvas.style.width = `${canvas.width / ratio}px`;
            canvas.style.height = `${canvas.height / ratio}px`;
            canvas.dataset.cropped = "true";
            canvas.dataset.renderScale = String(ratio);
            canvas.setAttribute("role", "img");
            canvas.setAttribute(
              "aria-label",
              `MEB sözlüğü, ${heading}. ${panel.label}. PDF sayfa ${page}.`,
            );
            render = source.render({
              canvas,
              viewport,
              transform: [
                1,
                0,
                0,
                1,
                -viewport.width * panel.crop[0],
                -viewport.height * panel.crop[1],
              ],
            });
            await render.promise;
            if (cancelled) return;
            const figure = window.document.createElement("figure");
            figure.className = "reference-panel";
            const picture = window.document.createElement("div");
            picture.className = "reference-picture";
            picture.append(canvas);
            const caption = window.document.createElement("figcaption");
            for (const note of panel.notes) {
              const instruction = window.document.createElement("div");
              instruction.className = "reference-instruction";
              if (panel.notes.length > 1 || entry.panels.length > 1) {
                const label = window.document.createElement("h5");
                label.textContent = note.label;
                instruction.append(label);
              }
              const paragraph = window.document.createElement("p");
              paragraph.textContent = note.description;
              instruction.append(paragraph);
              caption.append(instruction);
            }
            figure.append(picture, caption);
            content.append(figure);
          }
          host.current?.replaceChildren(content);
          setLoading(false);
          return;
        }
        const viewport = source.getViewport({
          scale:
            ((crop ? Math.min(width, 420) : width) /
              (base.width * (crop ? crop[2] - crop[0] : 1))) *
            zoom *
            ratio,
        });
        const box = crop
          ? [
              viewport.width * crop[0],
              viewport.height * crop[1],
              viewport.width * crop[2],
              viewport.height * crop[3],
            ]
          : [0, 0, viewport.width, viewport.height];
        const canvas = window.document.createElement("canvas");
        canvas.width = Math.ceil(box[2] - box[0]);
        canvas.height = Math.ceil(box[3] - box[1]);
        canvas.style.width = `${canvas.width / ratio}px`;
        canvas.style.height = `${canvas.height / ratio}px`;
        canvas.dataset.cropped = String(Boolean(crop));
        canvas.dataset.renderScale = String(ratio);
        const imageContext = canvas.getContext("2d");
        if (imageContext) {
          imageContext.imageSmoothingEnabled = true;
          imageContext.imageSmoothingQuality = "high";
        }
        canvas.setAttribute("role", "img");
        canvas.setAttribute(
          "aria-label",
          `MEB sözlüğü, PDF sayfa ${page}. İncelenecek başlık: ${heading}.`,
        );
        render = source.render({
          canvas,
          viewport,
          transform: [1, 0, 0, 1, -box[0], -box[1]],
        });
        await render.promise;
        if (cancelled) return;
        const content = await source.getTextContent();
        if (cancelled) return;
        const context = canvas.getContext("2d");
        if (context && !crop) {
          context.strokeStyle = "#f5ba36";
          context.lineWidth = 3 * ratio;
          for (const item of content.items) {
            if (
              !("str" in item) ||
              normalizeSearch(item.str) !== normalizeSearch(heading)
            )
              continue;
            const box = [
              ...viewport.convertToViewportPoint(
                item.transform[4],
                item.transform[5],
              ),
              ...viewport.convertToViewportPoint(
                item.transform[4] + item.width,
                item.transform[5] + item.height,
              ),
            ];
            context.strokeRect(
              Math.min(box[0], box[2]) - 3 * ratio,
              Math.min(box[1], box[3]) - 2 * ratio,
              Math.abs(box[2] - box[0]) + 6 * ratio,
              Math.abs(box[3] - box[1]) + 4 * ratio,
            );
          }
        }
        host.current?.replaceChildren(canvas);
        setLoading(false);
      } catch (e) {
        if (
          !cancelled &&
          !(e instanceof Error && e.name === "RenderingCancelledException")
        ) {
          setError("Kaynak sayfası gösterilemedi. Yeniden açmayı deneyin.");
          setLoading(false);
        }
      }
    }
    void draw();
    return () => {
      cancelled = true;
      render?.cancel();
    };
  }, [document, page, heading, width, zoom, crop, entry]);
  return (
    <>
      <div className="reference-toolbar">
        <span>
          <ZoomIn size={15} />
          {crop ? "Seçilen kelime" : "Kaynak sayfası"}
        </span>
        <label>
          Yakınlık
          <select
            aria-label="Kaynak yakınlığı"
            value={zoom}
            onChange={(e) => setZoom(Number(e.target.value))}
          >
            <option value={1}>{entry ? "Dengeli" : "Alana sığdır"}</option>
            <option value={1.4}>140%</option>
            <option value={1.8}>180%</option>
          </select>
        </label>
      </div>
      {loading && !error && (
        <div className="reference-loading" role="status">
          <LoaderCircle size={17} className="spin" />
          Kaynak sayfası hazırlanıyor…
        </div>
      )}
      {error && (
        <div className="inline-error" role="alert">
          {error}
        </div>
      )}
      {entry && <h4 className="reference-entry-heading">{entry.title}</h4>}
      <div
        ref={host}
        className={
          entry ? "reference-reader reference-entry" : "reference-reader"
        }
        aria-busy={loading}
        tabIndex={0}
        role="region"
        aria-label="İşaretin kaynak görseli"
      />
    </>
  );
}
