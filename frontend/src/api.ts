let token = "";
export const setToken = (value: string) => {
  token = value;
};
export async function request<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch(`/api/${path}`, {
    method: body === undefined ? "GET" : "POST",
    headers: { "Content-Type": "application/json", "X-Local-Token": token },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal,
    cache: "no-store",
  });
  if (!response.ok) {
    const e = await response
      .json()
      .catch(() => ({ detail: "Yerel hizmete ulaşılamadı." }));
    throw new Error(
      typeof e.detail === "string"
        ? e.detail
        : "İstek işlenemedi. Girdiyi kontrol et.",
    );
  }
  return response.json();
}
export async function speak(text: string): Promise<Blob> {
  const response = await fetch("/api/speak", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Local-Token": token },
    body: JSON.stringify({ text }),
    cache: "no-store",
  });
  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || "Ses üretilemedi.");
  }
  return response.blob();
}
export function bytesToBase64(bytes: Uint8Array) {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 32768)
    binary += String.fromCharCode(...bytes.subarray(i, i + 32768));
  return btoa(binary);
}
