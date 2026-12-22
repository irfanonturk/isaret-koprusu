import type { Recognition } from "./types";

export function normalizeSearch(value: string) {
  return value
    .toLocaleLowerCase("tr")
    .normalize("NFD")
    .replace(/\p{M}/gu, "")
    .replace(/ı/g, "i")
    .trim();
}

export function recognitionMessage(
  result?: Recognition | null,
  fallback?: string,
): string {
  if (!result?.word && result?.rejection_reason === "hand_visibility")
    return "El takibi çekim boyunca yeterince korunamadı. Ellerinizi kadrajda tutarak tekrar deneyin.";
  return fallback || result?.message || "";
}
