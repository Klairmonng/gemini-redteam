// Shared password gate. The password lives only in the SITE_PASSWORD environment variable.
// The cookie holds an HMAC of a fixed label keyed with the password, never the password itself.
export const AUTH_COOKIE = "aura_auth";
const LABEL = "aura-site-v1";

export async function expectedToken(): Promise<string | null> {
  const password = process.env.SITE_PASSWORD;
  if (!password) return null; // not configured: the site stays locked
  const enc = new TextEncoder();
  const key = await crypto.subtle.importKey("raw", enc.encode(password), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  const sig = await crypto.subtle.sign("HMAC", key, enc.encode(LABEL));
  return Array.from(new Uint8Array(sig)).map((b) => b.toString(16).padStart(2, "0")).join("");
}

/** Compare without leaking how many characters matched. */
export function sameString(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return diff === 0;
}

/** Only allow redirects to a path on this site. */
export function safeNext(next: string | null | undefined): string {
  return next && next.startsWith("/") && !next.startsWith("//") && !next.startsWith("/\\") ? next : "/";
}
