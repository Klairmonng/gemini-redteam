import { NextResponse } from "next/server";
import { AUTH_COOKIE, expectedToken, safeNext, sameString } from "@/lib/auth";

export const dynamic = "force-dynamic";

const WEEK = 60 * 60 * 24 * 7;
const enc = new TextEncoder();

async function digest(text: string): Promise<string> {
  const d = await crypto.subtle.digest("SHA-256", enc.encode(text));
  return Array.from(new Uint8Array(d)).map((b) => b.toString(16).padStart(2, "0")).join("");
}

export async function POST(request: Request) {
  const form = await request.formData();
  const password = String(form.get("password") ?? "");
  const next = safeNext(String(form.get("next") ?? ""));
  const back = (reason: string) => {
    const q = new URLSearchParams({ error: reason });
    if (next !== "/") q.set("next", next);
    return new NextResponse(null, { status: 303, headers: { Location: `/login?${q}` } });
  };

  const configured = process.env.SITE_PASSWORD;
  if (!configured) return back("setup");

  await new Promise((r) => setTimeout(r, 400)); // slows down guessing
  // Hash both sides first so the comparison takes the same time for any input length.
  if (!sameString(await digest(password), await digest(configured))) return back("wrong");

  const token = (await expectedToken())!;
  const res = new NextResponse(null, { status: 303, headers: { Location: next } });
  res.cookies.set(AUTH_COOKIE, token, {
    httpOnly: true,
    secure: process.env.NODE_ENV === "production",
    sameSite: "lax",
    path: "/",
    maxAge: WEEK,
  });
  return res;
}
