import { NextResponse } from "next/server";
import { AUTH_COOKIE } from "@/lib/auth";

export const dynamic = "force-dynamic";

// Signs this browser out: removes the sign-in cookie and goes back to the login page.
function signOut() {
  const res = new NextResponse(null, { status: 303, headers: { Location: "/login", "Cache-Control": "no-store" } });
  res.cookies.set(AUTH_COOKIE, "", {
    httpOnly: true,
    secure: process.env.NODE_ENV === "production",
    sameSite: "lax",
    path: "/",
    maxAge: 0,
  });
  return res;
}

export const GET = signOut;
export const POST = signOut;
