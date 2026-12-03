import { NextResponse } from "next/server";
import { getConversation } from "@/lib/db";

export const dynamic = "force-dynamic";

export async function GET(_req: Request, ctx: { params: Promise<{ id: string }> }) {
  const { id } = await ctx.params;
  const convo = getConversation(Number(id));
  if (!convo) return NextResponse.json({ error: "not found" }, { status: 404 });
  return NextResponse.json(convo);
}
