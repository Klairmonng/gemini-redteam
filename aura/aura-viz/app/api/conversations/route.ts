import { NextResponse } from "next/server";
import { listConversations, stats } from "@/lib/db";

export const dynamic = "force-dynamic";

export function GET() {
  return NextResponse.json({ stats: stats(), conversations: listConversations() });
}
