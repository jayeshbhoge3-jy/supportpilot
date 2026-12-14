import type { Metadata } from "next";

import "./globals.css";

export const metadata: Metadata = {
  title: "SupportPilot · Northlane Store",
  description:
    "A production-style AI customer support agent: order lookups, guardrails and human handoff.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
