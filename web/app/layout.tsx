import type { Metadata } from "next";

import "./globals.css";

export const metadata: Metadata = {
  title: "SupportPilot · Northlane Store",
  description:
    "A production-style AI customer support agent: order lookups, guardrails, cited RAG, and human handoff.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en">
      <body>
        <a href="#main-content" className="skip-link">
          Skip to main content
        </a>
        {children}
      </body>
    </html>
  );
}
