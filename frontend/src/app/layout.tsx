// src/app/layout.tsx
import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "CSE Stock Intelligence",
  description: "Sri Lankan Stock Market Prediction System",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <head>
        <link
          href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap"
          rel="stylesheet"
        />
      </head>
      <body style={{ margin: 0, background: "#080812", minHeight: "100vh" }}>
        <NavBar />
        <main style={{ minHeight: "calc(100vh - 60px)" }}>{children}</main>
      </body>
    </html>
  );
}

// ── NavBar — defined here so it works as a Server Component ──────────────────
const NAV_LINKS = [
  { href: "/",         label: "Dashboard" },
  { href: "/market",   label: "Live Market" },
  { href: "/predict",  label: "Predict" },

];

function NavBar() {
  return (
    <nav
      style={{
        background: "#0a0a18",
        borderBottom: "1px solid #1a1a2e",
        padding: "0 28px",
        display: "flex",
        alignItems: "center",
        height: 60,
        gap: 4,
        position: "sticky",
        top: 0,
        zIndex: 100,
      }}
    >
      {/* Logo */}
      <a
        href="/"
        style={{
          display: "flex",
          alignItems: "center",
          gap: 10,
          textDecoration: "none",
          marginRight: 20,
        }}
      >
        <div
          style={{
            width: 32,
            height: 32,
            borderRadius: 8,
            background: "linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            fontSize: 12,
            fontWeight: 800,
            color: "white",
            flexShrink: 0,
          }}
        >
          CSE
        </div>
        <span
          style={{
            color: "#f1f5f9",
            fontWeight: 700,
            fontSize: 15,
            letterSpacing: "-0.3px",
            whiteSpace: "nowrap",
          }}
        >
          Stock Intelligence
        </span>
      </a>

      {/* Nav links */}
      <style>{`
        .nav-link { color: #64748b; text-decoration: none; font-size: 13px; font-weight: 500; padding: 6px 12px; border-radius: 8px; transition: color 0.15s, background 0.15s; }
        .nav-link:hover { color: #e2e8f0; background: #12122a; }
      `}</style>
      {NAV_LINKS.map((link) => (
        <a key={link.href} href={link.href} className="nav-link">
          {link.label}
        </a>
      ))}

      {/* Status indicator */}
      <div
        style={{
          marginLeft: "auto",
          display: "flex",
          alignItems: "center",
          gap: 6,
          fontSize: 11,
          color: "#475569",
        }}
      >
        <div
          style={{
            width: 7,
            height: 7,
            borderRadius: "50%",
            background: "#22c55e",
            flexShrink: 0,
          }}
        />
        API Live
      </div>
    </nav>
  );
}