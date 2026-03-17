// api/crawl.js  —  Vercel Serverless Function
// Place this file at /api/crawl.js in your Vercel project root.

const ALLOWED_ORIGIN = "*"; // lock this down to your domain in production
const MAX_PAGES = 40;
const FETCH_TIMEOUT_MS = 8000;

// ─── HTML → plain text ───────────────────────────────────────────────────────

function htmlToText(html) {
  const raw = html
    // remove script / style blocks entirely
    .replace(/<script[\s\S]*?<\/script>/gi, "")
    .replace(/<style[\s\S]*?<\/style>/gi, "")
    // headings → text with newlines so structure is preserved
    .replace(/<h[1-6][^>]*>([\s\S]*?)<\/h[1-6]>/gi, "\n\n$1\n")
    // list items get their own lines
    .replace(/<li[^>]*>([\s\S]*?)<\/li>/gi, "\n$1")
    // block elements → newlines
    .replace(/<\/(p|div|tr|section|article|blockquote)>/gi, "\n")
    // line breaks
    .replace(/<br\s*\/?>/gi, "\n")
    // strip all remaining tags
    .replace(/<[^>]+>/g, " ")
    // decode common HTML entities
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&nbsp;/g, " ")
    // collapse whitespace but preserve newlines
    .replace(/[ \t]+/g, " ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();

  // Google Sites repeats the navigation multiple times on every page.
  // Strategy: only deduplicate SHORT lines (under 60 chars) — these are nav items.
  // Long lines (actual content like term definitions) are always kept even if they
  // somehow repeat, because we never want to drop real content.
  const seenShort = new Set();
  const deduplicated = raw
    .split("\n")
    .filter(line => {
      const trimmed = line.trim();

      // always keep blank lines
      if (!trimmed) return true;

      // always drop known boilerplate regardless of length
      if (trimmed === "Search this site") return false;
      if (trimmed === "Report abuse") return false;
      if (trimmed === "Page details") return false;
      if (trimmed === "Page updated") return false;
      if (trimmed === "Embedded Files") return false;
      if (trimmed === "Skip to main content") return false;
      if (trimmed === "Skip to navigation") return false;
      if (trimmed === "More") return false;

      // ALWAYS keep long lines — these are real content (definitions, procedures, etc.)
      // Nav items are never longer than ~60 chars
      if (trimmed.length > 60) return true;

      // For short lines, deduplicate — nav repeats 3x, content appears once
      if (seenShort.has(trimmed)) return false;
      seenShort.add(trimmed);
      return true;
    })
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();

  return deduplicated;
}

// ─── Discover internal links ─────────────────────────────────────────────────

function extractInternalLinks(html, baseDomain) {
  const linkRegex = /href="(https:\/\/sites\.google\.com\/[^"#?]+)"/gi;
  const found = new Set();
  let match;
  while ((match = linkRegex.exec(html)) !== null) {
    const url = match[1];
    if (url.includes(baseDomain)) {
      found.add(url);
    }
  }
  return [...found];
}

// ─── Fetch with timeout ──────────────────────────────────────────────────────

async function fetchWithTimeout(url, ms) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), ms);
  try {
    const res = await fetch(url, {
      signal: controller.signal,
      headers: { "User-Agent": "Mozilla/5.0 (compatible; KnowledgeCrawler/1.0)" }
    });
    return await res.text();
  } finally {
    clearTimeout(timer);
  }
}

// ─── Main handler ────────────────────────────────────────────────────────────

export default async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", ALLOWED_ORIGIN);
  res.setHeader("Access-Control-Allow-Methods", "GET, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");

  if (req.method === "OPTIONS") return res.status(200).end();
  if (req.method !== "GET") return res.status(405).json({ error: "Method not allowed" });

  const { url } = req.query;
  if (!url) return res.status(400).json({ error: "Missing ?url= parameter" });

  if (!url.startsWith("https://sites.google.com/")) {
    return res.status(400).json({ error: "Only Google Sites URLs are supported" });
  }

  const urlObj = new URL(url);
  const pathParts = urlObj.pathname.split("/").filter(Boolean);
  if (pathParts.length < 2) {
    return res.status(400).json({ error: "Could not determine site base path" });
  }
  const baseDomain = `${pathParts[0]}/${pathParts[1]}`;

  const seedUrl = `https://sites.google.com/${baseDomain}/home`;
  const visited = new Set();
  const queue = [seedUrl];
  const pages = [];

  while (queue.length > 0 && pages.length < MAX_PAGES) {
    const pageUrl = queue.shift();
    if (visited.has(pageUrl)) continue;
    visited.add(pageUrl);

    try {
      const html = await fetchWithTimeout(pageUrl, FETCH_TIMEOUT_MS);

      const titleMatch = html.match(/<title[^>]*>([^<]+)<\/title>/i);
      const title = titleMatch ? titleMatch[1].replace(" - GL 101", "").trim() : pageUrl;

      const text = htmlToText(html);

      if (text.length > 100) {
        pages.push({ url: pageUrl, title, text });
      }

      const links = extractInternalLinks(html, baseDomain);
      for (const link of links) {
        if (!visited.has(link) && !queue.includes(link)) {
          queue.push(link);
        }
      }
    } catch (err) {
      console.error(`Failed to fetch ${pageUrl}:`, err.message);
    }
  }

  if (pages.length === 0) {
    return res.status(500).json({ error: "No pages could be fetched. The site may require login." });
  }

  const combined = pages
    .map(p => `=== ${p.title} ===\nSource: ${p.url}\n\n${p.text}`)
    .join("\n\n" + "─".repeat(60) + "\n\n");

  return res.status(200).json({
    success: true,
    pageCount: pages.length,
    pages: pages.map(p => ({ url: p.url, title: p.title, chars: p.text.length })),
    knowledgebase: combined
  });
}
