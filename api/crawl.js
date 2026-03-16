// api/crawl.js  —  Vercel Serverless Function
// Place this file at /api/crawl.js in your Vercel project root.
//
// It crawls a Google Sites domain, discovers all internal subpages from the
// nav, fetches each one, strips HTML to clean text, and returns the combined
// knowledgebase as a JSON response.

const ALLOWED_ORIGIN = "*"; // lock this down to your Sitejet domain in production
const MAX_PAGES = 40;        // safety cap
const FETCH_TIMEOUT_MS = 8000;

// ─── HTML → plain text ───────────────────────────────────────────────────────

function htmlToText(html) {
  return html
    // remove script / style / nav / header / footer blocks entirely
    .replace(/<script[\s\S]*?<\/script>/gi, "")
    .replace(/<style[\s\S]*?<\/style>/gi, "")
    .replace(/<nav[\s\S]*?<\/nav>/gi, "")
    .replace(/<header[\s\S]*?<\/header>/gi, "")
    .replace(/<footer[\s\S]*?<\/footer>/gi, "")
    // headings → text with newlines so structure is preserved
    .replace(/<h[1-6][^>]*>([\s\S]*?)<\/h[1-6]>/gi, "\n\n$1\n")
    // block elements → newlines
    .replace(/<\/(p|div|li|tr|section|article|blockquote)>/gi, "\n")
    // inline elements → space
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
    // collapse whitespace
    .replace(/[ \t]+/g, " ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

// ─── Discover internal links from a Google Sites page ───────────────────────

function extractInternalLinks(html, baseDomain) {
  const linkRegex = /href="(https:\/\/sites\.google\.com\/[^"#?]+)"/gi;
  const found = new Set();
  let match;
  while ((match = linkRegex.exec(html)) !== null) {
    const url = match[1];
    // only keep pages on the same site domain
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
    const text = await res.text();
    return text;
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

  // Only allow Google Sites URLs for security
  if (!url.startsWith("https://sites.google.com/")) {
    return res.status(400).json({ error: "Only Google Sites URLs are supported" });
  }

  // Extract the site's base domain path, e.g. /profitexpansiongroup.com/gl-101
  const urlObj = new URL(url);
  const pathParts = urlObj.pathname.split("/").filter(Boolean); // ["profitexpansiongroup.com", "gl-101", ...]
  if (pathParts.length < 2) {
    return res.status(400).json({ error: "Could not determine site base path" });
  }
  const baseDomain = `${pathParts[0]}/${pathParts[1]}`; // e.g. profitexpansiongroup.com/gl-101

  // Seed queue with the provided URL (strip authuser param)
  const seedUrl = `https://sites.google.com/${baseDomain}/home`;
  const visited = new Set();
  const queue = [seedUrl];
  const pages = []; // { url, title, text }

  while (queue.length > 0 && pages.length < MAX_PAGES) {
    const pageUrl = queue.shift();
    if (visited.has(pageUrl)) continue;
    visited.add(pageUrl);

    try {
      const html = await fetchWithTimeout(pageUrl, FETCH_TIMEOUT_MS);

      // Extract page title
      const titleMatch = html.match(/<title[^>]*>([^<]+)<\/title>/i);
      const title = titleMatch ? titleMatch[1].replace(" - GL 101", "").trim() : pageUrl;

      const text = htmlToText(html);

      // Only include pages that have meaningful content (>100 chars of text)
      if (text.length > 100) {
        pages.push({ url: pageUrl, title, text });
      }

      // Discover new links on this page and add to queue
      const links = extractInternalLinks(html, baseDomain);
      for (const link of links) {
        if (!visited.has(link) && !queue.includes(link)) {
          queue.push(link);
        }
      }
    } catch (err) {
      // Skip pages that fail or time out — don't crash the whole crawl
      console.error(`Failed to fetch ${pageUrl}:`, err.message);
    }
  }

  if (pages.length === 0) {
    return res.status(500).json({ error: "No pages could be fetched. The site may require login." });
  }

  // Build combined knowledgebase text with clear page separators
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
