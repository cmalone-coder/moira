// api/crawl.js  —  Vercel Serverless Function

const ALLOWED_ORIGIN = "*";
const MAX_PAGES = 40;
const FETCH_TIMEOUT_MS = 8000;

function htmlToText(html) {
  const raw = html
    .replace(/<script[\s\S]*?<\/script>/gi, "")
    .replace(/<style[\s\S]*?<\/style>/gi, "")
    .replace(/<h[1-6][^>]*>([\s\S]*?)<\/h[1-6]>/gi, "\n\n$1\n")
    .replace(/<li[^>]*>([\s\S]*?)<\/li>/gi, "\n$1")
    .replace(/<\/(p|div|tr|section|article|blockquote)>/gi, "\n")
    .replace(/<br\s*\/?>/gi, "\n")
    .replace(/<[^>]+>/g, " ")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&nbsp;/g, " ")
    .replace(/[ \t]+/g, " ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();

  const seenShort = new Set();
  return raw
    .split("\n")
    .filter(line => {
      const trimmed = line.trim();
      if (!trimmed) return true;
      if (trimmed === "Search this site") return false;
      if (trimmed === "Report abuse") return false;
      if (trimmed === "Page details") return false;
      if (trimmed === "Page updated") return false;
      if (trimmed === "Embedded Files") return false;
      if (trimmed === "Skip to main content") return false;
      if (trimmed === "Skip to navigation") return false;
      if (trimmed === "More") return false;
      if (trimmed.length > 60) return true;
      if (seenShort.has(trimmed)) return false;
      seenShort.add(trimmed);
      return true;
    })
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function extractInternalLinks(html, baseDomain) {
  const linkRegex = /href="(https:\/\/sites\.google\.com\/[^"#?]+)"/gi;
  const found = new Set();
  let match;
  while ((match = linkRegex.exec(html)) !== null) {
    const url = match[1];
    if (url.includes(baseDomain)) found.add(url);
  }
  return [...found];
}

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

export default async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", ALLOWED_ORIGIN);
  res.setHeader("Access-Control-Allow-Methods", "GET, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");

  if (req.method === "OPTIONS") return res.status(200).end();
  if (req.method !== "GET") return res.status(405).json({ error: "Method not allowed" });

  const { url, debug } = req.query;
  if (!url) return res.status(400).json({ error: "Missing ?url= parameter" });

  if (!url.startsWith("https://sites.google.com/")) {
    return res.status(400).json({ error: "Only Google Sites URLs are supported" });
  }

  // DEBUG MODE: fetch a single page and return raw extracted text, links, or html
  // Usage: /api/crawl?url=https://...&debug=1
  if (debug === "links") {
    try {
      const html = await fetchWithTimeout(url, FETCH_TIMEOUT_MS);
      const urlObj2 = new URL(url);
      const pp = urlObj2.pathname.split("/").filter(Boolean);
      const bd = pp[0] + "/" + pp[1];
      const links = extractInternalLinks(html, bd);
      return res.status(200).json({ url, linkCount: links.length, links });
    } catch (err) {
      return res.status(500).json({ error: err.message });
    }
  }

  if (debug === "1") {
    try {
      const html = await fetchWithTimeout(url, FETCH_TIMEOUT_MS);
      const text = htmlToText(html);
      return res.status(200).json({ url, chars: text.length, text });
    } catch (err) {
      return res.status(500).json({ error: err.message });
    }
  }

  const urlObj = new URL(url);
  const pathParts = urlObj.pathname.split("/").filter(Boolean);
  if (pathParts.length < 2) {
    return res.status(400).json({ error: "Could not determine site base path" });
  }
  const baseDomain = pathParts[0] + "/" + pathParts[1];

  const seedUrl = "https://sites.google.com/" + baseDomain + "/home";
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
      console.error("Failed to fetch " + pageUrl + ": " + err.message);
    }
  }

  if (pages.length === 0) {
    return res.status(500).json({ error: "No pages could be fetched. The site may require login." });
  }

  const combined = pages
    .map(p => {
    // Split page text into ~400 word segments and prefix each with the page title
    // so every chunk knows what page it came from, improving RAG retrieval
    const words = p.text.split(/\s+/);
    const segmentSize = 400;
    const segments = [];
    for (let i = 0; i < words.length; i += segmentSize) {
      segments.push(words.slice(i, i + segmentSize).join(" "));
    }
    if (segments.length === 0) segments.push(p.text);
    return segments
      .map(seg => "=== " + p.title + " ===\nSource: " + p.url + "\n\n" + seg)
      .join("\n\n");
  })
    .join("\n\n" + "─".repeat(60) + "\n\n");

  return res.status(200).json({
    success: true,
    pageCount: pages.length,
    pages: pages.map(p => ({ url: p.url, title: p.title, chars: p.text.length })),
    visitedUrls: [...visited],
    knowledgebase: combined
  });
}
