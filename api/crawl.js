// api/crawl.js  —  Vercel Serverless Function

const ALLOWED_ORIGIN = "https://avalon.profitexpansiongroup.com";
const MAX_PAGES = 60;
const FETCH_TIMEOUT_MS = 8000;
const BASE_URL = "https://sites.google.com";

function htmlToText(html) {
  return html
    .replace(/<script[\s\S]*?<\/script>/gi, "")
    .replace(/<style[\s\S]*?<\/style>/gi, "")
    .replace(/<nav[\s\S]*?<\/nav>/gi, "")
    .replace(/<header[\s\S]*?<\/header>/gi, "")
    .replace(/<footer[\s\S]*?<\/footer>/gi, "")
    .replace(/<h[1-6][^>]*>([\s\S]*?)<\/h[1-6]>/gi, "\n\n$1\n")
    .replace(/<\/(p|div|li|tr|section|article|blockquote)>/gi, "\n")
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
}

function extractInternalLinks(html, basePath) {
  const found = new Set();

  // Match both relative hrefs like href="/profitexpansiongroup.com/gl-101/..."
  // and full hrefs like href="https://sites.google.com/..."
  const linkRegex = /href="([^"]+)"/gi;
  let match;
  while ((match = linkRegex.exec(html)) !== null) {
    let href = match[1];

    // Convert relative to absolute
    if (href.startsWith("/")) {
      href = BASE_URL + href;
    }

    // Only keep links that belong to this site
    if (href.startsWith(BASE_URL) && href.includes(basePath)) {
      // Strip query strings and fragments
      href = href.split("?")[0].split("#")[0];
      found.add(href);
    }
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
  const basePath = "/" + pathParts[0] + "/" + pathParts[1];

  const seedUrl = BASE_URL + basePath + "/home";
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
      const title = titleMatch ? titleMatch[1].replace(" - Avalon", "").trim() : pageUrl;

      const text = htmlToText(html);

      if (text.length > 100) {
        pages.push({ url: pageUrl, title, text });
      }

      const links = extractInternalLinks(html, basePath);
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
    .map(p => "=== " + p.title + " ===\nSource: " + p.url + "\n\n" + p.text)
    .join("\n\n" + "─".repeat(60) + "\n\n");

  return res.status(200).json({
    success: true,
    pageCount: pages.length,
    pages: pages.map(p => ({ url: p.url, title: p.title, chars: p.text.length })),
    knowledgebase: combined
  });
}
