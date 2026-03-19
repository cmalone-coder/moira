// api/crawl.js  —  Vercel Serverless Function

const ALLOWED_ORIGIN = "https://moira.profitexpansiongroup.com";
const MAX_PAGES = 150;
const FETCH_TIMEOUT_MS = 4000;
const BATCH_SIZE = 5;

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
  const linkRegex = /href="([^"]+)"/gi;
  let match;
  while ((match = linkRegex.exec(html)) !== null) {
    let href = match[1];
    if (href.startsWith("/")) {
      href = "https://sites.google.com" + href;
    }
    if (href.startsWith("https://sites.google.com") && href.includes(basePath)) {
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

async function fetchPage(pageUrl) {
  const html = await fetchWithTimeout(pageUrl, FETCH_TIMEOUT_MS);
  const titleMatch = html.match(/<title[^>]*>([^<]+)<\/title>/i);
  const title = titleMatch ? titleMatch[1].replace(/\s*-\s*Avalon\s*/i, "").trim() : pageUrl;
  const text = htmlToText(html);
  return { url: pageUrl, title, text, html };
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
  const seedUrl = "https://sites.google.com" + basePath + "/home";

  const visited = new Set();
  const queue = [seedUrl];
  const pages = [];

  // Process pages in parallel batches
  while (queue.length > 0 && pages.length < MAX_PAGES) {
    // Take next batch from queue
    const batch = [];
    while (queue.length > 0 && batch.length < BATCH_SIZE) {
      const pageUrl = queue.shift();
      if (!visited.has(pageUrl)) {
        visited.add(pageUrl);
        batch.push(pageUrl);
      }
    }

    if (batch.length === 0) continue;

    // Fetch all pages in batch simultaneously
    const results = await Promise.allSettled(batch.map(fetchPage));

    for (const result of results) {
      if (result.status !== "fulfilled") continue;
      const { url: pageUrl, title, text, html } = result.value;

      if (text.length > 100) {
        pages.push({ url: pageUrl, title, text });
      }

      // Discover new links from this page
      const links = extractInternalLinks(html, basePath);
      for (const link of links) {
        if (!visited.has(link) && !queue.includes(link)) {
          queue.push(link);
        }
      }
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
