// api/debug.js — temporary debug endpoint
// Returns raw HTML of a page so we can see exactly what Vercel fetches

export default async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");

  const { url } = req.query;
  if (!url) return res.status(400).json({ error: "Missing ?url= parameter" });

  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 8000);
    const response = await fetch(url, {
      signal: controller.signal,
      headers: { "User-Agent": "Mozilla/5.0 (compatible; KnowledgeCrawler/1.0)" }
    });
    clearTimeout(timer);
    const html = await response.text();

    // Return first 5000 chars of raw HTML so we can see the link format
    return res.status(200).json({
      status: response.status,
      contentType: response.headers.get("content-type"),
      htmlLength: html.length,
      htmlSample: html.slice(0, 5000),
      // specifically look for any href containing "terms"
      termsLinks: (html.match(/href="[^"]*terms[^"]*"/gi) || []),
      // show all sites.google.com hrefs found
      allSiteLinks: (html.match(/href="https?:\/\/sites\.google\.com\/[^"]+"/gi) || []).slice(0, 30)
    });
  } catch (err) {
    return res.status(500).json({ error: err.message });
  }
}