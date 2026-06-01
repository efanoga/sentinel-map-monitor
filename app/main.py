import csv
import io
import os
import re
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv
from bs4 import BeautifulSoup
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover
    PdfReader = None

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = FastAPI(title="Sentinel MAP Live Prototype")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class Product(BaseModel):
    title: str = ""
    sku: str = ""
    item: str = ""
    upc: str = ""
    brand: str = ""
    map: float = Field(default=0, alias="map")
    units_sold: float = 0
    margin: float = 0
    has_violation_history: bool = False
    is_best_seller: bool = False


class ScanRequest(BaseModel):
    products: List[Product]
    max_results_per_product: int = 8
    demo_mode: Optional[bool] = None
    scan_mode: str = "selected"
    custom_count: Optional[int] = None


def normalize_header(h: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(h).strip().lower()).strip("_")


def first(row: Dict[str, Any], keys: List[str], default: str = "") -> str:
    for key in keys:
        if key in row and row[key] is not None and str(row[key]).strip().lower() != "nan":
            return str(row[key]).strip()
    return default


def parse_products_from_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    products: List[Dict[str, Any]] = []
    for raw in rows:
        row = {normalize_header(k): v for k, v in raw.items()}
        title = first(row, ["title", "product_name", "name", "description", "item_description"])
        sku = first(row, ["sku", "product_sku", "item_number", "item", "part_number"])
        upc = first(row, ["upc", "barcode", "gtin", "ean"])
        brand = first(row, ["brand", "manufacturer", "vendor"])
        map_raw = first(row, ["map", "map_price", "minimum_advertised_price", "price", "minimum_price"], "0")
        try:
            map_price = float(re.sub(r"[^0-9.]", "", map_raw) or 0)
        except ValueError:
            map_price = 0
        units_sold = safe_float(first(row, ["units_sold", "sales", "sales_qty", "qty_sold", "order_qty", "quantity_sold"], "0"))
        margin = safe_float(first(row, ["margin", "profit", "gross_margin", "unit_margin"], "0"))
        has_violation_history = truthy(first(row, ["has_violation_history", "violation_history", "previously_violated", "repeat_violation"], ""))
        is_best_seller = truthy(first(row, ["is_best_seller", "best_seller", "top_seller", "priority"], ""))
        if title or sku or upc:
            products.append({
                "title": title, "sku": sku, "item": sku, "upc": upc, "brand": brand, "map": map_price,
                "units_sold": units_sold, "margin": margin,
                "has_violation_history": has_violation_history, "is_best_seller": is_best_seller,
            })
    return products


def parse_text_products(text: str) -> List[Dict[str, Any]]:
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        # Very simple fallback parser: SKU, title, MAP found in a line.
        price_match = re.search(r"\$?([0-9]+(?:\.[0-9]{2})?)\s*$", line.strip())
        map_price = float(price_match.group(1)) if price_match else 0
        cleaned = line[: price_match.start()].strip(" ,\t-") if price_match else line.strip()
        parts = re.split(r"\t|,", cleaned)
        sku = parts[0].strip() if len(parts) > 1 else ""
        title = parts[1].strip() if len(parts) > 1 else cleaned
        rows.append({"title": title, "sku": sku, "item": sku, "upc": "", "brand": "", "map": map_price})
    return rows



def truthy(value: Any) -> bool:
    text = str(value or "").strip().lower()
    return text in {"1", "true", "yes", "y", "best", "best seller", "violation", "violated"}


def safe_float(value: Any) -> float:
    try:
        return float(re.sub(r"[^0-9.\-]", "", str(value or "0")) or 0)
    except ValueError:
        return 0.0


def product_value(product: Any, key: str, default: Any = "") -> Any:
    """Read a value from either a dict or a Pydantic Product object."""
    if isinstance(product, dict):
        return product.get(key, default)
    return getattr(product, key, default)


def clean_product_words(text: str) -> List[str]:
    """Useful product words only. Removes generic words that create false matches."""
    stop_words = {
        "the", "and", "with", "for", "from", "this", "that", "your", "product",
        "products", "medical", "therapy", "support", "sale", "shop", "buy", "size",
        "small", "medium", "large", "each", "pack", "case", "new"
    }
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    return [w for w in words if len(w) > 3 and w not in stop_words]


def is_matching_product(product: Any, listing_title: str = "", snippet: str = "", page_text: str = "") -> bool:
    """Only allow results that appear to match the uploaded catalog product.

    This prevents unrelated brands or similar products from being flagged as MAP violators.
    """
    brand = str(product_value(product, "brand", "") or "").lower().strip()
    title = str(product_value(product, "title", "") or "").lower().strip()
    sku = str(product_value(product, "sku", "") or "").lower().strip()
    upc = str(product_value(product, "upc", "") or "").lower().strip()

    combined = f"{listing_title} {snippet} {page_text}".lower()

    brand_match = bool(brand and brand in combined)
    sku_match = bool(sku and len(sku) >= 4 and sku in combined)
    upc_match = bool(upc and len(upc) >= 8 and upc in combined)

    title_words = clean_product_words(title)
    if title_words:
        matches = sum(1 for w in title_words if w in combined)
        title_match = matches >= max(2, int(len(title_words) * 0.65))
    else:
        title_match = False

    # Strict default: brand must match when brand exists, plus SKU/UPC/title confirmation.
    if brand:
        return bool(brand_match and (sku_match or upc_match or title_match))

    # If no brand is in the catalog, fall back to SKU/UPC/title matching.
    return bool(sku_match or upc_match or title_match)


def product_priority_score(product: Product) -> float:
    """Prioritize products worth scanning first.

    Highest priority:
    - Previously violated SKUs
    - Best sellers / high sales units
    - High-margin items
    """
    score = 0.0
    if product.has_violation_history:
        score += 1000
    if product.is_best_seller:
        score += 500
    score += min(float(product.units_sold or 0), 1000) * 0.5
    score += min(float(product.margin or 0), 500) * 2
    return score


def select_products_for_scan(products: List[Product], mode: str, custom_count: Optional[int]) -> List[Product]:
    sorted_products = sorted(products, key=product_priority_score, reverse=True)
    mode = (mode or "selected").lower()
    if mode == "manual" or mode == "selected":
        return products
    if mode == "best_selling":
        best = sorted(
            [p for p in products if p.is_best_seller or float(p.units_sold or 0) > 0],
            key=lambda p: (float(p.units_sold or 0), product_priority_score(p)),
            reverse=True,
        )
        return best or sorted_products[:10]
    if mode == "top5":
        return sorted_products[:5]
    if mode == "top10":
        return sorted_products[:10]
    if mode == "top50":
        return sorted_products[:50]
    if mode == "top100":
        return sorted_products[:100]
    if mode == "custom":
        count = max(1, min(int(custom_count or 50), len(sorted_products)))
        return sorted_products[:count]
    if mode == "all":
        return sorted_products
    return sorted_products[:10]

@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/health")
def health():
    return {"ok": True, "serperConfigured": bool(os.getenv("SERPER_API_KEY"))}


@app.post("/api/catalog/upload")
async def upload_catalog(file: UploadFile = File(...)):
    content = await file.read()
    name = (file.filename or "").lower()
    try:
        if name.endswith(".csv"):
            text = content.decode("utf-8-sig", errors="ignore")
            reader = csv.DictReader(io.StringIO(text))
            products = parse_products_from_rows(list(reader))
        elif name.endswith((".xlsx", ".xls")):
            try:
                from openpyxl import load_workbook
            except Exception as exc:
                raise HTTPException(status_code=400, detail="Excel upload requires openpyxl. Run: pip install openpyxl") from exc
            wb = load_workbook(io.BytesIO(content), data_only=True, read_only=True)
            ws = wb.active
            rows_iter = ws.iter_rows(values_only=True)
            headers = [str(h or "").strip() for h in next(rows_iter, [])]
            rows = [dict(zip(headers, row)) for row in rows_iter]
            products = parse_products_from_rows(rows)
        elif name.endswith(".pdf") and PdfReader:
            reader = PdfReader(io.BytesIO(content))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            products = parse_text_products(text)
        else:
            text = content.decode("utf-8-sig", errors="ignore")
            products = parse_text_products(text)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse file: {exc}")

    return {"filename": file.filename, "count": len(products), "products": products}



BLOCKED_DOMAINS = {
    "google.com", "www.google.com", "youtube.com", "www.youtube.com",
    "facebook.com", "www.facebook.com", "instagram.com", "www.instagram.com",
    "pinterest.com", "www.pinterest.com", "linkedin.com", "www.linkedin.com",
    "reddit.com", "www.reddit.com", "tiktok.com", "www.tiktok.com",
}


def domain_from_url(url: str) -> str:
    return re.sub(r"^www\.", "", re.sub(r"^https?://", "", url).split("/")[0]).lower()


def is_useful_url(url: str) -> bool:
    domain = domain_from_url(url)
    if not domain or domain in BLOCKED_DOMAINS:
        return False
    bad_parts = ["/search?", "google.com/search", "webcache", "translate.google"]
    return not any(part in url.lower() for part in bad_parts)


def parse_price(value: Any) -> Optional[float]:
    if value is None:
        return None
    text = str(value)
    match = re.search(r"\$?\s*([0-9]{1,4}(?:,[0-9]{3})*(?:\.[0-9]{2})?)", text)
    if not match:
        return None
    try:
        value = float(match.group(1).replace(",", ""))
        if 1 <= value <= 10000:
            return value
    except ValueError:
        return None
    return None




def to_money(value: Any) -> Optional[float]:
    """Convert a scraped/API price to a clean 2-decimal float."""
    parsed = parse_price(value)
    if parsed is None:
        return None
    return round(float(parsed), 2)


def is_below_map(found_price: Any, map_price: Any, tolerance: float = 0.01) -> bool:
    """True only when the seller advertised price is below MAP.

    Higher prices and equal-to-MAP prices are compliant and must never be
    returned as MAP violators.
    """
    found = to_money(found_price)
    map_value = to_money(map_price)
    if found is None or map_value is None or map_value <= 0:
        return False
    return found < round(map_value - tolerance, 2)


def normalize_result_price(found_price: Any) -> Optional[float]:
    price = to_money(found_price)
    return price if price is not None and 1 <= price <= 10000 else None

def prices_from_jsonld(soup: BeautifulSoup) -> List[float]:
    import json
    prices: List[float] = []
    for tag in soup.find_all("script", type=lambda t: t and "ld+json" in t.lower()):
        raw = tag.string or tag.get_text() or ""
        if not raw.strip():
            continue
        try:
            data = json.loads(raw)
        except Exception:
            continue
        stack = data if isinstance(data, list) else [data]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                for key in ["price", "lowPrice", "highPrice"]:
                    price = parse_price(item.get(key))
                    if price is not None:
                        prices.append(price)
                offers = item.get("offers")
                if isinstance(offers, list):
                    stack.extend(offers)
                elif isinstance(offers, dict):
                    stack.append(offers)
                graph = item.get("@graph")
                if isinstance(graph, list):
                    stack.extend(graph)
            elif isinstance(item, list):
                stack.extend(item)
    return prices


def prices_from_meta(soup: BeautifulSoup) -> List[float]:
    prices: List[float] = []
    selectors = [
        {"property": "product:price:amount"},
        {"property": "og:price:amount"},
        {"name": "twitter:data1"},
        {"itemprop": "price"},
    ]
    for attrs in selectors:
        for tag in soup.find_all(attrs=attrs):
            price = parse_price(tag.get("content") or tag.get("value") or tag.get_text())
            if price is not None:
                prices.append(price)
    return prices


def prices_from_visible_text(soup: BeautifulSoup) -> List[float]:
    for bad in soup(["script", "style", "noscript", "svg"]):
        bad.decompose()
    text = soup.get_text(" ", strip=True)
    raw_matches = re.findall(r"\$\s*([0-9]{1,4}(?:,[0-9]{3})*(?:\.[0-9]{2})?)", text)
    prices = []
    for raw in raw_matches:
        price = parse_price(raw)
        if price is not None:
            prices.append(price)
    return prices


def most_common_price(prices: List[float]) -> Optional[float]:
    """Choose the most repeated reasonable price instead of blindly using the lowest one."""
    cleaned = [round(float(p), 2) for p in prices if p is not None and 1 <= float(p) <= 10000]
    if not cleaned:
        return None
    counts: Dict[float, int] = {}
    for price in cleaned:
        counts[price] = counts.get(price, 0) + 1
    # Prefer the most repeated price. If tied, keep the first one found.
    return max(cleaned, key=lambda p: counts[p])


def prices_from_price_elements(soup: BeautifulSoup) -> List[float]:
    """Pull likely main product prices from common ecommerce price elements.

    This is more accurate than scraping every dollar amount on the page because it ignores
    shipping, coupon, discount, and unrelated text prices.
    """
    prices: List[float] = []
    selectors = [
        '[itemprop="price"]',
        '[data-price]',
        '[data-product-price]',
        '[class*="price" i]',
        '[id*="price" i]',
    ]
    bad_context_words = {
        "shipping", "tax", "coupon", "discount", "save", "savings", "reward",
        "points", "subtotal", "total", "compare", "was", "msrp", "retail",
        "from", "as low as", "installment", "monthly", "finance", "financing"
    }
    seen_texts = set()
    for selector in selectors:
        for el in soup.select(selector)[:80]:
            text = " ".join(el.get_text(" ", strip=True).split())
            content = el.get("content") or el.get("value") or el.get("data-price") or el.get("data-product-price") or text
            context = f"{el.get('class', '')} {el.get('id', '')} {text}".lower()
            if any(word in context for word in bad_context_words):
                continue
            if content in seen_texts:
                continue
            seen_texts.add(str(content))
            price = parse_price(content)
            if price is not None:
                prices.append(price)
    return prices



def extract_contacts_from_html(html: str, source_url: str = "") -> Dict[str, Any]:
    """Extract public seller contact details from a page.

    This is best-effort contact discovery. It should be verified by a human before
    outreach because many ecommerce sites hide contact info or use forms instead.
    """
    if not html:
        return {"emails": [], "phones": [], "contactUrl": source_url or "", "contactSource": "not found"}

    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(" ", strip=True)
    mailtos = []
    tel_links = []
    for a in soup.find_all("a", href=True):
        href = a.get("href", "").strip()
        if href.lower().startswith("mailto:"):
            mailtos.append(href.split(":", 1)[1].split("?")[0].strip())
        if href.lower().startswith("tel:"):
            tel_links.append(href.split(":", 1)[1].strip())

    email_matches = re.findall(r"[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}", text, flags=re.I)
    raw_emails = mailtos + email_matches
    bad_email_words = {"example", "domain.com", "email.com", "sentry", "schema", "wixpress"}
    emails: List[str] = []
    for email in raw_emails:
        clean = email.strip().strip(".,;:)]}>").lower()
        if not clean or any(bad in clean for bad in bad_email_words):
            continue
        if clean not in emails:
            emails.append(clean)

    phone_matches = re.findall(
        r"(?:\+?1[\s.\-]?)?(?:\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]?\d{4})",
        text,
    )
    raw_phones = tel_links + phone_matches
    phones: List[str] = []
    for phone in raw_phones:
        digits = re.sub(r"\D", "", phone)
        if len(digits) == 11 and digits.startswith("1"):
            digits = digits[1:]
        if len(digits) != 10:
            continue
        formatted = f"({digits[:3]}) {digits[3:6]}-{digits[6:]}"
        if formatted not in phones:
            phones.append(formatted)

    source = "page"
    if mailtos or tel_links:
        source = "mailto/tel link"
    if not emails and not phones:
        source = "not found"

    return {
        "emails": emails[:5],
        "phones": phones[:5],
        "contactUrl": source_url or "",
        "contactSource": source,
    }


def absolute_url(base_url: str, href: str) -> str:
    from urllib.parse import urljoin
    return urljoin(base_url, href)


def likely_contact_links(html: str, base_url: str) -> List[str]:
    soup = BeautifulSoup(html or "", "html.parser")
    links: List[str] = []
    keywords = ["contact", "customer-service", "customer service", "support", "about", "help"]
    for a in soup.find_all("a", href=True):
        label = f"{a.get_text(' ', strip=True)} {a.get('href','')}".lower()
        if any(k in label for k in keywords):
            url = absolute_url(base_url, a.get("href"))
            if is_useful_url(url) and url not in links:
                links.append(url)
    return links[:5]


def fetch_html(url: str) -> Optional[str]:
    try:
        resp = requests.get(
            url,
            timeout=12,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36 SentinelMAP/1.0",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            },
            allow_redirects=True,
        )
        if resp.status_code >= 400:
            return None
        return resp.text
    except Exception:
        return None


def discover_seller_contact(seller_url: str, listing_html: str = "") -> Dict[str, Any]:
    """Best-effort discovery of public email/phone for a seller domain."""
    domain = domain_from_url(seller_url)
    base = f"https://{domain}" if domain else seller_url

    # First try the listing page HTML already fetched.
    found = extract_contacts_from_html(listing_html, seller_url)
    if found.get("emails") or found.get("phones"):
        found["contactSource"] = "listing page"
        return found

    urls: List[str] = []
    if listing_html:
        urls.extend(likely_contact_links(listing_html, seller_url))
    common_paths = ["/contact", "/contact-us", "/customer-service", "/support", "/help", "/about", "/about-us"]
    for path in common_paths:
        u = base.rstrip("/") + path
        if u not in urls:
            urls.append(u)

    for url in urls[:8]:
        html = fetch_html(url)
        if not html:
            continue
        contact = extract_contacts_from_html(html, url)
        if contact.get("emails") or contact.get("phones"):
            contact["contactSource"] = "contact page"
            contact["contactUrl"] = url
            return contact

    return {"emails": [], "phones": [], "contactUrl": base, "contactSource": "not found"}

def extract_price_from_html(html: str) -> Optional[float]:
    """Extract a likely main product price.

    Accuracy rule:
    1. Prefer structured product price data (JSON-LD/meta).
    2. Then prefer actual price elements on the page.
    3. Only fall back to broad visible-text prices if nothing better exists.

    We intentionally do NOT use the lowest price on the whole page anymore because that
    often grabs shipping, coupon, variant, bundle, or unrelated prices.
    """
    soup = BeautifulSoup(html, "html.parser")

    structured_prices: List[float] = []
    structured_prices.extend(prices_from_jsonld(soup))
    structured_prices.extend(prices_from_meta(soup))
    chosen = most_common_price(structured_prices)
    if chosen is not None:
        return chosen

    element_prices = prices_from_price_elements(soup)
    chosen = most_common_price(element_prices)
    if chosen is not None:
        return chosen

    visible_prices = prices_from_visible_text(soup)
    return most_common_price(visible_prices)


def text_from_html(html: str, max_chars: int = 12000) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for bad in soup(["script", "style", "noscript", "svg"]):
        bad.decompose()
    return soup.get_text(" ", strip=True)[:max_chars]


def fetch_page_details(url: str) -> Dict[str, Any]:
    """Return both price and visible text so product matching can reject unrelated brands."""
    try:
        resp = requests.get(
            url,
            timeout=15,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36 SentinelMAP/1.0",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            },
            allow_redirects=True,
        )
        if resp.status_code >= 400:
            return {"price": None, "text": "", "html": ""}
        return {"price": extract_price_from_html(resp.text), "text": text_from_html(resp.text), "html": resp.text}
    except Exception:
        return {"price": None, "text": "", "html": ""}


def fetch_page_price(url: str) -> Optional[float]:
    return fetch_page_details(url).get("price")


def serper_post(endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    api_key = os.getenv("SERPER_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="Missing SERPER_API_KEY. Add it to your .env file, then restart the server.",
        )

    resp = requests.post(
        f"https://google.serper.dev/{endpoint}",
        headers={
            "X-API-KEY": api_key,
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=30,
    )
    if resp.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"Serper API error: {resp.text[:500]}")
    return resp.json()


def build_queries(product: Product) -> List[str]:
    parts = [product.brand, product.title, product.upc, product.sku]
    base = " ".join([str(p).strip() for p in parts if str(p or "").strip()])
    title = product.title.strip()
    sku = product.sku.strip()
    upc = product.upc.strip()
    brand = product.brand.strip()
    queries = []
    if base:
        queries.append(f'"{title}" {sku} {upc} price buy'.strip())
        queries.append(f'"{title}" {brand} shop'.strip())
        if sku:
            queries.append(f'"{sku}" "{title}"')
        if upc:
            queries.append(f'"{upc}"')
    return list(dict.fromkeys([q for q in queries if q.strip()]))


def serper_shopping_search(query: str, num: int) -> List[Dict[str, Any]]:
    data = serper_post("shopping", {"q": query, "num": num})
    results: List[Dict[str, Any]] = []
    for item in data.get("shopping", [])[:num]:
        link = item.get("link") or item.get("productLink")
        if not link or not is_useful_url(link):
            continue
        price = parse_price(item.get("price"))
        results.append({
            "title": item.get("title") or link,
            "url": link,
            "seller": item.get("source") or item.get("seller") or domain_from_url(link),
            "price": price,
            "snippet": item.get("snippet") or item.get("delivery") or "",
            "source": "Google Shopping via Serper.dev",
        })
    return results


def serper_web_search(query: str, num: int) -> List[Dict[str, Any]]:
    data = serper_post("search", {"q": query, "num": num})
    results: List[Dict[str, Any]] = []
    for item in data.get("organic", [])[:num]:
        link = item.get("link")
        if not link or not is_useful_url(link):
            continue
        results.append({
            "title": item.get("title") or link,
            "url": link,
            "seller": domain_from_url(link),
            "price": None,
            "snippet": item.get("snippet") or "",
            "source": "Google Web Search via Serper.dev",
        })
    return results


def collect_candidate_listings(product: Product, max_results_per_source: int) -> List[Dict[str, Any]]:
    """Collect both Google Shopping and regular Google Web results.

    Shopping gives fast price hits. Web search finds regular seller websites.
    We dedupe by URL, then crawl web results to extract price.
    """
    candidates: List[Dict[str, Any]] = []
    seen_urls = set()
    for query in build_queries(product):
        for item in serper_shopping_search(query, max_results_per_source):
            url = item["url"]
            if url not in seen_urls:
                seen_urls.add(url)
                candidates.append(item)
        for item in serper_web_search(query, max_results_per_source):
            url = item["url"]
            if url not in seen_urls:
                seen_urls.add(url)
                candidates.append(item)
    return candidates

@app.post("/api/scan")
def scan(req: ScanRequest):
    if not os.getenv("SERPER_API_KEY"):
        raise HTTPException(
            status_code=400,
            detail="Missing SERPER_API_KEY. Create a .env file next to requirements.txt with SERPER_API_KEY=your_key, then restart the server.",
        )

    violators: List[Dict[str, Any]] = []
    seen_violation_keys = set()
    total_checked = 0
    total_crawled = 0
    products_scanned = 0
    skipped_no_price = 0
    skipped_compliant = 0
    skipped_product_mismatch = 0
    contact_cache: Dict[str, Dict[str, Any]] = {}

    max_per_source = max(1, min(req.max_results_per_product or 8, 10))
    products_to_scan = select_products_for_scan(req.products, req.scan_mode, req.custom_count)

    for product in products_to_scan:
        map_price = normalize_result_price(product.map)
        if map_price is None or map_price <= 0:
            continue

        products_scanned += 1
        candidates = collect_candidate_listings(product, max_per_source)
        total_checked += len(candidates)

        for item in candidates:
            url = item.get("url")
            if not url:
                continue

            serper_price = item.get("price")
            page_text = ""
            listing_title = item.get("title") or product.title
            snippet = item.get("snippet") or ""

            # PRICE ACCURACY RULE:
            # Always try to verify price from the seller page first, even for Google Shopping results.
            # Google Shopping prices can be cached, stale, or tied to a variant.
            page = fetch_page_details(url)
            page_price = page.get("price")
            page_text = page.get("text") or ""
            listing_html = page.get("html") or ""
            total_crawled += 1

            # Use seller page price when available. Fall back to Serper/Shopping price only when
            # the website page did not expose a usable price.
            raw_price = page_price if page_price is not None else serper_price
            price_source = "seller page verified" if page_price is not None else "Serper shopping fallback"

            # PRODUCT MATCH RULE:
            # Do not flag unrelated brands/products just because a low price was found.
            if not is_matching_product(product, listing_title, snippet, page_text):
                skipped_product_mismatch += 1
                continue

            found_price = normalize_result_price(raw_price)
            if found_price is None:
                skipped_no_price += 1
                continue

            # CRITICAL MAP RULE:
            # Only prices BELOW MAP are violations. Equal or higher prices are compliant.
            if not is_below_map(found_price, map_price):
                skipped_compliant += 1
                continue

            domain = domain_from_url(url)
            seller = item.get("seller") or domain or "Unknown seller"
            seller_home = "https://" + domain if domain else url
            if domain not in contact_cache:
                contact_cache[domain] = discover_seller_contact(seller_home, listing_html)
            contact = contact_cache.get(domain, {"emails": [], "phones": [], "contactUrl": seller_home, "contactSource": "not found"})

            # DEDUPE RULE:
            # One seller should only create one scan result per SKU/product.
            # Serper can return the same listing from multiple queries, and some sites
            # expose the same product URL more than once. This prevents duplicate rows,
            # inflated counts, and duplicate outreach to the same seller for the same item.
            product_key = (product.sku or product.upc or product.title or "").strip().lower()
            seller_key = (domain or seller or "unknown").strip().lower()
            violation_key = (seller_key, product_key)
            if violation_key in seen_violation_keys:
                continue
            seen_violation_keys.add(violation_key)

            violators.append({
                "id": f"REAL-{product.sku or product.upc or 'SKU'}-{len(violators)+1}",
                "productTitle": product.title,
                "sku": product.sku,
                "source": item.get("source") or "Serper.dev",
                "seller": seller,
                "sellerUrl": seller_home,
                "sellerDomain": domain,
                "sellerEmail": (contact.get("emails") or [""])[0],
                "sellerPhone": (contact.get("phones") or [""])[0],
                "sellerEmails": contact.get("emails") or [],
                "sellerPhones": contact.get("phones") or [],
                "contactUrl": contact.get("contactUrl") or seller_home,
                "contactSource": contact.get("contactSource") or "not found",
                "listingTitle": item.get("title") or product.title,
                "listingUrl": url,
                "foundPrice": found_price,
                "mapPrice": map_price,
                "difference": round(found_price - map_price, 2),
                "priceSource": price_source,
                "status": "MAP Violation",
                "approved": False,
                "rejected": False,
            })

    return {
        "mode": "live web + shopping",
        "productsScanned": products_scanned,
        "listingsChecked": total_checked,
        "pagesCrawled": total_crawled,
        "violatorCount": len(violators),
        "skippedNoPrice": skipped_no_price,
        "skippedCompliantOrAboveMap": skipped_compliant,
        "skippedProductMismatch": skipped_product_mismatch,
        "scanMode": req.scan_mode,
        "requestedProducts": len(req.products),
        "productsSelectedForScan": len(products_to_scan),
        "results": violators,
    }
