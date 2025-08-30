import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse

def crawl_website(base_url, max_pages=50):
    visited = set()
    to_visit = [base_url]

    while to_visit and len(visited) < max_pages:
        url = to_visit.pop(0)
        if url in visited:
            continue
        try:
            resp = requests.get(url, timeout=10)
            if resp.status_code != 200:
                continue
            visited.add(url)
            soup = BeautifulSoup(resp.text, "html.parser")

            # Extract all internal links
            for link in soup.find_all("a", href=True):
                full_url = urljoin(base_url, link['href'])
                if urlparse(full_url).netloc == urlparse(base_url).netloc:
                    if full_url not in visited:
                        to_visit.append(full_url)
        except Exception as e:
            print(f"Failed to crawl {url}: {e}")

    return list(visited)

# # Example
# all_urls = crawl_website("https://appycodes.dev", max_pages=20)
# print(f"Crawled {len(all_urls)} pages")
# print(all_urls)
