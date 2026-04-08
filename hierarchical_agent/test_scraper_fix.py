import asyncio
import httpx
import trafilatura

async def test_scrape():
    url = "https://www.health.com/does-watermelon-help-you-poop-11808609"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    print(f"Testing scrape for: {url}")
    try:
        async with httpx.AsyncClient(headers=headers, timeout=10.0, follow_redirects=True) as client:
            response = await client.get(url)
            print(f"Status Code: {response.status_code}")
            response.raise_for_status()
            text = trafilatura.extract(response.text)
            if text:
                print(f"Success! Extracted {len(text)} characters.")
                print("First 100 chars:", text[:100])
            else:
                print("Failed to extract text content.")
    except Exception as e:
        print(f"Scrape Error: {e}")

if __name__ == "__main__":
    asyncio.run(test_scrape())
