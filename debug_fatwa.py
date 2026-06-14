"""
Debug script to fetch a real fatwa page and inspect its HTML structure
"""
import asyncio
import httpx
from urllib.parse import quote

async def fetch_fatwa():
    url = "https://www.islamweb.net/ar/fatwa/140302/حكم-من-طاف-أقل-من-سبعة-أشواط-جاهلا-ثم-سعى-وتحلل"
    
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "ar,en;q=0.9",
    }
    
    async with httpx.AsyncClient(headers=headers, timeout=30, follow_redirects=True) as client:
        print(f"Fetching: {url}")
        resp = await client.get(url)
        print(f"Status: {resp.status_code}")
        print(f"Content length: {len(resp.text)}")
        
        # Save the full HTML
        with open('debug_fatwa_page.html', 'w', encoding='utf-8') as f:
            f.write(resp.text)
        
        # Look for patterns
        html = resp.text
        
        # Search for question/answer markers
        markers = [
            'السؤال',
            'الإجاب',
            'الجواب',
            'الفتوى',
            'موضوع',
            'تفاصيل',
            'fatwa-question',
            'fatwa-answer',
            'question',
            'answer'
        ]
        
        print("\n=== Searching for markers ===")
        for marker in markers:
            count = html.count(marker)
            if count > 0:
                print(f"'{marker}': {count} occurrences")
                # Find first occurrence context
                idx = html.find(marker)
                if idx >= 0:
                    start = max(0, idx - 100)
                    end = min(len(html), idx + 200)
                    print(f"  Context: ...{html[start:end]}...")
        
        # Look for h3 tags
        import re
        h3_matches = re.findall(r'<h3[^>]*>([^<]+)</h3>', html)
        print(f"\n=== Found {len(h3_matches)} h3 tags ===")
        for i, h3 in enumerate(h3_matches[:10]):
            print(f"{i+1}. {h3.strip()}")
        
        # Look for common structure patterns
        patterns = [
            r'<div[^>]*class="[^"]*question[^"]*"[^>]*>',
            r'<div[^>]*class="[^"]*answer[^"]*"[^>]*>',
            r'<div[^>]*class="[^"]*fatwa[^"]*"[^>]*>',
            r'<section[^>]*class="[^"]*fatwa[^"]*"[^>]*>',
        ]
        
        print("\n=== Searching for structure patterns ===")
        for pattern in patterns:
            matches = re.findall(pattern, html, re.IGNORECASE)
            if matches:
                print(f"Pattern: {pattern}")
                print(f"Found: {len(matches)} matches")
                if matches:
                    print(f"Example: {matches[0][:100]}...")

if __name__ == "__main__":
    asyncio.run(fetch_fatwa())