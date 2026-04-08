"""
Generate PNG image from Mermaid diagram using mermaid.ink API.
No extra dependencies needed beyond 'requests'.
"""

import base64
import pathlib
import requests

MMD_FILE = pathlib.Path(__file__).parent / "hierarchical_agent_current.mmd"
OUT_FILE = pathlib.Path(__file__).parent / "hierarchical_agent_current.png"


def mermaid_to_png(mmd_path: pathlib.Path, out_path: pathlib.Path) -> None:
    mmd_text = mmd_path.read_text(encoding="utf-8")

    # Encode to base64 URL-safe (mermaid.ink uses base64 of the raw diagram text)
    encoded = base64.urlsafe_b64encode(mmd_text.encode("utf-8")).decode("utf-8")
    url = f"https://mermaid.ink/img/{encoded}?type=png&bgColor=white&width=2400"

    print(f"Sending request to mermaid.ink ...")
    resp = requests.get(url, timeout=60)

    if resp.status_code != 200:
        print(f"[ERROR] mermaid.ink returned HTTP {resp.status_code}")
        print(f"  Response: {resp.text[:300]}")

        # Fallback: try Kroki.io
        print("Trying Kroki.io fallback ...")
        kroki_url = "https://kroki.io/mermaid/png"
        resp = requests.post(
            kroki_url,
            data=mmd_text.encode("utf-8"),
            headers={"Content-Type": "text/plain"},
            timeout=60,
        )
        if resp.status_code != 200:
            print(f"[ERROR] Kroki.io returned HTTP {resp.status_code}: {resp.text[:200]}")
            return

    out_path.write_bytes(resp.content)
    size_kb = len(resp.content) / 1024
    print(f"[SUCCESS] Image saved: {out_path}  ({size_kb:.1f} KB)")


if __name__ == "__main__":
    mermaid_to_png(MMD_FILE, OUT_FILE)
