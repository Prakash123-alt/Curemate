import requests
import json

def test_manual():
    # Aspirin: 1191, Warfarin: 11289 (High risk)
    # Aspirin: 1191, Clopidogrel: 329687 (High risk)
    rxcuis = ["1191", "11289"]
    url = f"https://rxnav.nlm.nih.gov/REST/interaction/list.json"
    params = {"rxcuis": f"[{','.join(rxcuis)}]"}
    
    print(f"Requesting: {url} with params {params}")
    resp = requests.get(url, params=params)
    print(f"Status: {resp.status_code}")
    data = resp.json()
    print(f"Response: {json.dumps(data, indent=2)}")

if __name__ == "__main__":
    test_manual()
