"""Stop only the identified local application through its authenticated endpoint."""

import json
import urllib.error
import urllib.request


def main():
    base = "http://127.0.0.1:8765"
    try:
        with urllib.request.urlopen(base + "/health", timeout=3) as response:
            if json.load(response).get("app") != "isaret-koprusu":
                raise RuntimeError("Bu portta İşaret Köprüsü çalışmıyor.")
        with urllib.request.urlopen(base + "/api/bootstrap", timeout=3) as response:
            token = json.load(response)["token"]
        request = urllib.request.Request(
            base + "/api/shutdown",
            data=b"{}",
            headers={"Content-Type": "application/json", "X-Local-Token": token},
        )
        with urllib.request.urlopen(request, timeout=5):
            print("Yerel uygulama kapatılıyor.")
    except urllib.error.URLError:
        print("Yerel uygulama zaten kapalı.")


if __name__ == "__main__":
    main()
