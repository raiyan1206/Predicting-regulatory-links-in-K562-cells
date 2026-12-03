from hashlib import sha256
from pathlib import Path
from time import sleep
from urllib.error import URLError
from urllib.request import urlopen

BASE = ("https://raw.githubusercontent.com/EngreitzLab/"
        "CRISPR_comparison/v1.0.0/resources/crispr_data/")
FILES = {
    "training_K562": (
        "9eddfe18f6797ba33db8ba7e75378cc6"
        "af6b79cbb83f62d470c6e0cefed79405"),
    "heldout_5_cell_types": (
        "7783534a5ecd0a3b4bccb1923d60c050"
        "7536afb81dc0c886392667df4e5ffd38"),
}


def main():
    raw = Path("raw")
    raw.mkdir(exist_ok=True)
    manifest = ["name\tbytes\tsha256\turl"]
    for tag, expected in FILES.items():
        name = f"EPCrisprBenchmark_combined_data.{tag}.GRCh38.tsv.gz"
        url = BASE + name
        path = raw / name
        if path.exists():
            data = path.read_bytes()
        else:
            for attempt in range(3):
                try:
                    with urlopen(url, timeout=90) as response:
                        data = response.read()
                    break
                except (URLError, TimeoutError):
                    if attempt == 2:
                        raise
                    sleep(2 ** attempt)
        digest = sha256(data).hexdigest()
        if digest != expected:
            raise ValueError(f"Unexpected SHA-256 for {name}: {digest}")
        if not path.exists():
            temp = path.with_suffix(".partial")
            temp.write_bytes(data)
            temp.replace(path)
        print(tag, len(data), digest)
        manifest.append(f"{name}\t{len(data)}\t{digest}\t{url}")
    (raw / "manifest.tsv").write_text("\n".join(manifest) + "\n")


if __name__ == "__main__":
    main()
