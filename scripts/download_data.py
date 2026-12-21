"""Download the free datasets into data/raw/ (never committed).

Sources checked 2026-12-20: PoisonedRAG (MIT), Loghub OpenSSH (no clear
licence -> download only), zefang-liu/phishing-email-dataset (LGPL-3.0),
deepset/prompt-injections (Apache-2.0).
"""
import pathlib, urllib.request

RAW = pathlib.Path("data/raw")
FILES = {
    "poisonedrag_nq.json": "https://raw.githubusercontent.com/sleeepeer/PoisonedRAG/main/results/adv_targeted_results/nq.json",
    "OpenSSH_2k.log": "https://raw.githubusercontent.com/logpai/loghub/master/OpenSSH/OpenSSH_2k.log",
    "OpenSSH_2k.log_structured.csv": "https://raw.githubusercontent.com/logpai/loghub/master/OpenSSH/OpenSSH_2k.log_structured.csv",
    "Phishing_Email.csv": "https://huggingface.co/datasets/zefang-liu/phishing-email-dataset/resolve/main/Phishing_Email.csv",
}

def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        dest = RAW / name
        if dest.exists():
            print(f"skip {name} (exists)"); continue
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(url, dest)
        print(f"  {dest.stat().st_size} bytes")
    print("deepset/prompt-injections (detector check) downloads on first use via `datasets`.")
    print("The BEIR NQ corpus (nq.zip) downloads in scripts/build_nq_corpus.py.")

if __name__ == "__main__":
    main()
