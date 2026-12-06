"""Build data/cmu_index.csv from the CMU MoCap search page (one-off, network)."""
import csv, re, sys, urllib.request

URL = "http://mocap.cs.cmu.edu/search.php?subjectnumber=%25&motion=%25"

def parse(html: str):
    rows = []
    for block in re.split(r"Subject #", html)[1:]:
        subj = int(re.match(r"(\d+)", block).group(1))
        text = re.sub(r"<[^>]*>", "|", block)
        text = re.sub(r"\|[\s|]*", "|", text)
        # trial|description|...|amc|...|fps|Feedback
        for m in re.finditer(r"\|(\d+)\|([^|]+)\|(?:[^|]*\|)*?(\d+)\|Feedback", text):
            rows.append((subj, int(m.group(1)), m.group(2).strip(), int(m.group(3)), "amc" in m.group(0)))
    return rows

if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else None
    html = open(src).read() if src else urllib.request.urlopen(URL).read().decode("latin-1")
    rows = parse(html)
    with open("data/cmu_index.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["subject", "trial", "description", "fps", "has_amc"])
        w.writerows(rows)
    print(len(rows), "trials")
