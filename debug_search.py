import os

search_path = r"d:\CODEING\PROJECTS\ARIA\.venv"
search_str = "OCR Manuscript"

print(f"Searching for '{search_str}' in {search_path}...")

for root, dirs, files in os.walk(search_path):
    # if ".venv" in root: continue # Start searching inside venv
    for file in files:
        if file.endswith((".py", ".json", ".js", ".txt", ".md")):
            path = os.path.join(root, file)
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                    if search_str in content:
                        print(f"FOUND IN: {path}")
            except Exception as e:
                pass
print("Search complete.")
