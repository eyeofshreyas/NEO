try:
    with open('debug_startup.log', 'r', encoding='utf-16') as f:
        print("--- LOG START (UTF-16) ---")
        lines = f.readlines()
        for line in lines[:20]: # Print first 20 lines
            print(line.strip())
        print("--- LOG END ---")
except Exception as e:
    print(f"Failed to read UTF-16: {e}")
