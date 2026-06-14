import os

# Folders you want to include
folders = [
    "api",
    "backtesting",
    "evaluation",
    "experiments",
    "indicators",
    "models",
    "preprocessing",
    "regime",
    "scraping",
    "scripts",
    "utils"
]

# Individual files
root_files = ["app.py", "config.py"]

output_file = "selected_code.txt"

with open(output_file, "w", encoding="utf-8") as outfile:

    # Process folders
    for folder in folders:
        if not os.path.exists(folder):
            continue

        for root, dirs, files in os.walk(folder):
            for file in files:
                if file.endswith(".py"):
                    file_path = os.path.join(root, file)

                    outfile.write("\n" + "="*80 + "\n")
                    outfile.write(f"FILE: {file_path}\n")
                    outfile.write("="*80 + "\n\n")

                    try:
                        with open(file_path, "r", encoding="utf-8") as f:
                            outfile.write(f.read())
                    except Exception as e:
                        outfile.write(f"Error reading file: {e}\n")

    # Process root-level files
    for file in root_files:
        if os.path.exists(file):
            outfile.write("\n" + "="*80 + "\n")
            outfile.write(f"FILE: {file}\n")
            outfile.write("="*80 + "\n\n")

            try:
                with open(file, "r", encoding="utf-8") as f:
                    outfile.write(f.read())
            except Exception as e:
                outfile.write(f"Error reading file: {e}\n")

print(f"Selected project code saved to {output_file}")