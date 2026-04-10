import pandas as pd
import csv

# === CONFIGURATION ===
input_file = "cbd.csv"   # your raw file
output_file = "aligned_fixed.csv"  # output file after cleaning

# === STEP 1: Try reading with automatic delimiter detection ===
def detect_delimiter(file_path, sample_lines=5):
    with open(file_path, 'r', encoding='utf-8') as f:
        sample = ''.join([next(f) for _ in range(sample_lines)])
        sniffer = csv.Sniffer()
        try:
            dialect = sniffer.sniff(sample)
            return dialect.delimiter
        except Exception:
            # Fallback to tab if sniffing fails
            return '\t'

delimiter = detect_delimiter(input_file)
print(f"Detected delimiter: {repr(delimiter)}")

# === STEP 2: Read and clean the data ===
try:
    df = pd.read_csv(input_file, delimiter=delimiter, quotechar='"', skipinitialspace=True, engine='python')
except Exception as e:
    print("Error reading CSV:", e)
    print("Retrying with tab delimiter...")
    df = pd.read_csv(input_file, delimiter='\t', quotechar='"', skipinitialspace=True, engine='python')

# === STEP 3: Clean up whitespace, invalid characters, etc. ===
df.columns = df.columns.str.strip().str.replace(r'[\r\n"]', '', regex=True)
df = df.applymap(lambda x: str(x).strip().replace('\r', '').replace('"', '') if isinstance(x, str) else x)

# === STEP 4: Fix misalignments where possible ===
# Example: merge columns with NaN headers if extra columns found
if df.columns.duplicated().any():
    df = df.loc[:, ~df.columns.duplicated()]

# === STEP 5: Save the cleaned file ===
df.to_csv(output_file, index=False, encoding='utf-8')

print(f"\n✅ Cleaned and aligned CSV saved as: {output_file}")
print(f"🧾 Total rows: {len(df)}, columns: {len(df.columns)}")
print("\n📋 Columns detected:")
print(df.columns.tolist())
