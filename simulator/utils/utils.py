import pandas as pd

def set_csv_column(csv_path, column_name, value):
    """
    Set a specific column in a CSV file to a given value.
    """

    df = pd.read_csv(csv_path)
    if column_name in df.columns:
        df[column_name] = value
        df.to_csv(csv_path, index=False)
    else:
        raise ValueError(f"Column '{column_name}' does not exist in the CSV file.")


def set_file_row(file_path, prefix, value):
    # Read all lines from the file
    with open(file_path, 'r') as f:
        lines = f.readlines()

    # Modify the line with the given prefix
    for i, line in enumerate(lines):
        if line.startswith(prefix + ":"):
            lines[i] = f"{prefix}: {value}\n"
            break  # Stop after first match

    # Write back the modified lines
    with open(file_path, 'w') as f:
        f.writelines(lines)
