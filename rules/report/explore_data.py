import pandas as pd

# Read the Excel file
df = pd.read_excel('LFVN_06-10_20-10_Labled.xlsx')

print('Columns:', df.columns.tolist())
print('\nShape:', df.shape)
print('\nFirst 10 rows:')
print(df.head(10))
print('\nData types:')
print(df.dtypes)
print('\nUnique values sample for each column:')
for col in df.columns:
    unique_vals = df[col].unique()
    print(f'\n{col}: {unique_vals[:10] if len(unique_vals) > 10 else unique_vals}')
    print(f'  Total unique: {len(unique_vals)}')
