import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import io, base64

def summary_stats(df):
    return df.describe(include='all').transpose()

def corr_heatmap_png(df):
    plt.figure(figsize=(8,6))
    sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm')
    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format='png')
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')
