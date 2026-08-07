import numpy as np
import pandas as pd
from scipy.sparse import issparse
import scanpy as sc

pro_adata = sc.read_h5ad('input/train_pro.h5ad')

# 常用蛋白表达矩阵预处理流程
# 1. 检查是否为稀疏矩阵，转为稠密
if issparse(pro_adata.X):
    protein_expr = pro_adata.X.toarray()
else:
    protein_expr = pro_adata.X

# 2. 对蛋白表达矩阵进行log1p归一化（常用预处理）
protein_expr_log1p = np.log1p(protein_expr)

# 3. 构建DataFrame，便于后续分析
protein_expr_df = pd.DataFrame(
    protein_expr_log1p,
    index=pro_adata.obs_names,
    columns=pro_adata.var_names
)

# 4. 可选：标准化（z-score），如有需要可取消注释
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
protein_expr_zscore = scaler.fit_transform(protein_expr_log1p)
protein_expr_df = pd.DataFrame(
    protein_expr_zscore,
    index=pro_adata.obs_names,
    columns=pro_adata.var_names
)

# 显示zscore的均值和方差（用于逆变换）
print("Z-score 均值（mean_）:")
print(scaler.mean_)
print("Z-score 方差（var_）:")
print(scaler.var_)

# 选中需要预测的蛋白
protein_list = [
    "synd", "FOXP3", "CD16", "CD31", "CXCL13", "Ki67", "OLIG2", "CXCR5", "HLA-A", "PD-L1",
    "PSD95", "CD20", "CD68", "CD44", "SMA", "MSH6", "CD23", "GFAP", "SYNA", "Podoplanin",
    "Vimentin", "CD47", "CD74", "SIRP", "Granzyme B", "IDH1", "MPO", "CD45", "CD21", "FIBR",
    "C-KIT", "CD3e", "TOX", "PD-1", "PDGFR", "CD4", "MAP2", "CD8", "MGMT", "CD38",
    "HLA-DR", "CD14", "ICOS", "Granzyme K"
]
protein_expr_df = protein_expr_df[protein_list]

# 5. 查看预处理后的数据
print("Preprocessed protein expression matrix (first 5 rows, 5 columns):")
print(protein_expr_df.iloc[:5])

# 保存spot位置与蛋白表达矩阵为csv
# 保存spot位置与蛋白表达矩阵为csv

# 假设spot位置信息在pro_adata.obs中
spot_pos_df = pro_adata.obs.copy()

# 合并spot位置信息和蛋白表达数据
merged_df = pd.concat([spot_pos_df, protein_expr_df], axis=1)

# 保存为csv文件
merged_df.to_csv("input/spot_protein_expression.csv")

