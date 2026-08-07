import pandas as pd
import os
import sys

base_result_path = sys.argv[1]
to_merge_result_path_1 = sys.argv[2]
to_merge_result_path_2 = sys.argv[3]
output_path = sys.argv[4]

if __name__ == "__main__":
    base_result = pd.read_csv(base_result_path)
    to_merge_result_1 = pd.read_csv(to_merge_result_path_1)
    to_merge_result_2 = pd.read_csv(to_merge_result_path_2)

    base_result[['synd', 'CD44', 'CD14']] = to_merge_result_1[['synd', 'CD44', 'CD14']]
    base_result[['IDH1', 'MAP2']] = to_merge_result_2[['IDH1', 'MAP2']]

    if not os.path.exists(os.path.dirname(output_path)):
        os.makedirs(os.path.dirname(output_path))
    base_result.to_csv(output_path, index=False)