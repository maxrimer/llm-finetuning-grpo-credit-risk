import pandas as pd




def read_csv_data(path):
    data = pd.read_csv(path, usecols=[i for i in range(1,11)])
    return data