import csv
import numpy as np
import pandas as pd
from math import isnan
import pickle

init_csv = pd.read_csv('HCL_ICS_X.csv')  
carit_nan = []
# print(init_csv.iloc[0])
for index, row in init_csv.iterrows():
    print(row)
    for element in row.iloc[2 : 17]:
        if isnan(element):
            carit_nan.append(row.iloc[0])
            break
    # ind += 1

print(len(carit_nan))
    # carit_nan = [init_csv.iloc[i, 0] for i in ]
# for i in init_csv.iloc[0]:
#     print(i)
with open('carit_nan.pickle', 'wb') as handle:
    pickle.dump(carit_nan, handle)

print(init_csv.iloc[1, 0])
# with open('HCL_ICS_X.csv') as input, open('HCL_ICS_X_new.csv', 'w', newline='') as output:
#     writer = csv.writer(output)
#     for row in csv.reader(input):
#         if any(field.strip() for field in row):
#             writer.writerow(row)

# with open('HCL_ICS_X.csv') as input, open('HCL_ICS_X_no_blank.csv', 'w', newline='') as output:
#     print(np.array(list(input)).shape)
    # writer = csv.writer(output)
    # for row in csv.reader(input):
    #     if all(field.strip() for field in row):
    #         writer.writerow(row)