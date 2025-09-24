import csv
import numpy as np
import pandas as pd
from math import isnan
import pickle

data_wo_flanker = pd.read_csv('HCL_ICS_X.csv')  
data_w_flanker = pd.read_csv('HCL_ICS.csv')  
print(data_wo_flanker.to_numpy().shape)
print("Male: ", data_wo_flanker[data_wo_flanker['q_gender'] == 1.0].to_numpy().shape)
print("Female: ", data_wo_flanker[data_wo_flanker['q_gender'] == 2.0].to_numpy().shape)
print("White: ", data_wo_flanker[data_wo_flanker['q_race'] == '1'].to_numpy().shape)
print("Non Nan Race: ", data_wo_flanker[data_wo_flanker['q_race'] == data_wo_flanker['q_race']].to_numpy().shape)
age_list = data_wo_flanker['q_age'].to_numpy()
age_list = age_list[age_list == age_list]
print(age_list.shape)
print("White: ", np.min(age_list), np.median(age_list), np.max(age_list))

print(data_w_flanker.to_numpy().shape)
print("Male: ", data_w_flanker[data_w_flanker['q_gender'] == 1].to_numpy().shape)
print("Female: ", data_w_flanker[data_w_flanker['q_gender'] == 2].to_numpy().shape)
print("White: ", data_w_flanker[data_w_flanker['q_race'] == '1'].to_numpy().shape)
print("Non Nan Race: ", data_w_flanker[data_w_flanker['q_race'] == data_w_flanker['q_race']].to_numpy().shape)
age_list = data_w_flanker['q_age'].to_numpy()
age_list = age_list[age_list == age_list]
print(age_list.shape)

print("White: ", np.min(age_list), np.median(age_list), np.max(age_list))