from cProfile import label
from copy import deepcopy
import pandas as pd
import matplotlib.pyplot as plt
data = pd.read_csv("HCL_ICS_X.csv")
from sklearn import svm
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.preprocessing import normalize
from random import random
import numpy as np
from itertools import combinations
from sklearn import tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neighbors import KNeighborsRegressor

# load data
data = pd.read_csv("HCL_ICS_X.csv")

# participants strategies
strategies = data[['coop2', 'coop_meXotX','coop_meXotY','coop_meYotX','coop_meYotY']]
strategies1 = strategies.to_numpy()
strategies = np.repeat(strategies1[:, :, np.newaxis], 31, axis = 2)

# Deterministic strategies
# A few strantegies: [coop1&2, coop, coop_meXotX, coop_meXotY, coop_meYotX, coop_meYotY]
coop = np.array([[100, 100, 100, 100, 100]])
defect = np.array([[0, 0, 0, 0, 0]])
titfortat = np.array([[100, 100, 0, 100, 0]])
antititfortat = np.array([[100, 0, 100, 0, 100]])
bully = np.array([[0, 0,100,0,100]])
BitterCoopDef = np.array([[0, 100, 0, 100, 100]])
BitterCoopCoop = np.array([[100, 100, 0, 100, 100]])
alternator = np.array([[100, 0, 0, 100, 100]])
CoopDef = np.array([[0, 100, 100, 100, 100]])
CoopBothDefD = np.array([[0, 0, 0, 0, 100]])
CoopBothDefC = np.array([[100, 0, 0, 0, 100]])
CuriousDef = np.array([[100, 0, 0, 0, 0]])
CyclerDC = np.array([[0, 0, 0, 100, 100]])
ForteenCoop = np.array([[100, 100, 100, 100, 0]])
ForteenDef = np.array([[0, 100, 100, 100, 0]])
Grim = np.array([[100, 100, 0, 0, 0]])
SevenCoop = np.array([[100, 0, 100, 100, 100]])
SevenDef = np.array([[0, 0, 100, 100, 100]])
Stubborn_Def = np.array([[0, 100, 0, 0, 0]])
SuspiciousTitForTat = np.array([[0, 100, 0, 100, 0]])
SuckerCoop = np.array([[100, 0, 100, 0, 0]])
SuckerDef = np.array([[0, 0, 100, 0, 0]])
ThirteenCoop = np.array([[100, 100, 100, 0, 100]])
ThirteenDef = np.array([[0, 100, 100, 0, 100]])
TwoCoop = np.array([[100, 0, 0, 100, 0]])
TwoDef = np.array([[0, 0, 0, 100, 0]])
WinShiftLoseStayD = np.array([[0, 0, 100, 100, 0]]) 
WinShiftLoseStayC = np.array([[100, 0, 100, 100, 0]])
WinStayLoseShiftC = np.array([[100, 100,0,0,100]])
WinStayLoseShiftD = np.array([[0, 100,0,0,100]])
randomsw = np.array([[50, 50,50,50,50]])

strategy_clusters = np.concatenate((coop, defect, titfortat, antititfortat, bully, 
                                    BitterCoopDef, BitterCoopCoop, alternator, CoopDef,
                                    CoopBothDefD, CoopBothDefC, CuriousDef, CyclerDC, 
                                    ForteenCoop, ForteenDef, Grim, SevenCoop, SevenDef, 
                                    Stubborn_Def, SuspiciousTitForTat, SuckerCoop, 
                                    SuckerDef, ThirteenCoop, ThirteenDef, TwoCoop, 
                                    TwoDef, WinShiftLoseStayD, WinShiftLoseStayC, 
                                    WinStayLoseShiftC, WinStayLoseShiftD, randomsw))

StrategyNames = ['coop', 'defect', 'titfortat', 'antititfortat', 'bully', 'BitterCoopDef',
                'BitterCoopCoop', 'alternator','CoopDef','CoopBothDefD', 'CoopBothDefC',
                'CuriousDef', 'CyclerDC', 'ForteenCoop','ForteenDef', 'Grim', 'SevenCoop', 
                'SevenDef', 'Stubborn_Def', 'SuspiciousTitForTat', 'SuckerCoop', 'SuckerDef',
                'ThirteenCoop', 'ThirteenDef', 'TwoCoop', 'TwoDef', 'WinShiftLoseStayD', 
                'WinShiftLoseStayC', 'WinStayLoseShiftC', 'WinStayLoseShiftD', 'randomsw']

# A few strategies that we want to see in the plot
select_strategies = ['randomsw', 'titfortat', 'defect', 'coop', 'other', 'Stubborn_Def', 'SuspiciousTitForTat',
                    'ForteenCoop', 'Grim', 'BitterCoopCoop', 'SuckerDef']

# Nearest deterministic strategy
sub = strategies - strategy_clusters.T
dist = np.linalg.norm(sub, axis = 1)
ind = np.argmin(dist, axis = 1)
ind = ind[1:]
oind = deepcopy(ind)
unique, counts = np.unique(ind, return_counts=True)
sn = deepcopy(StrategyNames)
counts, sn  = zip(*sorted(zip(counts, sn), reverse=True))

## Bar plot of different strategies of the data
# plt.bar(StrategyNames,counts)
# plt.show()
# print(strategies1[ind == 30])

## Select diff features of the data
# X = data[['ddt_log_k', 'carit_total_correct','carit_go_correct','carit_nogo_correct' \
#     ,'carit_mean_rt_go','q_gender','q_age','q_demrep'\
#         ,'q_cash_choice','nfc','risk','trust','Edu','Income','WVS106_1','WVS108_1',\
#             'WVS176_1','WVS250_1','bel2','bel2_5','urbanrural',\
#                 'urchild','q_income','q_maternal','q_household','q_neuro','q_anxious',\
#                 'q_exercise','q_sleep_1','q_screen_1','CRT','bmi']].to_numpy()

# 'ddt_log_k', 'q_cash_choice', 'risk'
# 'carit_total_correct','carit_go_correct','carit_nogo_correct' ,'carit_mean_rt_go', 'nfc', 'CRT'
# 'trust', 'bel2'
# 'WVS106_1', ,'WVS108_1'

# X = data[['carit_total_correct','carit_go_correct','carit_nogo_correct'\
#            ,'carit_mean_rt_go', 'nfc', 'CRT']].to_numpy() 
# X = X[1:]

# X = data[['ddt_log_k', 'q_cash_choice', 'risk']].to_numpy() 
# X = X[1:]

# X = data[['trust', 'bel2']].to_numpy() 
# X = X[1:]

# X = data[['WVS106_1', 'WVS108_1']].to_numpy() 
# X = X[1:] 
# FitGroup = [['carit_total_correct','carit_go_correct','carit_nogo_correct'\
#            ,'carit_mean_rt_go', 'nfc', 'CRT'], ['ddt_log_k', 'q_cash_choice', 'risk'], \
#             ['trust', 'bel2'], ['WVS106_1', 'WVS108_1'], ['ddt_log_k', 'carit_total_correct','carit_go_correct','carit_nogo_correct' \
#             ,'carit_mean_rt_go','q_gender','q_age','q_demrep'\
#             ,'q_cash_choice','nfc','risk','trust','Edu','Income','WVS106_1','WVS108_1',\
#             'WVS176_1','WVS250_1','bel2','bel2_5','urbanrural',\
#             'urchild','q_income','q_maternal','q_household','q_neuro','q_anxious',\
#             'q_exercise','q_sleep_1','q_screen_1','CRT','bmi']]
# fg = ['carit_total_correct','carit_go_correct','carit_nogo_correct'\
#            ,'carit_mean_rt_go', 'nfc', 'CRT']

# Plot the strategy bar plot for crt______________________________________________________________________
# fg = ['CRT']
# X = data[fg].to_numpy()
# X = X[1:]
# print(X.shape)

# ## Dismiss data points closest to random strategy. 
# # X = X[(ind != 30)]
# # new_ind = ind[ind != 30]
# # y = np.ones(new_ind.shape)
# # for ei in range(len(new_ind)):
# #     if new_ind[ei] == 0 or new_ind[ei] == 1 or new_ind[ei] == 31:
# #         y[ei] = 0

# # replace nans with -1
# ar_nan = np.where( ~np.isfinite(X))
# for d0, d1 in zip(ar_nan[0], ar_nan[1]):
#     X[d0,d1] = -1

# print(len(X), len(oind))
# crt_ind_3 = oind[X.flatten() == 3]
# crt_ind_2 = oind[X.flatten() == 2]
# crt_ind_1 = oind[X.flatten() == 1]
# crt_ind_0 = oind[X.flatten() == 0]

# unique, counts = np.unique(crt_ind_0, return_counts=True)
# sn = deepcopy(StrategyNames)
# sn = np.array(sn)[unique]
# select_count_crt_0 = []
# for ss in select_strategies:
#     try:
#         select_count_crt_0.append(counts[sn == ss][0])
#     except:
#         select_count_crt_0.append(0)
# select_count_crt_0 = np.array(select_count_crt_0)
# select_count_crt_0[select_count_crt_0 == 0] = np.sum(counts) - sum(select_count_crt_0)
# select_count_crt_0 = select_count_crt_0 / np.sum(select_count_crt_0)
# ind = np.arange(len(select_strategies))
# width = 0.2
# plt.bar(ind, select_count_crt_0, width, label = "CRT = 0", color = 'r')

# # unique, counts = np.unique(crt_ind_1, return_counts=True)
# # sn = deepcopy(StrategyNames)
# # sn = np.array(sn)[unique]
# # select_count_crt_1 = []
# # for ss in select_strategies:
# #     try:
# #         select_count_crt_1.append(counts[sn == ss][0])
# #     except:
# #         select_count_crt_1.append(0)
# # select_count_crt_1 = np.array(select_count_crt_1)
# # select_count_crt_1[select_count_crt_1 == 0] = np.sum(counts) - sum(select_count_crt_1)
# # select_count_crt_1 = select_count_crt_1 / np.sum(select_count_crt_1)
# # plt.bar(ind + width, select_count_crt_1, width, label = "CRT = 1")

# # unique, counts = np.unique(crt_ind_2, return_counts=True)
# # sn = deepcopy(StrategyNames)
# # sn = np.array(sn)[unique]
# # select_count_crt_2 = []
# # for ss in select_strategies:
# #     try:
# #         select_count_crt_2.append(counts[sn == ss][0])
# #     except:
# #         select_count_crt_2.append(0)
# # select_count_crt_2 = np.array(select_count_crt_2)
# # select_count_crt_2[select_count_crt_2 == 0] = np.sum(counts) - sum(select_count_crt_2)
# # select_count_crt_2 = select_count_crt_2 / np.sum(select_count_crt_2)
# # ind = np.arange(len(select_strategies))
# # plt.bar(ind + 2 * width, select_count_crt_2, width, label = "CRT = 2")


# sn = deepcopy(StrategyNames)
# unique, counts = np.unique(crt_ind_3, return_counts=True)
# sn = np.array(sn)[unique]
# # counts, sn  = zip(*sorted(zip(counts, sn), reverse=True))
# select_count_crt_3 = []
# for ss in select_strategies:
#     try:
#         select_count_crt_3.append(counts[sn == ss][0])
#     except:
#         select_count_crt_3.append(0)
# select_count_crt_3 = np.array(select_count_crt_3)
# select_count_crt_3[select_count_crt_3 == 0] = np.sum(counts) - sum(select_count_crt_3)
# select_count_crt_3 = select_count_crt_3 / np.sum(select_count_crt_3)
# plt.bar(ind + width, select_count_crt_3, width, label = "CRT = 3", color = 'g')
# plt.xticks(ind + width / 2, select_strategies, rotation=90)
# plt.legend()
# plt.show()


# # Now CRT + Carit _____________________________________________________________________________________
# fg = ['CRT', 'carit_total_correct']
# X = data[fg].to_numpy()
# X = X[1:]


# # delete rows with nan elements
# ar_nan = np.where( ~np.isfinite(X))
# rows_to_be_deleted = []
# for d0, d1 in zip(ar_nan[0], ar_nan[1]):
#     rows_to_be_deleted.append(d0)
# X = np.delete(X, rows_to_be_deleted, 0)
# oind= np.delete(oind, rows_to_be_deleted, 0)

# crt_h_carit_h = oind[(X[:, 0] == 3) * (X[:, 1] > np.quantile(X[:, 1], 0.8))]
# crt_l_carit_h = oind[(X[:, 0] == 0) * (X[:, 1] > np.quantile(X[:, 1], 0.8))]
# crt_h_carit_l = oind[(X[:, 0] == 3) * (X[:, 1] < np.quantile(X[:, 1], 0.2))]
# crt_l_carit_l = oind[(X[:, 0] == 0) * (X[:, 1] < np.quantile(X[:, 1], 0.2))]

# unique, counts = np.unique(crt_h_carit_h, return_counts=True)
# sn = deepcopy(StrategyNames)
# sn = np.array(sn)[unique]
# select_count_crt_h_carit_h = []
# for ss in select_strategies:
#     try:
#         select_count_crt_h_carit_h.append(counts[sn == ss][0])
#     except:
#         select_count_crt_h_carit_h.append(0)
# select_count_crt_h_carit_h = np.array(select_count_crt_h_carit_h)
# select_count_crt_h_carit_h[select_count_crt_h_carit_h == 0] = np.sum(counts) - sum(select_count_crt_h_carit_h)
# select_count_crt_h_carit_h = select_count_crt_h_carit_h / np.sum(select_count_crt_h_carit_h)
# ind = np.arange(len(select_strategies))
# width = 0.1
# plt.bar(ind, select_count_crt_h_carit_h, width, label = "CRT = 3, high carit")

# unique, counts = np.unique(crt_h_carit_l, return_counts=True)
# sn = deepcopy(StrategyNames)
# sn = np.array(sn)[unique]
# select_count_crt_h_carit_l = []
# for ss in select_strategies:
#     try:
#         select_count_crt_h_carit_l.append(counts[sn == ss][0])
#     except:
#         select_count_crt_h_carit_l.append(0)
# select_count_crt_h_carit_l = np.array(select_count_crt_h_carit_l)
# select_count_crt_h_carit_l[select_count_crt_h_carit_l == 0] = np.sum(counts) - sum(select_count_crt_h_carit_l)
# select_count_crt_h_carit_l = select_count_crt_h_carit_l / np.sum(select_count_crt_h_carit_l)
# plt.bar(ind + width, select_count_crt_h_carit_l, width, label = "CRT = 3, low carit")

# unique, counts = np.unique(crt_l_carit_l, return_counts=True)
# sn = deepcopy(StrategyNames)
# sn = np.array(sn)[unique]
# select_count_crt_l_carit_l = []
# for ss in select_strategies:
#     try:
#         select_count_crt_l_carit_l.append(counts[sn == ss][0])
#     except:
#         select_count_crt_l_carit_l.append(0)
# select_count_crt_l_carit_l = np.array(select_count_crt_l_carit_l)
# select_count_crt_l_carit_l[select_count_crt_l_carit_l == 0] = np.sum(counts) - sum(select_count_crt_l_carit_l)
# select_count_crt_l_carit_l = select_count_crt_l_carit_l / np.sum(select_count_crt_l_carit_l)
# plt.bar(ind + 2 * width, select_count_crt_l_carit_l, width, label = "CRT = 0, low carit")

# unique, counts = np.unique(crt_l_carit_h, return_counts=True)
# sn = deepcopy(StrategyNames)
# sn = np.array(sn)[unique]
# select_count_crt_l_carit_h = []
# for ss in select_strategies:
#     try:
#         select_count_crt_l_carit_h.append(counts[sn == ss][0])
#     except:
#         select_count_crt_l_carit_h.append(0)
# select_count_crt_l_carit_h = np.array(select_count_crt_l_carit_h)
# select_count_crt_l_carit_h[select_count_crt_l_carit_h == 0] = np.sum(counts) - sum(select_count_crt_l_carit_h)
# select_count_crt_l_carit_h = select_count_crt_l_carit_h / np.sum(select_count_crt_l_carit_h)
# plt.bar(ind + 3 * width, select_count_crt_l_carit_h, width, label = "CRT = 0, high carit")

# plt.xticks(ind + 3 * width / 2, select_strategies, rotation=90)
# plt.legend()
# plt.show()

# # Now Just Carit _____________________________________________________________________________________
# fg = ['carit_total_correct']
# X = data[fg].to_numpy()
# X = X[1:]


# # delete rows with nan elements
# ar_nan = np.where( ~np.isfinite(X))
# rows_to_be_deleted = []
# for d0, d1 in zip(ar_nan[0], ar_nan[1]):
#     rows_to_be_deleted.append(d0)
# X = np.delete(X, rows_to_be_deleted, 0)
# oind= np.delete(oind, rows_to_be_deleted, 0)

# carit_h = oind[(X[:, 0] > np.quantile(X[:, 0], 0.8))]
# carit_l = oind[(X[:, 0] < np.quantile(X[:, 0], 0.2))]

# unique, counts = np.unique(carit_h, return_counts=True)
# sn = deepcopy(StrategyNames)
# sn = np.array(sn)[unique]
# select_carit_h = []
# for ss in select_strategies:
#     try:
#         select_carit_h.append(counts[sn == ss][0])
#     except:
#         select_carit_h.append(0)
# select_carit_h = np.array(select_carit_h)
# select_carit_h[select_carit_h == 0] = np.sum(counts) - sum(select_carit_h)
# select_carit_h = select_carit_h / np.sum(select_carit_h)
# ind = np.arange(len(select_strategies))
# width = 0.2
# plt.bar(ind, select_carit_h, width, label = "High carit", color = 'r')

# unique, counts = np.unique(carit_l, return_counts=True)
# sn = deepcopy(StrategyNames)
# sn = np.array(sn)[unique]
# select_carit_l = []
# for ss in select_strategies:
#     try:
#         select_carit_l.append(counts[sn == ss][0])
#     except:
#         select_carit_l.append(0)
# select_carit_l = np.array(select_carit_l)
# select_carit_l[select_carit_l == 0] = np.sum(counts) - sum(select_carit_l)
# select_carit_l = select_carit_l / np.sum(select_carit_l)
# plt.bar(ind + width, select_carit_l, width, label = "Low carit", color = 'g')

# plt.xticks(ind + width / 2, select_strategies, rotation=90)
# plt.legend()
# plt.show()

# # Now gender + Carit _____________________________________________________________________________________
# fg = ['q_gender', 'carit_total_correct']
# X = data[fg].to_numpy()
# X = X[1:]


# # delete rows with nan elements
# ar_nan = np.where( ~np.isfinite(X))
# rows_to_be_deleted = []
# for d0, d1 in zip(ar_nan[0], ar_nan[1]):
#     rows_to_be_deleted.append(d0)
# X = np.delete(X, rows_to_be_deleted, 0)
# oind= np.delete(oind, rows_to_be_deleted, 0)

# f_carit_h = oind[(X[:, 0] == 2) * (X[:, 1] > np.quantile(X[:, 1], 0.8))]
# m_carit_h = oind[(X[:, 0] == 1) * (X[:, 1] > np.quantile(X[:, 1], 0.8))]
# f_carit_l = oind[(X[:, 0] == 2) * (X[:, 1] < np.quantile(X[:, 1], 0.2))]
# m_carit_l = oind[(X[:, 0] == 1) * (X[:, 1] < np.quantile(X[:, 1], 0.2))]

# unique, counts = np.unique(f_carit_h, return_counts=True)
# sn = deepcopy(StrategyNames)
# sn = np.array(sn)[unique]
# select_count_f_carit_h = []
# for ss in select_strategies:
#     try:
#         select_count_f_carit_h.append(counts[sn == ss][0])
#     except:
#         select_count_f_carit_h.append(0)
# select_count_f_carit_h = np.array(select_count_f_carit_h)
# select_count_f_carit_h[select_count_f_carit_h == 0] = np.sum(counts) - sum(select_count_f_carit_h)
# select_count_f_carit_h = select_count_f_carit_h / np.sum(select_count_f_carit_h)
# ind = np.arange(len(select_strategies))
# width = 0.1
# plt.bar(ind, select_count_f_carit_h, width, label = "Female, high carit")

# unique, counts = np.unique(f_carit_l, return_counts=True)
# sn = deepcopy(StrategyNames)
# sn = np.array(sn)[unique]
# select_count_f_carit_l = []
# for ss in select_strategies:
#     try:
#         select_count_f_carit_l.append(counts[sn == ss][0])
#     except:
#         select_count_f_carit_l.append(0)
# select_count_f_carit_l = np.array(select_count_f_carit_l)
# select_count_f_carit_l[select_count_f_carit_l == 0] = np.sum(counts) - sum(select_count_f_carit_l)
# select_count_f_carit_l = select_count_f_carit_l / np.sum(select_count_f_carit_l)
# plt.bar(ind + width, select_count_f_carit_l, width, label = "Female, low carit")

# unique, counts = np.unique(m_carit_h, return_counts=True)
# sn = deepcopy(StrategyNames)
# sn = np.array(sn)[unique]
# select_count_m_carit_h = []
# for ss in select_strategies:
#     try:
#         select_count_m_carit_h.append(counts[sn == ss][0])
#     except:
#         select_count_m_carit_h.append(0)
# select_count_m_carit_h = np.array(select_count_m_carit_h)
# select_count_m_carit_h[select_count_m_carit_h == 0] = np.sum(counts) - sum(select_count_m_carit_h)
# select_count_m_carit_h = select_count_m_carit_h / np.sum(select_count_m_carit_h)
# plt.bar(ind + 3 * width, select_count_m_carit_h, width, label = "Male, high carit")

# unique, counts = np.unique(m_carit_l, return_counts=True)
# sn = deepcopy(StrategyNames)
# sn = np.array(sn)[unique]
# select_count_m_carit_l = []
# for ss in select_strategies:
#     try:
#         select_count_m_carit_l.append(counts[sn == ss][0])
#     except:
#         select_count_m_carit_l.append(0)
# select_count_m_carit_l = np.array(select_count_m_carit_l)
# select_count_m_carit_l[select_count_m_carit_l == 0] = np.sum(counts) - sum(select_count_m_carit_l)
# select_count_m_carit_l = select_count_m_carit_l / np.sum(select_count_m_carit_l)
# plt.bar(ind + 2 * width, select_count_m_carit_l, width, label = "Male, low carit")


# plt.xticks(ind + 3 * width / 2, select_strategies, rotation=90)
# plt.legend()
# plt.show()

# # Now Age + Carit _____________________________________________________________________________________
# fg = ['q_age', 'carit_total_correct']
# X = data[fg].to_numpy()
# X = X[1:]


# # delete rows with nan elements
# ar_nan = np.where( ~np.isfinite(X))
# rows_to_be_deleted = []
# for d0, d1 in zip(ar_nan[0], ar_nan[1]):
#     rows_to_be_deleted.append(d0)
# X = np.delete(X, rows_to_be_deleted, 0)
# oind= np.delete(oind, rows_to_be_deleted, 0)

# age_high_carit_h = oind[(X[:, 0] > np.quantile(X[:, 0], 0.8)) * (X[:, 1] > np.quantile(X[:, 1], 0.8))]
# age_low_carit_h = oind[(X[:, 0] < np.quantile(X[:, 0], 0.2)) * (X[:, 1] > np.quantile(X[:, 1], 0.8))]
# age_high_carit_l = oind[(X[:, 0] > np.quantile(X[:, 0], 0.8)) * (X[:, 1] < np.quantile(X[:, 1], 0.2))]
# age_low_carit_l = oind[(X[:, 0] < np.quantile(X[:, 0], 0.2)) * (X[:, 1] < np.quantile(X[:, 1], 0.2))]

# unique, counts = np.unique(age_high_carit_h, return_counts=True)
# sn = deepcopy(StrategyNames)
# sn = np.array(sn)[unique]
# select_count_age_high_carit_h = []
# for ss in select_strategies:
#     try:
#         select_count_age_high_carit_h.append(counts[sn == ss][0])
#     except:
#         select_count_age_high_carit_h.append(0)
# select_count_age_high_carit_h = np.array(select_count_age_high_carit_h)
# select_count_age_high_carit_h[select_count_age_high_carit_h == 0] = np.sum(counts) - sum(select_count_age_high_carit_h)
# select_count_age_high_carit_h = select_count_age_high_carit_h / np.sum(select_count_age_high_carit_h)
# ind = np.arange(len(select_strategies))
# width = 0.1
# plt.bar(ind, select_count_age_high_carit_h, width, label = "Age > 0.8, high carit")

# unique, counts = np.unique(age_low_carit_h, return_counts=True)
# sn = deepcopy(StrategyNames)
# sn = np.array(sn)[unique]
# select_count_age_low_carit_h = []
# for ss in select_strategies:
#     try:
#         select_count_age_low_carit_h.append(counts[sn == ss][0])
#     except:
#         select_count_age_low_carit_h.append(0)
# select_count_age_low_carit_h = np.array(select_count_age_low_carit_h)
# select_count_age_low_carit_h[select_count_age_low_carit_h == 0] = np.sum(counts) - sum(select_count_age_low_carit_h)
# select_count_age_low_carit_h = select_count_age_low_carit_h / np.sum(select_count_age_low_carit_h)
# plt.bar(ind + width, select_count_age_low_carit_h, width, label = "Age < 0.2, high carit")

# unique, counts = np.unique(age_high_carit_l, return_counts=True)
# sn = deepcopy(StrategyNames)
# sn = np.array(sn)[unique]
# select_count_age_high_carit_l = []
# for ss in select_strategies:
#     try:
#         select_count_age_high_carit_l.append(counts[sn == ss][0])
#     except:
#         select_count_age_high_carit_l.append(0)
# select_count_age_high_carit_l = np.array(select_count_age_high_carit_l)
# select_count_age_high_carit_l[select_count_age_high_carit_l == 0] = np.sum(counts) - sum(select_count_age_high_carit_l)
# select_count_age_high_carit_l = select_count_age_high_carit_l / np.sum(select_count_age_high_carit_l)
# plt.bar(ind + 3 * width, select_count_age_high_carit_l, width, label = "Age > 0.8, low carit")

# unique, counts = np.unique(age_low_carit_l, return_counts=True)
# sn = deepcopy(StrategyNames)
# sn = np.array(sn)[unique]
# select_count_age_low_carit_l = []
# for ss in select_strategies:
#     try:
#         select_count_age_low_carit_l.append(counts[sn == ss][0])
#     except:
#         select_count_age_low_carit_l.append(0)
# select_count_age_low_carit_l = np.array(select_count_age_low_carit_l)
# select_count_age_low_carit_l[select_count_age_low_carit_l == 0] = np.sum(counts) - sum(select_count_age_low_carit_l)
# select_count_age_low_carit_l = select_count_age_low_carit_l / np.sum(select_count_age_low_carit_l)
# plt.bar(ind + 2 * width, select_count_age_low_carit_l, width, label = "Age < 0.2, low carit")


# plt.xticks(ind + 3 * width / 2, select_strategies, rotation=90)
# plt.legend()
# plt.show()

# Now Race + Carit _____________________________________________________________________________________
fg = ['q_race', 'carit_total_correct']
X = data[fg].to_numpy()
X = X[1:]


# delete rows with nan elements
# print(X[:, 1])
# ar_nan = np.where( ~np.isfinite(X[:, 1]))
# rows_to_be_deleted = []
# for d0, d1 in zip(ar_nan[0], ar_nan[1]):
#     rows_to_be_deleted.append(d0)
# X = np.delete(X, rows_to_be_deleted, 0)
# oind= np.delete(oind, rows_to_be_deleted, 0)

white_carit_h = oind[(X[:, 0] == '1') * (X[:, 1] > np.quantile(X[:, 1], 0.8))]
non_white_carit_h = oind[(X[:, 0] != '1') * (X[:, 1] > np.quantile(X[:, 1], 0.8))]
white_carit_l = oind[(X[:, 0] == '1') * (X[:, 1] < np.quantile(X[:, 1], 0.2))]
non_white_carit_l = oind[(X[:, 0] != '1') * (X[:, 1] < np.quantile(X[:, 1], 0.2))]

unique, counts = np.unique(white_carit_h, return_counts=True)
sn = deepcopy(StrategyNames)
sn = np.array(sn)[unique]
select_count_white_carit_h = []
for ss in select_strategies:
    try:
        select_count_white_carit_h.append(counts[sn == ss][0])
    except:
        select_count_white_carit_h.append(0)
select_count_white_carit_h = np.array(select_count_white_carit_h)
select_count_white_carit_h[select_count_white_carit_h == 0] = np.sum(counts) - sum(select_count_white_carit_h)
select_count_white_carit_h = select_count_white_carit_h / np.sum(select_count_white_carit_h)
ind = np.arange(len(select_strategies))
width = 0.1
plt.bar(ind, select_count_white_carit_h, width, label = "White, high carit")

unique, counts = np.unique(non_white_carit_h, return_counts=True)
sn = deepcopy(StrategyNames)
sn = np.array(sn)[unique]
select_count_non_white_carit_h = []
for ss in select_strategies:
    try:
        select_count_non_white_carit_h.append(counts[sn == ss][0])
    except:
        select_count_non_white_carit_h.append(0)
select_count_non_white_carit_h = np.array(select_count_non_white_carit_h)
select_count_non_white_carit_h[select_count_non_white_carit_h == 0] = np.sum(counts) - sum(select_count_non_white_carit_h)
select_count_non_white_carit_h = select_count_non_white_carit_h / np.sum(select_count_non_white_carit_h)
plt.bar(ind + width, select_count_non_white_carit_h, width, label = "Non-white, high carit")

unique, counts = np.unique(white_carit_l, return_counts=True)
sn = deepcopy(StrategyNames)
sn = np.array(sn)[unique]
select_count_white_carit_l = []
for ss in select_strategies:
    try:
        select_count_white_carit_l.append(counts[sn == ss][0])
    except:
        select_count_white_carit_l.append(0)
select_count_white_carit_l = np.array(select_count_white_carit_l)
select_count_white_carit_l[select_count_white_carit_l == 0] = np.sum(counts) - sum(select_count_white_carit_l)
select_count_white_carit_l = select_count_white_carit_l / np.sum(select_count_white_carit_l)
plt.bar(ind + 3 * width, select_count_white_carit_l, width, label = "White, low carit")

unique, counts = np.unique(non_white_carit_l, return_counts=True)
sn = deepcopy(StrategyNames)
sn = np.array(sn)[unique]
select_count_non_white_carit_l = []
for ss in select_strategies:
    try:
        select_count_non_white_carit_l.append(counts[sn == ss][0])
    except:
        select_count_non_white_carit_l.append(0)
select_count_non_white_carit_l = np.array(select_count_non_white_carit_l)
select_count_non_white_carit_l[select_count_non_white_carit_l == 0] = np.sum(counts) - sum(select_count_non_white_carit_l)
select_count_non_white_carit_l = select_count_non_white_carit_l / np.sum(select_count_non_white_carit_l)
plt.bar(ind + 2 * width, select_count_non_white_carit_l, width, label = "Non-white, low carit")


plt.xticks(ind + 3 * width / 2, select_strategies, rotation=90)
plt.legend()
plt.show()


# y =  abs(data['coop_meXotX'] - data['coop_meXotY']) + abs(data['coop_meYotX'] - data['coop_meYotY'])
# y = y.to_numpy()
# y = y[1:]
# print(y.shape)
# for ey in range(len(y)):
#     if y[ey] <= 100:
#         y[ey] = 0
#     else:
#         y[ey] = 1

# y = y[oind != 30]

# X_s = X[y==1]
# X_ns = X[y==0]
# # import pandas as pd
# # df = pd.concat([pd.DataFrame(a, columns=[f'x{i}']) for i, a in enumerate([x1, x2], 1)], axis=1)
# # df.plot.hist(stacked=True, bins=30, density=True, figsize=(10, 6), grid=True)
# # X_t = np.zeros((X.shape[0], 2))
# # X_t[:, 0] = X_s
# # X_t[:, 1] = X_ns
# bin = np.array(range(20, 50)) / 100
# print(X_s.shape, X_ns.shape)
# plt.hist([X_s[3], X_ns[3]], density=True, histtype='bar', color=["blue", "orange"])
# plt.legend({'social': "blue", 'not social': "orange"})
# plt.show()
# print("Social Mean: ", np.mean(X_s[3]))
# print("Nonsocial Mean: ", np.mean(X_ns[3]))
# print()
# print("Social Mean: ", np.mean(X_s[0]))
# print("Nonsocial Mean: ", np.mean(X_ns[0]))
# print()
# print("Social Mean: ", np.mean(X_s[1]))
# print("Nonsocial Mean: ", np.mean(X_ns[1]))
# print()
# print("Social Mean: ", np.mean(X_s[2]))
# print("Nonsocial Mean: ", np.mean(X_ns[2]))
# # plt.hist(X_s[0])
# # plt.show()

# # plt.hist(X_ns[0])
# # plt.show()