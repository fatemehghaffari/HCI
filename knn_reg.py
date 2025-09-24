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
data = pd.read_csv("HCL_ICS_X.csv")
strategies = data[['coop2', 'coop_meXotX','coop_meXotY','coop_meYotX','coop_meYotY']]
strategies1 = strategies.to_numpy()
strategies = np.repeat(strategies1[:, :, np.newaxis], 31, axis = 2)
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
# strategy_clusters = np.concatenate((coop, titfortat, randomsw))
# StrategyNames = ['coop', 'titfortat', 'randomsw']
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
sub = strategies - strategy_clusters.T
dist = np.linalg.norm(sub, axis = 1)
ind = np.argmin(dist, axis = 1)
ind = ind[1:]
oind = deepcopy(ind)
# print(ind.shape)
unique, counts = np.unique(ind, return_counts=True)
counts, StrategyNames  = zip(*sorted(zip(counts, StrategyNames), reverse=True))
# plt.bar(StrategyNames,counts)
# plt.show()
# print(strategies1[ind == 30])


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
FitGroup = [['carit_total_correct','carit_go_correct','carit_nogo_correct'\
           ,'carit_mean_rt_go', 'nfc', 'CRT'], ['ddt_log_k', 'q_cash_choice', 'risk'], \
            ['trust', 'bel2'], ['WVS106_1', 'WVS108_1'], ['ddt_log_k', 'carit_total_correct','carit_go_correct','carit_nogo_correct' \
            ,'carit_mean_rt_go','q_gender','q_age','q_demrep'\
            ,'q_cash_choice','nfc','risk','trust','Edu','Income','WVS106_1','WVS108_1',\
            'WVS176_1','WVS250_1','bel2','bel2_5','urbanrural',\
            'urchild','q_income','q_maternal','q_household','q_neuro','q_anxious',\
            'q_exercise','q_sleep_1','q_screen_1','CRT','bmi']]
fg = ['carit_total_correct','carit_go_correct','carit_nogo_correct'\
           ,'carit_mean_rt_go', 'nfc', 'CRT']
# FitGroup = [['ddt_log_k', 'q_cash_choice', 'risk', 'trust', 'bel2', 'WVS106_1', 'WVS108_1']]
svm_ac_l = []
dect_ac_l = []
rf_ac_l = []
knn_ac_l = []

svm_pr_l = []
dect_pr_l = []
rf_pr_l = []
knn_pr_l = []

svm_rc_l = []
dect_rc_l = []
rf_rc_l = []
knn_rc_l = []
ks = [1, 3, 5, 7, 9, 11, 13, 15, 17, 21, 50, 100]
for k in ks:
    X = data[fg].to_numpy()
    X = X[1:]
    print(X.shape)
    X = X[(ind != 30)]
    new_ind = ind[ind != 30]
    y = np.ones(new_ind.shape)
    for ei in range(len(new_ind)):
        if new_ind[ei] == 0 or new_ind[ei] == 1 or new_ind[ei] == 31:
            y[ei] = 0
    print(X.shape, y.shape)
    ar_nan = np.where( ~np.isfinite(X))
    # print (ar_nan)
    for d0, d1 in zip(ar_nan[0], ar_nan[1]):
        X[d0,d1] = 0
    X = X/np.amax(X, axis = 0)
    X = normalize(X, norm='l2')
    # mdl = svm.SVC().fit(X[:500, :], y[:500])
    # y_pred = mdl.predict(X[500:, :])
    # confmat = confusion_matrix(y[500:], y_pred)
    # ac = accuracy_score(y[500:], y_pred, normalize = True)
    # print("SVM 1: ")
    # print("     Accuracy: ", ac)
    # print("     Precision: ", confmat[1, 1] / (confmat[1, 1] + confmat[1, 0]))
    # print("     Recall: ", confmat[1, 1] / (confmat[1, 1] + confmat[0, 1]))
    # print("     Confusion Matrix: ")
    # print(confmat)
    # # plt.hist(y_pred)
    # # plt.hist(y[700:])
    # # plt.show()

    y =  abs(data['coop_meXotX'] - data['coop_meXotY']) + abs(data['coop_meYotX'] - data['coop_meYotY'])
    y = y.to_numpy()
    y = y[1:]
    print(y.shape)
    # for ey in range(len(y)):
    #     if y[ey] <= 100:
    #         y[ey] = 0
    #     else:
    #         y[ey] = 1

    # y =  data['coop_meXotX'] + data['coop_meXotY'] + data['coop_meYotX'] + data['coop_meYotY'] 
    # y = y.to_numpy()
    # y = y[1:]
    # print(y.shape)
    # for ey in range(len(y)):
    #     if y[ey] <= 200:
    #         y[ey] = 0
    #     else:
    #         y[ey] = 1

    # y =  data['carit_total_correct'] 
    # y = y.to_numpy()
    # y = y[1:]
    # print(y.shape)
    # for ey in range(len(y)):
    #     if y[ey] <= 0.8:
    #         y[ey] = 0
    #     else:
    #         y[ey] = 1

    y = y[oind != 30]

    ar_nan = np.where( ~np.isfinite(y))
    # print (ar_nan)
    for d in ar_nan:
        y[d] = 0
    y = y/np.amax(y, axis = 0)
    # y = normalize(y, norm='l2')
    neigh = KNeighborsRegressor(n_neighbors=k)
    neigh.fit(X[:500, :], y[:500])
    y_pred = neigh.predict(X[500:, :])
    fig, ax = plt.subplots()
    ax.scatter(y_pred, y[500:], edgecolors=(0, 0, 1))
    ax.plot([y[500:].min(), y[500:].max()], [y[500:].min(), y[500:].max()], 'r--', lw=3)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    plt.show()