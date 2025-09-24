import pandas as pd
import matplotlib.pyplot as plt
data = pd.read_csv("HCL_ICS_X.csv")

from sklearn import svm
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.cluster import KMeans
from random import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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
# print(ind.shape)
unique, counts = np.unique(ind, return_counts=True)
counts, StrategyNames  = zip(*sorted(zip(counts, StrategyNames), reverse=True))
# plt.bar(StrategyNames,counts)
# plt.show()
# print(strategies1[ind == 30])
y = ind
X = data[['ddt_log_k', 'carit_total_correct','carit_go_correct','carit_nogo_correct' \
    ,'carit_mean_rt_go','q_gender','q_age','q_demrep'\
        ,'q_cash_choice','nfc','risk','trust','Edu','Income','WVS106_1','WVS108_1',\
            'WVS176_1','WVS250_1','bel2','bel2_5','urbanrural',\
                'urchild','q_income','q_maternal','q_household','q_neuro','q_anxious',\
                'q_exercise','q_sleep_1','q_screen_1','CRT','bmi']].to_numpy()


# X = data[['q_gender','q_age','q_demrep'\
#         ,'q_cash_choice']].to_numpy() # best one yet

# X = data[['q_gender','q_age','q_demrep'\
#         ,'q_cash_choice', 'risk']].to_numpy()

X = X[ind != 30]
y = ind[ind != 30]
print(X.shape, y.shape)
ar_nan = np.where( np.isnan(X))
# print (ar_nan)
for d0, d1 in zip(ar_nan[0], ar_nan[1]):
    X[d0,d1] = 0

kmeans = KMeans(n_clusters=3, random_state=0).fit(X)
pred = kmeans.labels_
c0 = ind[list(np.where(pred == 0)[0])]
c1 = ind[list(np.where(pred == 1)[0])]
c2 = ind[list(np.where(pred == 2)[0])]
unique, counts = np.unique(c0, return_counts=True)
print(dict(zip(unique, counts)))
unique, counts = np.unique(c1, return_counts=True)
print(dict(zip(unique, counts)))
unique, counts = np.unique(c2, return_counts=True)
print(dict(zip(unique, counts)))
# plt.hist(c0.shape)
# plt.show()
# plt.hist(c1.shape)
# plt.show()
# plt.hist(c2.shape)
# plt.show()