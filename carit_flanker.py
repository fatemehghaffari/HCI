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
from sklearn.linear_model import LinearRegression
import seaborn as sns
from statsmodels.distributions.empirical_distribution import ECDF
from scipy import stats

plt.rcParams.update({'font.size': 20})


def quartile_labels(arr):
    # Calculate the quartile cutoffs
    q1, q2, q3 = np.percentile(arr, [25, 50, 75])

    # Initialize output array
    output = np.zeros_like(arr, dtype=int)

    # Assign quartile labels: 1, 2, 3, or 4 based on value position
    output[arr <= q1] = 1                # 1st quartile
    output[(arr > q1) & (arr <= q2)] = 2 # 2nd quartile
    output[(arr > q2) & (arr <= q3)] = 3 # 3rd quartile
    output[arr > q3] = 4                 # 4th quartile

    return output

def percentile_labels(arr):
    # Calculate the 50th percentile (median)
    median = np.percentile(arr, 50)

    # Initialize output array
    output = np.zeros_like(arr, dtype=int)

    # Assign percentile labels: 1 for lower half, 2 for upper half
    output[arr <= median] = 1  # Elements in the lower half
    output[arr > median] = 2   # Elements in the upper half

    return output   

# load data
data = pd.read_csv("HCL_ICS.csv")
print(len(data))
data = data[(data['pass1'] == 1) * (data['pass2'] == 1) * (data['pass_prob'] == 1)]

strategies = data[['coop2', 'coop_mexotx','coop_mexoty','coop_meyotx','coop_meyoty']]
strategies1 = strategies.to_numpy()

# C
coop_total = np.sum(strategies1, axis = 1)
coop_oneshot = data[['coop1']].to_numpy().flatten()


# R
r =  abs(data['coop_mexotx'] - data['coop_mexoty']) + abs(data['coop_meyotx'] - data['coop_meyoty'])
r = r.to_numpy()
p0 = data['coop2'].to_numpy()
p11 = data['coop_mexotx'].to_numpy()
p10 = data['coop_mexoty'].to_numpy()
p01 = data['coop_meyotx'].to_numpy()
p00 = data['coop_meyoty'].to_numpy()

print("p0 mean:", p0[p0 == p0].mean())
print("p00 mean:", p00[p00 == p00].mean())
print("p01 mean:", p0[p01 == p01].mean())
print("p10 mean:", p0[p10 == p10].mean())
print("p11 mean:", p0[p11 == p11].mean())
print("coop_total mean:", coop_total[coop_total == coop_total].mean())
print("coop_oneshot mean:", coop_oneshot[coop_oneshot == coop_oneshot].mean())
print("r mean:", r[r == r].mean())
print()
print()
fig, ax = plt.subplots()
fig, ax = plt.subplots()
bp1 = ax.boxplot([p0[p0==p0]/100, p11[p11 == p11]/100, p10[p10 == p10]/100, p01[p01 == p01]/100, p00[p00 == p00]/100,
                  coop_oneshot[coop_oneshot == coop_oneshot]/100, coop_total[coop_total == coop_total]/500, r[r == r]/200],
                  notch=True, widths=0.25, labels=['P1', 'P11', 'P10', 'P01', 'P00', "C0", 'C', 'R'], 
                 patch_artist=True, boxprops=dict(facecolor="C0"))
plt.savefig('box_detail/pass_totall.png', bbox_inches='tight', dpi = 300)

# d_race
d_race = data['q_race'].to_numpy()
d_race[d_race == '1'] = np.float64(1)
d_race[d_race != np.float64(1)] = np.float64(2)

# d
d_gender = data['q_gender'].to_numpy()
d_crt = data['crt'].to_numpy()
d_age = data['q_age'].to_numpy()
d_trust = data['trust'].to_numpy()
d_risk = data['risk'].to_numpy()
d_caritt = data['carit_correct'].to_numpy()
d_caritt[d_caritt == d_caritt] = d_caritt[d_caritt == d_caritt] / np.max(d_caritt[d_caritt == d_caritt])
d_caritrt = data['carit_rt'].to_numpy()
d_caritrt[d_caritrt == d_caritrt] = d_caritrt[d_caritrt == d_caritrt] / np.max(d_caritrt[d_caritrt == d_caritrt])
d_flankert = data['flanker_correct'].to_numpy()
d_flankert[d_flankert == d_flankert] = d_flankert[d_flankert == d_flankert] / np.max(d_flankert[d_flankert == d_flankert])
d_flankerrt = data['flanker_rt'].to_numpy()
d_flankerrt[d_flankerrt == d_flankerrt] = d_flankerrt[d_flankerrt == d_flankerrt] / np.max(d_flankerrt[d_flankerrt == d_flankerrt])
d_study = data['study'].to_numpy()
d_ict = np.zeros(d_study.shape)
d_ict[d_study == np.repeat("Flanker", d_study.shape)] = d_flankert[d_study == np.repeat("Flanker", d_study.shape)]
d_ict[d_study == np.repeat("CARIT", d_study.shape)] = d_caritt[d_study == np.repeat("CARIT", d_study.shape)]
d_icrt = np.zeros(d_study.shape)
d_icrt[d_study == np.repeat("Flanker", d_study.shape)] = d_flankerrt[d_study == np.repeat("Flanker", d_study.shape)]
d_icrt[d_study == np.repeat("CARIT", d_study.shape)] = d_caritrt[d_study == np.repeat("CARIT", d_study.shape)]
d_crt_age = d_crt[(d_crt == d_crt) * (d_age == d_age)]
d_crt_race = d_crt[(d_crt == d_crt) * (d_race == d_race)]
d_race_crt = d_race[(d_crt == d_crt) * (d_race == d_race)]
d_age_crt = d_age[(d_crt == d_crt) * (d_age == d_age)]
d_age_gender = d_age[(d_gender == d_gender) * (d_age == d_age)]
d_gender_age = d_gender[(d_gender == d_gender) * (d_age == d_age)]
d_crt_trust = d_crt[(d_crt == d_crt) * (d_trust == d_trust)]
d_crt_risk = d_crt[(d_crt == d_crt) * (d_risk == d_risk)]
d_crt_ict = d_crt[(d_crt == d_crt) * (d_ict == d_ict)]
d_crt_icrt = d_crt[(d_crt == d_crt) * (d_icrt == d_icrt)]
d_ict_crt = d_ict[(d_crt == d_crt) * (d_ict == d_ict)]
d_icrt_crt = d_icrt[(d_crt == d_crt) * (d_icrt == d_icrt)]
d_trust_crt = d_trust[(d_crt == d_crt) * (d_trust == d_trust)]
d_risk_crt = d_risk[(d_crt == d_crt) * (d_risk == d_risk)]
d_gender_ict = d_gender[(d_gender == d_gender) * (d_ict == d_ict)]
d_gender_icrt = d_gender[(d_gender == d_gender) * (d_icrt == d_icrt)]
d_ict_gender = d_ict[(d_gender == d_gender) * (d_ict == d_ict)]
d_icrt_gender = d_icrt[(d_gender == d_gender) * (d_icrt == d_icrt)]
d_ict_race = d_ict[(d_ict == d_ict) * (d_race == d_race)]
d_race_ict = d_race[(d_ict == d_ict) * (d_race == d_race)]
d_icrt_race = d_icrt[(d_icrt == d_icrt) * (d_race == d_race)]
d_race_icrt = d_race[(d_icrt == d_icrt) * (d_race == d_race)]
d_age_ict = d_age[(d_age == d_age) * (d_ict == d_ict)]
d_age_icrt = d_age[(d_age == d_age) * (d_icrt == d_icrt)]
d_ict_age = d_ict[(d_age == d_age) * (d_ict == d_ict)]
d_icrt_age = d_icrt[(d_age == d_age) * (d_icrt == d_icrt)]
d_trust_ict = d_trust[(d_trust == d_trust) * (d_ict == d_ict)]
d_trust_icrt = d_trust[(d_trust == d_trust) * (d_icrt == d_icrt)]
d_ict_trust = d_ict[(d_trust == d_trust) * (d_ict == d_ict)]
d_icrt_trust = d_icrt[(d_trust == d_trust) * (d_icrt == d_icrt)]
d_risk_ict = d_risk[(d_risk == d_risk) * (d_ict == d_ict)]
d_risk_icrt = d_risk[(d_risk == d_risk) * (d_icrt == d_icrt)]
d_ict_risk = d_ict[(d_risk == d_risk) * (d_ict == d_ict)]
d_icrt_risk = d_icrt[(d_risk == d_risk) * (d_icrt == d_icrt)]
d_icrt_ict = d_icrt[(d_icrt == d_icrt) * (d_ict == d_ict)]
d_ict_icrt = d_ict[(d_icrt == d_icrt) * (d_ict == d_ict)]


############################### Regression Score 
# X = np.column_stack([d_ict])
# x_mask = ~np.isnan(X).any(axis=1)
# # X = np.nan_to_num(X, nan=0)
# y = p0
# y_mask = ~np.isnan(y)
# mask = x_mask & y_mask
# X1 = X[mask]
# y = y[mask]
# # y = quartile_labels(y)
# y = percentile_labels(y)
# # y = np.nan_to_num(y, nan=0)
# reg = LinearRegression().fit(X1, y)
# print(reg.score(X1, y))

# y = p00
# y_mask = ~np.isnan(y)
# mask = x_mask & y_mask
# X1 = X[mask]
# y = y[mask]
# # y = quartile_labels(y)
# y = percentile_labels(y)
# # y = np.nan_to_num(y, nan=0)
# reg = LinearRegression().fit(X1, y)
# print(reg.score(X1, y))

# y = p01
# y_mask = ~np.isnan(y)
# mask = x_mask & y_mask
# X1 = X[mask]
# y = y[mask]
# # y = quartile_labels(y)
# y = percentile_labels(y)
# # y = np.nan_to_num(y, nan=0)
# reg = LinearRegression().fit(X1, y)
# print(reg.score(X1, y))

# y = p10
# y_mask = ~np.isnan(y)
# mask = x_mask & y_mask
# X1 = X[mask]
# y = y[mask]
# # y = quartile_labels(y)
# y = percentile_labels(y)
# # y = np.nan_to_num(y, nan=0)
# reg = LinearRegression().fit(X1, y)
# print(reg.score(X1, y))

# y = p11
# y_mask = ~np.isnan(y)
# mask = x_mask & y_mask
# X1 = X[mask]
# y = y[mask]
# # y = quartile_labels(y)
# y = percentile_labels(y)
# # y = np.nan_to_num(y, nan=0)
# reg = LinearRegression().fit(X1, y)
# print(reg.score(X1, y))

# y = r
# y_mask = ~np.isnan(y)
# mask = x_mask & y_mask
# X1 = X[mask]
# y = y[mask]
# # y = quartile_labels(y)
# y = percentile_labels(y)
# # y = np.nan_to_num(y, nan=0)
# reg = LinearRegression().fit(X1, y)
# print(reg.score(X1, y))

# y = coop_oneshot
# y_mask = ~np.isnan(y)
# mask = x_mask & y_mask
# X1 = X[mask]
# y = y[mask]
# # y = quartile_labels(y)
# y = percentile_labels(y)
# # y = np.nan_to_num(y, nan=0)
# reg = LinearRegression().fit(X1, y)
# print(reg.score(X1, y))

# y = coop_total
# y_mask = ~np.isnan(y)
# mask = x_mask & y_mask
# X1 = X[mask]
# y = y[mask]
# # y = quartile_labels(y)
# y = percentile_labels(y)
# # y = np.nan_to_num(y, nan=0)
# reg = LinearRegression().fit(X1, y)
# print(reg.score(X1, y))


# # Gender: Male = 1, Female = 2
# g = d_gender[(coop_oneshot == coop_oneshot) * (d_gender == d_gender)]
# c =  coop_oneshot[(coop_oneshot == coop_oneshot) * (d_gender == d_gender)]
# # print(g.shape, c.shape, c[(g==g) * (c==c)].shape, g[(g==g) * (c==c)].shape)
# p0_gender = p0[d_gender == d_gender]
# p11_gender = p11[d_gender == d_gender]
# p10_gender = p10[d_gender == d_gender]
# p01_gender = p01[d_gender == d_gender]
# p00_gender = p00[d_gender == d_gender]
# coop_oneshot_gender = coop_oneshot[d_gender == d_gender]
# coop_total_gender = coop_total[d_gender == d_gender]
# r_gender = r[d_gender == d_gender]
# d_gender_solo = d_gender[d_gender == d_gender]


# p0_gender_1 = p0_gender[d_gender_solo == 1]
# p0_gender_2 = p0_gender[d_gender_solo == 2]
# n1 = len(p0_gender_1)
# u1 = np.mean(p0_gender_1)
# n2 = len(p0_gender_2)
# u2 = np.mean(p0_gender_2)
# s1, s2 = np.var(p0_gender_1, ddof=1), np.var(p0_gender_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("gender d p0:", d)

# p11_gender_1 = p11_gender[d_gender_solo == 1]
# p11_gender_2 = p11_gender[d_gender_solo == 2]
# n1 = len(p11_gender_1)
# u1 = np.mean(p11_gender_1)
# n2 = len(p11_gender_2)
# u2 = np.mean(p11_gender_2)
# s1, s2 = np.var(p11_gender_1, ddof=1), np.var(p11_gender_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("gender d p11:", d)

# p10_gender_1 = p10_gender[d_gender_solo == 1]
# p10_gender_2 = p10_gender[d_gender_solo == 2]
# n1 = len(p10_gender_1)
# u1 = np.mean(p10_gender_1)
# n2 = len(p10_gender_2)
# u2 = np.mean(p10_gender_2)
# s1, s2 = np.var(p10_gender_1, ddof=1), np.var(p10_gender_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("gender d p10:", d)

# p01_gender_1 = p01_gender[d_gender_solo == 1]
# p01_gender_2 = p01_gender[d_gender_solo == 2]
# n1 = len(p01_gender_1)
# u1 = np.mean(p01_gender_1)
# n2 = len(p01_gender_2)
# u2 = np.mean(p01_gender_2)
# s1, s2 = np.var(p01_gender_1, ddof=1), np.var(p01_gender_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("gender d p01:", d)

# p00_gender_1 = p00_gender[d_gender_solo == 1]
# p00_gender_2 = p00_gender[d_gender_solo == 2]
# n1 = len(p00_gender_1)
# u1 = np.mean(p00_gender_1)
# n2 = len(p00_gender_2)
# u2 = np.mean(p00_gender_2)
# s1, s2 = np.var(p00_gender_1, ddof=1), np.var(p00_gender_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("gender d p00:", d)

# c0_gender_1 = coop_oneshot_gender[d_gender_solo >= np.percentile(d_gender_solo, 75)]
# c0_gender_2 = coop_oneshot_gender[d_gender_solo <= np.percentile(d_gender_solo, 25)]
# n1 = len(c0_gender_1)
# u1 = np.mean(c0_gender_1)
# n2 = len(c0_gender_2)
# u2 = np.mean(c0_gender_2)
# s1, s2 = np.var(c0_gender_1, ddof=1), np.var(c0_gender_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("gender d c0:", d)

# c_gender_1 = coop_total_gender[d_gender_solo >= np.percentile(d_gender_solo, 75)]
# c_gender_2 = coop_total_gender[d_gender_solo <= np.percentile(d_gender_solo, 25)]
# n1 = len(c_gender_1)
# u1 = np.mean(c_gender_1)
# n2 = len(c_gender_2)
# u2 = np.mean(c_gender_2)
# s1, s2 = np.var(c_gender_1, ddof=1), np.var(c_gender_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("gender d c:", d)

# r_gender_1 = r_gender[d_gender_solo >= np.percentile(d_gender_solo, 75)]
# r_gender_2 = r_gender[d_gender_solo <= np.percentile(d_gender_solo, 25)]
# n1 = len(r_gender_1)
# u1 = np.mean(r_gender_1)
# n2 = len(r_gender_2)
# u2 = np.mean(r_gender_2)
# s1, s2 = np.var(r_gender_1, ddof=1), np.var(r_gender_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("gender d r:", d)

# ttest_gender = stats.ttest_ind(c, g, equal_var=False)
# print("gender p0: ", ttest_gender)

# ttest_gender = stats.ttest_ind(c, g, equal_var=False)
# print("gender p11: ", ttest_gender)

# ttest_gender = stats.ttest_ind(c, g, equal_var=False)
# print("gender p10: ", ttest_gender)

# ttest_gender = stats.ttest_ind(c, g, equal_var=False)
# print("gender p01: ", ttest_gender)

# ttest_gender = stats.ttest_ind(c, g, equal_var=False)
# print("gender p00: ", ttest_gender)

# ttest_gender = stats.ttest_ind(coop_oneshot_gender, d_gender_solo, equal_var=True)
# print("gender c0: ", ttest_gender)

# ttest_gender = stats.ttest_ind(coop_total_gender, d_gender_solo, equal_var=True)
# print("gender c: ", ttest_gender)

# ttest_gender = stats.ttest_ind(r_gender, d_gender_solo, equal_var=True)
# print("gender r: ", ttest_gender)
# print()
# print()

# fig, ax = plt.subplots()
# bp1 = ax.boxplot([coop_oneshot[d_gender == 1]/100, coop_total[d_gender == 1]/500, r[d_gender == 1]/200],
#                   positions=[1,4,7], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
#                  patch_artist=True, boxprops=dict(facecolor="C0"))
# bp2 = ax.boxplot([coop_oneshot[d_gender == 2]/100, coop_total[d_gender == 2]/500, r[d_gender == 2]/200],
#                   positions=[2,5,8], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
#                  patch_artist=True, boxprops=dict(facecolor="C2"))
# plt.xticks([1.5, 4.5, 7.5])
# ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ['Male', 'Female'], loc='upper right')

# ax.set_xlim(0,9)
# plt.savefig('box_new_n/gender.png', bbox_inches='tight', dpi = 300)

fig, ax = plt.subplots()
bp1 = ax.boxplot([p0[d_gender == 1]/100, p11[d_gender == 1]/100, p10[d_gender == 1]/100, p01[d_gender == 1]/100, p00[d_gender == 1]/100],
                  positions=[1.25, 2.75, 4.25, 5.75, 7.25], notch=True, widths=0.25, labels=['P1', 'P11', 'P10', 'P01', 'P00'], 
                 patch_artist=True, boxprops=dict(facecolor="C0"))
bp2 = ax.boxplot([p0[d_gender == 2]/100, p11[d_gender == 2]/100, p10[d_gender == 2]/100, p01[d_gender == 2]/100, p00[d_gender == 2]/100],
                  positions=[1.75, 3.25, 4.75, 6.25, 7.75], notch=True, widths=0.25, labels=['P1', 'P11', 'P10', 'P01', 'P00'],
                 patch_artist=True, boxprops=dict(facecolor="C2"))
plt.xticks([1.5, 3, 4.5, 6, 7.5])
ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ['Male', 'Female'], loc='upper right')

ax.set_xlim(0,9)
# plt.show()
plt.savefig('box_detail/gender_new.png', bbox_inches='tight', dpi = 300)


# # race: White = 1, Male = 2
# coop_total_race = coop_total[d_race == d_race]
# coop_oneshot_race = coop_oneshot[d_race == d_race]
# r_race = r[d_race == d_race]
# d_race_solo = d_race[d_race == d_race]
# # d_race_solo = d_race_solo[(coop_total_race == coop_total_race) * (coop_oneshot_race == coop_oneshot_race)
# #                                     * (coop_total_race == coop_total_race)]
# # coop_oneshot_race_1 = coop_oneshot_race[(coop_total_race == coop_total_race) * (coop_oneshot_race == coop_oneshot_race)
# #                                     * (coop_total_race == coop_total_race)]
# # coop_total_race_1 = coop_total_race[(coop_total_race == coop_total_race) * (coop_oneshot_race == coop_oneshot_race)
# #                                     * (coop_total_race == coop_total_race)]
# # r_race_1 = r_race[(coop_total_race == coop_total_race) * (coop_oneshot_race == coop_oneshot_race)
# #                                     * (coop_total_race == coop_total_race)]
# # coop_oneshot_race = coop_oneshot_race_1
# # coop_total_race = coop_total_race_1
# # r_race = r_race_1

# p0_race = p0[d_race == d_race]
# p11_race = p11[d_race == d_race]
# p10_race = p10[d_race == d_race]
# p01_race = p01[d_race == d_race]
# p00_race = p00[d_race == d_race]

# # c0_race_1 = coop_oneshot_race[d_race_solo >= np.percentile(d_race_solo, 75)]
# # c0_race_2 = coop_oneshot_race[d_race_solo <= np.percentile(d_race_solo, 25)]

# # p0_race2 = p0[d_race == d_race]
# # d_race_solo = d_race_solo[p0_race2 == p0_race2]
# # p0_race2 = p0_race2[p0_race2 == p0_race2]
# # p11_race2 = p11[d_race == d_race]
# # d_race_solo = d_race_solo[p11_race2 == p11_race2]
# # p11_race2 = p11_race2[p11_race2 == p11_race2]
# # p10_race2 = p10[d_race == d_race]
# # d_race_solo = d_race_solo[p10_race2 == p10_race2]
# # p10_race2 = p10_race2[p10_race2 == p10_race2]
# # p01_race2 = p01[d_race == d_race]
# # d_race_solo = d_race_solo[p01_race2 == p01_race2]
# # p01_race2 = p01_race2[p01_race2 == p01_race2]
# # p00_race2 = p00[d_race == d_race]
# # d_race_solo = d_race_solo[p00_race2 == p00_race2]
# # p00_race2 = p00_race2[p00_race2 == p00_race2]

# # ecdf_w = ECDF(coop_oneshot_race[d_race_solo == 1]/100)
# # ecdf_nw = ECDF(coop_oneshot_race[d_race_solo == 2]/100)
# # plt.plot(ecdf_w.x, ecdf_w.y, label="White")
# # plt.plot(ecdf_nw.x, ecdf_nw.y, label="Non-White")
# # plt.legend()
# # plt.xlabel("C0")
# # plt.savefig('box_new_n/race.png', bbox_inches='tight', dpi = 300)

# p0_race_1 = p0_race[d_race_solo == 1]
# p0_race_2 = p0_race[(d_race_solo == 2) * (p0_race == p0_race)]
# n1 = len(p0_race_1)
# u1 = np.mean(p0_race_1)
# n2 = len(p0_race_2)
# u2 = np.mean(p0_race_2)
# s1, s2 = np.var(p0_race_1, ddof=1), np.var(p0_race_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("race d p0:", d)

# p11_race_1 = p11_race[d_race_solo == 1]
# p11_race_2 = p11_race[(d_race_solo == 2) * (p11_race == p11_race)]
# n1 = len(p11_race_1)
# u1 = np.mean(p11_race_1)
# n2 = len(p11_race_2)
# u2 = np.mean(p11_race_2)
# s1, s2 = np.var(p11_race_1, ddof=1), np.var(p11_race_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("race d p11:", d)

# p10_race_1 = p10_race[(d_race_solo == 1) * (p0_race == p0_race)]
# p10_race_2 = p10_race[(d_race_solo == 2) * (p10_race == p10_race)]
# n1 = len(p10_race_1)
# u1 = np.mean(p10_race_1)
# n2 = len(p10_race_2)
# u2 = np.mean(p10_race_2)
# s1, s2 = np.var(p10_race_1, ddof=1), np.var(p10_race_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("race d p10:", d)

# p01_race_1 = p01_race[(d_race_solo == 1) * (p01_race == p01_race)]
# p01_race_2 = p01_race[(d_race_solo == 2) * (p01_race == p01_race)]
# n1 = len(p01_race_1)
# u1 = np.mean(p01_race_1)
# n2 = len(p01_race_2)
# u2 = np.mean(p01_race_2)
# s1, s2 = np.var(p01_race_1, ddof=1), np.var(p01_race_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("race d p01:", d)

# p00_race_1 = p00_race[(d_race_solo == 1) * (p00_race == p0_race)]
# p00_race_2 = p00_race[(d_race_solo == 2) * (p00_race == p0_race)]
# n1 = len(p00_race_1)
# u1 = np.mean(p00_race_1)
# n2 = len(p00_race_2)
# u2 = np.mean(p00_race_2)
# s1, s2 = np.var(p00_race_1, ddof=1), np.var(p00_race_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("race d p00:", d)

# # ttest_race = stats.ttest_ind(coop_oneshot_race, d_race_solo, equal_var=True)
# # print("race c0: ", ttest_race)

# # ttest_race = stats.ttest_ind(coop_total_race, d_race_solo, equal_var=True)
# # print("race c: ", ttest_race)

# # ttest_race = stats.ttest_ind(r_race, d_race_solo, equal_var=True)
# # print("race r: ", ttest_race)

# c0_race_1 = coop_oneshot_race[d_race_solo == 1]
# c0_race_2 = coop_oneshot_race[(d_race_solo == 2) * (coop_oneshot_race == coop_oneshot_race)]
# n1 = len(c0_race_1)
# u1 = np.mean(c0_race_1)
# n2 = len(c0_race_2)
# u2 = np.mean(c0_race_2)
# s1, s2 = np.var(c0_race_1, ddof=1), np.var(c0_race_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("race d c0:", d)

# c_race_1 = coop_total_race[d_race_solo == 1]
# c_race_2 = coop_total_race[(d_race_solo == 2) * (coop_total_race == coop_total_race)]
# n1 = len(c_race_1)
# u1 = np.mean(c_race_1)
# n2 = len(c_race_2)
# u2 = np.mean(c_race_2)
# s1, s2 = np.var(c_race_1, ddof=1), np.var(c_race_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("race d c:", d)

# r_race_1 = r_race[d_race_solo == 1]
# r_race_2 = r_race[(d_race_solo == 2) * (r_race == r_race)]
# n1 = len(r_race_1)
# u1 = np.mean(r_race_1)
# n2 = len(r_race_2)
# u2 = np.mean(r_race_2)
# s1, s2 = np.var(r_race_1, ddof=1), np.var(r_race_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("race d r:", d)

# ttest_gender = stats.ttest_ind(p0_race[p0_race == p0_race], d_race_solo[p0_race == p0_race].astype(int), equal_var=False)
# print("race p0: ", ttest_gender)

# ttest_gender = stats.ttest_ind(p11_race[p11_race == p11_race], d_race_solo[p11_race == p11_race].astype(int), equal_var=False)
# print("race p11: ", ttest_gender)

# ttest_gender = stats.ttest_ind(p10_race[p10_race == p10_race], d_race_solo[p10_race == p10_race].astype(int), equal_var=False)
# print("race p10: ", ttest_gender)

# ttest_gender = stats.ttest_ind(p01_race[p01_race == p01_race], d_race_solo[p01_race == p01_race].astype(int), equal_var=False)
# print("race p01: ", ttest_gender)

# ttest_gender = stats.ttest_ind(p00_race[p00_race == p00_race], d_race_solo[p00_race == p00_race].astype(int), equal_var=False)
# print("race p00: ", ttest_gender)

# ttest_gender = stats.ttest_ind(coop_oneshot_race[coop_oneshot_race == coop_oneshot_race], d_race_solo[coop_oneshot_race == coop_oneshot_race].astype(int), equal_var=False)
# print("race c0: ", ttest_gender)

# ttest_gender = stats.ttest_ind(coop_total_race[coop_total_race == coop_total_race], d_race_solo[coop_total_race == coop_total_race].astype(int), equal_var=False)
# print("race c: ", ttest_gender)

# ttest_gender = stats.ttest_ind(r_race[r_race == r_race], r_race[r_race == r_race].astype(int), equal_var=False)
# print("race r: ", ttest_gender)

# print()
# print()
# d_race_solo = d_race_solo[(coop_total_race == coop_total_race) * (coop_oneshot_race == coop_oneshot_race) * (r_race == r_race)]
# coop_oneshot_racen = coop_oneshot_race[(coop_total_race == coop_total_race) * (coop_oneshot_race == coop_oneshot_race) * (r_race == r_race)]
# coop_total_racen = coop_total_race[(coop_total_race == coop_total_race) * (coop_oneshot_race == coop_oneshot_race) * (r_race == r_race)]
# r_racen = r_race[(coop_total_race == coop_total_race) * (coop_oneshot_race == coop_oneshot_race) * (r_race == r_race)]

# coop_oneshot_race = coop_oneshot_racen
# coop_total_race = coop_total_racen
# r_race = r_racen
# print(len(coop_total_race), len(coop_oneshot_race), len(r_race))

# fig, ax = plt.subplots()
# bp1 = ax.boxplot([coop_oneshot_race[d_race_solo == 1]/100, coop_total_race[d_race_solo == 1]/500, r_race[d_race_solo == 1]/200],
#                   positions=[1,4,7], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
#                  patch_artist=True, boxprops=dict(facecolor="C0"))
# bp2 = ax.boxplot([coop_oneshot_race[d_race_solo == 2]/100, coop_total_race[d_race_solo == 2]/500, r_race[d_race_solo == 2]/200],
#                   positions=[2,5,8], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
#                  patch_artist=True, boxprops=dict(facecolor="C2"))
# plt.xticks([1.5, 4.5, 7.5])
# ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ['White', 'Non-white'], loc='upper right')

# ax.set_xlim(0,9)
# plt.savefig('box_new_n/race.png', bbox_inches='tight', dpi = 300)
# plt.show()

p0_race2 = p0[d_race == 2]
p0_race2 = p0_race2[p0_race2 == p0_race2]
p11_race2 = p11[d_race == 2]
p11_race2 = p11_race2[p11_race2 == p11_race2]
p10_race2 = p10[d_race == 2]
p10_race2 = p10_race2[p10_race2 == p10_race2]
p01_race2 = p01[d_race == 2]
p01_race2 = p01_race2[p01_race2 == p01_race2]
p00_race2 = p00[d_race == 2]
p00_race2 = p00_race2[p00_race2 == p00_race2]

fig, ax = plt.subplots()
bp1 = ax.boxplot([p0[d_race == 1]/100, p11[d_race == 1]/100, p10[d_race == 1]/100, p01[d_race == 1]/100, p00[d_race == 1]/100],
                  positions=[1.25, 2.75, 4.25, 5.75, 7.25], notch=True, widths=0.25, labels=['P1', 'P11', 'P10', 'P01', 'P00'], 
                 patch_artist=True, boxprops=dict(facecolor="C0"))
bp2 = ax.boxplot([p0_race2/100, p11_race2/100, p10_race2/100, p01_race2/100, p00_race2/100],
                  positions=[1.75, 3.25, 4.75, 6.25, 7.75], notch=True, widths=0.25, labels=['P1', 'P11', 'P10', 'P01', 'P00'],
                 patch_artist=True, boxprops=dict(facecolor="C2"))
plt.xticks([1.5, 3, 4.5, 6, 7.5])
ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ['White', 'Non-White'], loc='upper right')

ax.set_xlim(0,9)
plt.savefig('box_detail/race_new.png', bbox_inches='tight', dpi = 300)

# # # Age
# coop_total_age = coop_total[d_age == d_age]
# coop_oneshot_age = coop_oneshot[d_age == d_age]
# r_age = r[d_age == d_age]
# d_age_solo = d_age[d_age == d_age]

# d_age_solo = d_age[d_age == d_age]
# p0_age = p0[d_age == d_age]
# p11_age = p11[d_age == d_age]
# p10_age = p10[d_age == d_age]
# p01_age = p01[d_age == d_age]
# p00_age = p00[d_age == d_age]

# c0_age_1 = coop_oneshot_age[d_age_solo >= np.percentile(d_age_solo, 75)]
# c0_age_2 = coop_oneshot_age[d_age_solo <= np.percentile(d_age_solo, 25)]

# n1 = len(c0_age_1)
# u1 = np.mean(c0_age_1)
# n2 = len(c0_age_2)
# u2 = np.mean(c0_age_2)
# s1, s2 = np.var(c0_age_1, ddof=1), np.var(c0_age_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("age d c0:", d)

# c_age_1 = coop_total_age[d_age_solo >= np.percentile(d_age_solo, 75)]
# c_age_2 = coop_total_age[d_age_solo <= np.percentile(d_age_solo, 25)]
# n1 = len(c_age_1)
# u1 = np.mean(c_age_1)
# n2 = len(c_age_2)
# u2 = np.mean(c_age_2)
# s1, s2 = np.var(c_age_1, ddof=1), np.var(c_age_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("age d c:", d)

# r_age_1 = r_age[d_age_solo >= np.percentile(d_age_solo, 75)]
# r_age_2 = r_age[d_age_solo <= np.percentile(d_age_solo, 25)]
# n1 = len(r_age_1)
# u1 = np.mean(r_age_1)
# n2 = len(r_age_2)
# u2 = np.mean(r_age_2)
# s1, s2 = np.var(r_age_1, ddof=1), np.var(r_age_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("age d r:", d)

# p0_age_1 = p0_age[d_age_solo <= np.percentile(d_age_solo, 25)]
# p0_age_2 = p0_age[d_age_solo >= np.percentile(d_age_solo, 75)]
# n1 = len(p0_age_1)
# u1 = np.mean(p0_age_1)
# n2 = len(p0_age_2)
# u2 = np.mean(p0_age_2)
# s1, s2 = np.var(p0_age_1, ddof=1), np.var(p0_age_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("age d p0:", d)

# p11_age_1 = p11_age[d_age_solo <= np.percentile(d_age_solo, 25)]
# p11_age_2 = p11_age[d_age_solo >= np.percentile(d_age_solo, 75)]
# n1 = len(p11_age_1)
# u1 = np.mean(p11_age_1)
# n2 = len(p11_age_2)
# u2 = np.mean(p11_age_2)
# s1, s2 = np.var(p11_age_1, ddof=1), np.var(p11_age_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("age d p11:", d)

# p10_age_1 = p10_age[d_age_solo <= np.percentile(d_age_solo, 25)]
# p10_age_2 = p10_age[d_age_solo >= np.percentile(d_age_solo, 75)]
# n1 = len(p10_age_1)
# u1 = np.mean(p10_age_1)
# n2 = len(p10_age_2)
# u2 = np.mean(p10_age_2)
# s1, s2 = np.var(p10_age_1, ddof=1), np.var(p10_age_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("age d p10:", d)

# p01_age_1 = p01_age[d_age_solo <= np.percentile(d_age_solo, 25)]
# p01_age_2 = p01_age[d_age_solo >= np.percentile(d_age_solo, 75)]
# n1 = len(p01_age_1)
# u1 = np.mean(p01_age_1)
# n2 = len(p01_age_2)
# u2 = np.mean(p01_age_2)
# s1, s2 = np.var(p01_age_1, ddof=1), np.var(p01_age_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("age d p01:", d)

# p00_age_1 = p00_age[d_age_solo <= np.percentile(d_age_solo, 25)]
# p00_age_2 = p00_age[d_age_solo >= np.percentile(d_age_solo, 75)]
# n1 = len(p00_age_1)
# u1 = np.mean(p00_age_1)
# n2 = len(p00_age_2)
# u2 = np.mean(p00_age_2)
# s1, s2 = np.var(p00_age_1, ddof=1), np.var(p00_age_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("age d p00:", d)

# ttest_gender = stats.ttest_ind(p0_age, d_age_solo, equal_var=True)
# print("age p0: ", ttest_gender)

# ttest_gender = stats.ttest_ind(p11_age, d_age_solo, equal_var=True)
# print("age p11: ", ttest_gender)

# ttest_gender = stats.ttest_ind(p10_age, d_age_solo, equal_var=True)
# print("age p10: ", ttest_gender)

# ttest_gender = stats.ttest_ind(p01_age, d_age_solo, equal_var=True)
# print("age p01: ", ttest_gender)

# ttest_gender = stats.ttest_ind(p00_age, d_age_solo, equal_var=True)
# print("age p00: ", ttest_gender)

# ttest_gender = stats.ttest_ind(coop_oneshot_age, d_age_solo, equal_var=True)
# print("age c0: ", ttest_gender)

# ttest_gender = stats.ttest_ind(coop_total_age, d_age_solo, equal_var=True)
# print("age c: ", ttest_gender)

# ttest_gender = stats.ttest_ind(r_age, d_age_solo, equal_var=True)
# print("age r: ", ttest_gender)
# print()
# print()
# fig, ax = plt.subplots()
# bp1 = ax.boxplot([coop_oneshot_age[d_age_solo >= np.percentile(d_age_solo, 75)]/100, coop_total_age[d_age_solo >= np.percentile(d_age_solo, 75)]/500,
#                    r_age[d_age_solo >= np.percentile(d_age_solo, 75)]/200],
#                   positions=[1,4, 7], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
#                  patch_artist=True, boxprops=dict(facecolor="C0"))
# bp2 = ax.boxplot([coop_oneshot_age[d_age_solo < np.percentile(d_age_solo, 25)]/100, coop_total_age[d_age_solo < np.percentile(d_age_solo, 25)]/500,
#                 r_age[d_age_solo < np.percentile(d_age_solo, 25)]/200],
#                   positions=[2,5, 8], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
#                  patch_artist=True, boxprops=dict(facecolor="C2"))
# plt.xticks([1.5, 4.5, 7.5])
# ax.legend([bp1["boxes"][0], bp2["boxes"][0]], 
#           ['Age >= ' + str(np.percentile(d_age_solo, 75)), 'Age < ' + str(np.percentile(d_age_solo, 25))], loc='upper right')

# ax.set_xlim(0,9)
# plt.savefig('box_new_n/age.png', bbox_inches='tight', dpi = 300)

# # p0_race2 = p0[d_race == 2]
# # p0_race2 = p0_race2[p0_race2 == p0_race2]
# # p11_race2 = p11[d_race == 2]
# # p11_race2 = p11_race2[p11_race2 == p11_race2]
# # p10_race2 = p10[d_race == 2]
# # p10_race2 = p10_race2[p10_race2 == p10_race2]
# # p01_race2 = p01[d_race == 2]
# # p01_race2 = p01_race2[p01_race2 == p01_race2]
# # p00_race2 = p00[d_race == 2]
# # p00_race2 = p00_race2[p00_race2 == p00_race2]
d_age_solo = d_age[d_age == d_age]
p0_age = p0[d_age == d_age]
p11_age = p11[d_age == d_age]
p10_age = p10[d_age == d_age]
p01_age = p01[d_age == d_age]
p00_age = p00[d_age == d_age]
# fig, ax = plt.subplots()
# bp1 = ax.boxplot([p0_age[d_age_solo >= np.percentile(d_age_solo, 75)]/100, p11_age[d_age_solo >= np.percentile(d_age_solo, 75)]/100, 
#                   p10_age[d_age_solo >= np.percentile(d_age_solo, 75)]/100, p01_age[d_age_solo >= np.percentile(d_age_solo, 75)]/100, 
#                   p00_age[d_age_solo >= np.percentile(d_age_solo, 75)]/100],
#                   positions=[1.25, 2.75, 4.25, 5.75, 7.25], notch=True, widths=0.25, labels=['P1', 'P11', 'P10', 'P01', 'P00'], 
#                  patch_artist=True, boxprops=dict(facecolor="C0"))
# bp2 = ax.boxplot([p0_age[d_age_solo <= np.percentile(d_age_solo, 25)]/100, p11_age[d_age_solo <= np.percentile(d_age_solo, 25)]/100,
#                   p10_age[d_age_solo <= np.percentile(d_age_solo, 25)]/100, p01_age[d_age_solo <= np.percentile(d_age_solo, 25)]/100, 
#                   p00_age[d_age_solo <= np.percentile(d_age_solo, 25)]/100],
#                   positions=[1.75, 3.25, 4.75, 6.25, 7.75], notch=True, widths=0.25, labels=['P1', 'P11', 'P10', 'P01', 'P00'],
#                  patch_artist=True, boxprops=dict(facecolor="C2"))
# plt.xticks([1.5, 3, 4.5, 6, 7.5])
# ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ['Age >=' + str(np.percentile(d_age_solo, 75)) , 'Age <=' + str(np.percentile(d_age_solo, 25))], 
#           loc='upper right')

# ax.set_xlim(0,9)
# plt.savefig('box_detail/age_new.png', bbox_inches='tight', dpi = 300)
# plt.show()

# # # CRT
d_gender_crt = d_gender[d_crt == d_crt]
coop_total_crt = coop_total[d_crt == d_crt]
coop_oneshot_crt = coop_oneshot[d_crt == d_crt]
r_crt = r[d_crt == d_crt]
d_crt_solo = d_crt[d_crt == d_crt]
p0_crt = p0[d_crt == d_crt]
p11_crt = p11[d_crt == d_crt]
p10_crt = p10[d_crt == d_crt]
p01_crt = p01[d_crt == d_crt]
p00_crt = p00[d_crt == d_crt]

# p0_crt_1 = p0_crt[d_crt_solo == 0]
# p0_crt_2 = p0_crt[d_crt_solo == 3]
# n1 = len(p0_crt_1)
# u1 = np.mean(p0_crt_1)
# n2 = len(p0_crt_2)
# u2 = np.mean(p0_crt_2)
# s1, s2 = np.var(p0_crt_1, ddof=1), np.var(p0_crt_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("crt d p0:", d)

# p11_crt_1 = p11_crt[d_crt_solo == 0]
# p11_crt_2 = p11_crt[d_crt_solo == 3]
# n1 = len(p11_crt_1)
# u1 = np.mean(p11_crt_1)
# n2 = len(p11_crt_2)
# u2 = np.mean(p11_crt_2)
# s1, s2 = np.var(p11_crt_1, ddof=1), np.var(p11_crt_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("crt d p11:", d)

# p10_crt_1 = p10_crt[d_crt_solo == 0]
# p10_crt_2 = p10_crt[d_crt_solo == 3]
# n1 = len(p10_crt_1)
# u1 = np.mean(p10_crt_1)
# n2 = len(p10_crt_2)
# u2 = np.mean(p10_crt_2)
# s1, s2 = np.var(p10_crt_1, ddof=1), np.var(p10_crt_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("crt d p10:", d)

# p01_crt_1 = p01_crt[d_crt_solo == 0]
# p01_crt_2 = p01_crt[d_crt_solo == 3]
# n1 = len(p01_crt_1)
# u1 = np.mean(p01_crt_1)
# n2 = len(p01_crt_2)
# u2 = np.mean(p01_crt_2)
# s1, s2 = np.var(p01_crt_1, ddof=1), np.var(p01_crt_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("crt d p01:", d)

# p00_crt_1 = p00_crt[d_crt_solo == 0]
# p00_crt_2 = p00_crt[d_crt_solo == 3]
# n1 = len(p00_crt_1)
# u1 = np.mean(p00_crt_1)
# n2 = len(p00_crt_2)
# u2 = np.mean(p00_crt_2)
# s1, s2 = np.var(p00_crt_1, ddof=1), np.var(p00_crt_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("crt d p00:", d)

# ttest_gender = stats.ttest_ind(p0_crt, d_crt_solo, equal_var=True)
# print("crt p0: ", ttest_gender)

# ttest_gender = stats.ttest_ind(p11_crt, d_crt_solo, equal_var=True)
# print("crt p11: ", ttest_gender)

# ttest_gender = stats.ttest_ind(p10_crt, d_crt_solo, equal_var=True)
# print("crt p10: ", ttest_gender)

# ttest_gender = stats.ttest_ind(p01_crt, d_crt_solo, equal_var=True)
# print("crt p01: ", ttest_gender)

# ttest_gender = stats.ttest_ind(p00_crt, d_crt_solo, equal_var=True)
# print("crt p00: ", ttest_gender)

# ttest_crt = stats.ttest_ind(coop_oneshot_crt, d_crt_solo, equal_var=True)
# print("crt c0: ", ttest_crt)

# ttest_crt = stats.ttest_ind(coop_total_crt, d_crt_solo, equal_var=True)
# print("crt c: ", ttest_crt)

# ttest_crt = stats.ttest_ind(r_crt, d_crt_solo, equal_var=True)
# print("crt r: ", ttest_crt)
# print("coop_oneshot_crt.shape", coop_oneshot_crt.shape)
# print("coop_total_crt.shape", coop_total_crt.shape)
# c0_crt_1 = coop_oneshot_crt[d_crt_solo == 3]
# c0_crt_2 = coop_oneshot_crt[d_crt_solo == 0]
# n1 = len(c0_crt_1)
# u1 = np.mean(c0_crt_1)
# n2 = len(c0_crt_2)
# u2 = np.mean(c0_crt_2)
# s1, s2 = np.var(c0_crt_1, ddof=1), np.var(c0_crt_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("c0_crt_1 median high: ", np.median(c0_crt_1))
# print("c0_crt_1 median low: ", np.median(c0_crt_2))
# print("crt d c0:", d)

# c_crt_1 = coop_total_crt[d_crt_solo == 3]
# c_crt_2 = coop_total_crt[d_crt_solo == 0]
# n1 = len(c_crt_1)
# u1 = np.mean(c_crt_1)
# n2 = len(c_crt_2)
# u2 = np.mean(c_crt_2)
# s1, s2 = np.var(c_crt_1, ddof=1), np.var(c_crt_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("c_crt_1 median high: ", np.median(c_crt_1))
# print("c_crt_1 median low: ", np.median(c_crt_2))
# print("crt d c:", d)

# r_crt_1 = r_crt[d_crt_solo == 3]
# r_crt_2 = r_crt[d_crt_solo == 0]
# n1 = len(r_crt_1)
# u1 = np.mean(r_crt_1)
# n2 = len(r_crt_2)
# u2 = np.mean(r_crt_2)
# s1, s2 = np.var(r_crt_1, ddof=1), np.var(r_crt_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("r_crt_1 median high: ", np.median(r_crt_1))
# print("r_crt_1 median low: ", np.median(r_crt_2))
# print("crt d r:", d)
# print()
# print()
# fig, ax = plt.subplots()
# bp1 = ax.boxplot([coop_oneshot_crt[d_crt_solo == 0]/100, coop_total_crt[d_crt_solo == 0]/500,
#                 r_crt[d_crt_solo == 0]/200],
#                 positions=[0.75,3.75, 6.75], notch=True, widths=0.25, labels=['C0', 'C', 'R'], 
#                  patch_artist=True, boxprops=dict(facecolor="C0"))
# bp2 = ax.boxplot([coop_oneshot_crt[d_crt_solo == 1]/100, coop_total_crt[d_crt_solo == 1]/500,
#                 r_crt[d_crt_solo == 1]/200],
#                   positions=[1.25,4.25, 7.25], notch=True, widths=0.25, labels=['C0', 'C', 'R'], 
#                  patch_artist=True, boxprops=dict(facecolor="C2"))
# bp3 = ax.boxplot([coop_oneshot_crt[d_crt_solo == 2]/100, coop_total_crt[d_crt_solo == 2]/500,
#                 r_crt[d_crt_solo == 2]/200],
#                 positions=[1.75,4.75, 7.75], notch=True, widths=0.25, labels=['C0', 'C', 'R'], 
#                  patch_artist=True, boxprops=dict(facecolor="C3"))
# bp4 = ax.boxplot([coop_oneshot_crt[d_crt_solo == 3]/100, coop_total_crt[d_crt_solo == 3]/500,
#                 r_crt[d_crt_solo == 3]/200],
#                   positions=[2.25,5.25, 8.25], notch=True, widths=0.25, labels=['C0', 'C', 'R'], 
#                  patch_artist=True, boxprops=dict(facecolor="C4"))
# plt.xticks([1.5, 4.5, 7.5])
# ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
#            ['CRT = 0 ', 'CRT = 1', 'CRT = 2 ', 'CRT = 3'], loc='upper right')

# ax.set_xlim(0,9)
# plt.savefig('box_new_n/crt_label03.png', bbox_inches='tight', dpi = 300)
# plt.show()

# fig, ax = plt.subplots()
# bp1 = ax.boxplot([p0_crt[d_crt_solo >= np.percentile(d_crt_solo, 75)]/100, p11_crt[d_crt_solo >= np.percentile(d_crt_solo, 75)]/100, 
#                   p10_crt[d_crt_solo >= np.percentile(d_crt_solo, 75)]/100, p01_crt[d_crt_solo >= np.percentile(d_crt_solo, 75)]/100, 
#                   p00_crt[d_crt_solo >= np.percentile(d_crt_solo, 75)]/100],
#                   positions=[1.25, 2.75, 4.25, 5.75, 7.25], notch=True, widths=0.25, labels=['P1', 'P11', 'P10', 'P01', 'P00'], 
#                  patch_artist=True, boxprops=dict(facecolor="C0"))
# bp2 = ax.boxplot([p0_crt[d_crt_solo <= np.percentile(d_crt_solo, 25)]/100, p11_crt[d_crt_solo <= np.percentile(d_crt_solo, 25)]/100,
#                   p10_crt[d_crt_solo <= np.percentile(d_crt_solo, 25)]/100, p01_crt[d_crt_solo <= np.percentile(d_crt_solo, 25)]/100, 
#                   p00_crt[d_crt_solo <= np.percentile(d_crt_solo, 25)]/100],
#                   positions=[1.75, 3.25, 4.75, 6.25, 7.75], notch=True, widths=0.25, labels=['P1', 'P11', 'P10', 'P01', 'P00'],
#                  patch_artist=True, boxprops=dict(facecolor="C2"))
# plt.xticks([1.5, 3, 4.5, 6, 7.5])
# ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ['High CRT', 'Low CRT'], 
#           loc='upper right')

# ax.set_xlim(0,9)
# plt.savefig('box_detail/pass_crt.png', bbox_inches='tight', dpi = 300)

# # # risk
coop_total_risk = coop_total[d_risk == d_risk]
coop_oneshot_risk = coop_oneshot[d_risk == d_risk]
r_risk = r[d_risk == d_risk]
d_risk_solo = d_risk[d_risk == d_risk]
p0_risk = p0[d_risk == d_risk]
p11_risk = p11[d_risk == d_risk]
p10_risk = p10[d_risk == d_risk]
p01_risk = p01[d_risk == d_risk]
p00_risk = p00[d_risk == d_risk]

# c0_risk_1 = coop_oneshot_risk[d_risk_solo >= np.percentile(d_risk_solo, 75)]
# c0_risk_2 = coop_oneshot_risk[d_risk_solo <= np.percentile(d_risk_solo, 25)]
# n1 = len(c0_risk_1)
# u1 = np.mean(c0_risk_1)
# n2 = len(c0_risk_2)
# u2 = np.mean(c0_risk_2)
# s1, s2 = np.var(c0_risk_1, ddof=1), np.var(c0_risk_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("risk d c0:", d)

# c_risk_1 = coop_total_risk[d_risk_solo >= np.percentile(d_risk_solo, 75)]
# c_risk_2 = coop_total_risk[d_risk_solo <= np.percentile(d_risk_solo, 25)]
# n1 = len(c_risk_1)
# u1 = np.mean(c_risk_1)
# n2 = len(c_risk_2)
# u2 = np.mean(c_risk_2)
# s1, s2 = np.var(c_risk_1, ddof=1), np.var(c_risk_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("risk d c:", d)

# r_risk_1 = r_risk[d_risk_solo >= np.percentile(d_risk_solo, 75)]
# r_risk_2 = r_risk[d_risk_solo <= np.percentile(d_risk_solo, 25)]
# n1 = len(r_risk_1)
# u1 = np.mean(r_risk_1)
# n2 = len(r_risk_2)
# u2 = np.mean(r_risk_2)
# s1, s2 = np.var(r_risk_1, ddof=1), np.var(r_risk_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("risk d r:", d)

# p0_risk_1 = p0_risk[d_risk_solo <= np.percentile(d_risk_solo, 25)]
# p0_risk_2 = p0_risk[d_risk_solo >= np.percentile(d_risk_solo, 75)]
# n1 = len(p0_risk_1)
# u1 = np.mean(p0_risk_1)
# n2 = len(p0_risk_2)
# u2 = np.mean(p0_risk_2)
# s1, s2 = np.var(p0_risk_1, ddof=1), np.var(p0_risk_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("risk d p0:", d)

# p11_risk_1 = p11_risk[d_risk_solo <= np.percentile(d_risk_solo, 25)]
# p11_risk_2 = p11_risk[d_risk_solo >= np.percentile(d_risk_solo, 75)]
# n1 = len(p11_risk_1)
# u1 = np.mean(p11_risk_1)
# n2 = len(p11_risk_2)
# u2 = np.mean(p11_risk_2)
# s1, s2 = np.var(p11_risk_1, ddof=1), np.var(p11_risk_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("risk d p11:", d)

# p10_risk_1 = p10_risk[d_risk_solo <= np.percentile(d_risk_solo, 25)]
# p10_risk_2 = p10_risk[d_risk_solo >= np.percentile(d_risk_solo, 75)]
# n1 = len(p10_risk_1)
# u1 = np.mean(p10_risk_1)
# n2 = len(p10_risk_2)
# u2 = np.mean(p10_risk_2)
# s1, s2 = np.var(p10_risk_1, ddof=1), np.var(p10_risk_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("risk d p10:", d)

# p01_risk_1 = p01_risk[d_risk_solo <= np.percentile(d_risk_solo, 25)]
# p01_risk_2 = p01_risk[d_risk_solo >= np.percentile(d_risk_solo, 75)]
# n1 = len(p01_risk_1)
# u1 = np.mean(p01_risk_1)
# n2 = len(p01_risk_2)
# u2 = np.mean(p01_risk_2)
# s1, s2 = np.var(p01_risk_1, ddof=1), np.var(p01_risk_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("risk d p01:", d)

# p00_risk_1 = p00_risk[d_risk_solo <= np.percentile(d_risk_solo, 25)]
# p00_risk_2 = p00_risk[d_risk_solo >= np.percentile(d_risk_solo, 75)]
# n1 = len(p00_risk_1)
# u1 = np.mean(p00_risk_1)
# n2 = len(p00_risk_2)
# u2 = np.mean(p00_risk_2)
# s1, s2 = np.var(p00_risk_1, ddof=1), np.var(p00_risk_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("risk d p00:", d)


# ttest_gender = stats.ttest_ind(p0_risk, d_risk_solo, equal_var=False)
# print("risk p0:", ttest_gender)

# ttest_gender = stats.ttest_ind(p11_risk, d_risk_solo, equal_var=False)
# print("risk p11:", ttest_gender)

# ttest_gender = stats.ttest_ind(p10_risk, d_risk_solo, equal_var=False)
# print("risk p10:", ttest_gender)

# ttest_gender = stats.ttest_ind(p01_risk, d_risk_solo, equal_var=False)
# print("risk p01:", ttest_gender)

# ttest_gender = stats.ttest_ind(p00_risk, d_risk_solo, equal_var=False)
# print("risk p00:", ttest_gender)

# ttest_risk = stats.ttest_ind(coop_oneshot_risk, d_risk_solo, equal_var=True)
# print("risk c0: ", ttest_risk)

# ttest_risk = stats.ttest_ind(coop_total_risk, d_risk_solo, equal_var=True)
# print("risk c: ", ttest_risk)

# ttest_risk = stats.ttest_ind(r_risk, d_risk_solo, equal_var=True)
# print("risk r: ", ttest_risk)
# print()
# print()
# fig, ax = plt.subplots()
# bp1 = ax.boxplot([coop_oneshot_risk[d_risk_solo >= np.percentile(d_risk_solo, 75)]/100, coop_total_risk[d_risk_solo >= np.percentile(d_risk_solo, 75)]/500,
#                 r_risk[d_risk_solo >= np.percentile(d_risk_solo, 75)]/200],
#                 positions=[1,4, 7], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
#                 patch_artist=True, boxprops=dict(facecolor="C0"))
# bp2 = ax.boxplot([coop_oneshot_risk[d_risk_solo <= np.percentile(d_risk_solo, 25)]/100, coop_total_risk[d_risk_solo <= np.percentile(d_risk_solo, 25)]/500,
#                 r_risk[d_risk_solo <= np.percentile(d_risk_solo, 25)]/200],
#                 positions=[2,5, 8], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
#                 patch_artist=True, boxprops=dict(facecolor="C2"))
# plt.xticks([1.5, 4.5, 7.5])
# ax.legend([bp1["boxes"][0], bp2["boxes"][0]], 
#           ['risk >= ' + str(np.percentile(d_risk_solo, 75)), 'risk <= ' + str(np.percentile(d_risk_solo, 25))], loc='upper right')

# ax.set_xlim(0,9)
# plt.savefig('box_new_n/risk.png', bbox_inches='tight', dpi = 300)

# fig, ax = plt.subplots()
# bp1 = ax.boxplot([p0_risk[d_risk_solo >= np.percentile(d_risk_solo, 75)]/100, p11_risk[d_risk_solo >= np.percentile(d_risk_solo, 75)]/100, 
#                   p10_risk[d_risk_solo >= np.percentile(d_risk_solo, 75)]/100, p01_risk[d_risk_solo >= np.percentile(d_risk_solo, 75)]/100, 
#                   p00_risk[d_risk_solo >= np.percentile(d_risk_solo, 75)]/100],
#                   positions=[1.25, 2.75, 4.25, 5.75, 7.25], notch=True, widths=0.25, labels=['P1', 'P11', 'P10', 'P01', 'P00'], 
#                  patch_artist=True, boxprops=dict(facecolor="C0"))
# bp2 = ax.boxplot([p0_risk[d_risk_solo <= np.percentile(d_risk_solo, 25)]/100, p11_risk[d_risk_solo <= np.percentile(d_risk_solo, 25)]/100,
#                   p10_risk[d_risk_solo <= np.percentile(d_risk_solo, 25)]/100, p01_risk[d_risk_solo <= np.percentile(d_risk_solo, 25)]/100, 
#                   p00_risk[d_risk_solo <= np.percentile(d_risk_solo, 25)]/100],
#                   positions=[1.75, 3.25, 4.75, 6.25, 7.75], notch=True, widths=0.25, labels=['P1', 'P11', 'P10', 'P01', 'P00'],
#                  patch_artist=True, boxprops=dict(facecolor="C2"))
# plt.xticks([1.5, 3, 4.5, 6, 7.5])
# ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ['risk >=' + str(np.percentile(d_risk_solo, 75)) , 'risk <=' + str(np.percentile(d_risk_solo, 25))], 
#           loc='upper right')

# ax.set_xlim(0,9)
# plt.savefig('box_detail/risk_new.png', bbox_inches='tight', dpi = 300)

# # # Trust
coop_total_trust = coop_total[d_trust == d_trust]
coop_oneshot_trust = coop_oneshot[d_trust == d_trust]
r_trust = r[d_trust == d_trust]
d_trust_solo = d_trust[d_trust == d_trust]

d_trust_solo = d_trust[d_trust == d_trust]
p0_trust = p0[d_trust == d_trust]
p11_trust = p11[d_trust == d_trust]
p10_trust = p10[d_trust == d_trust]
p01_trust = p01[d_trust == d_trust]
p00_trust = p00[d_trust == d_trust]

# c0_trust_1 = coop_oneshot_trust[d_trust_solo >= np.percentile(d_trust_solo, 75)]
# c0_trust_2 = coop_oneshot_trust[d_trust_solo <= np.percentile(d_trust_solo, 25)]
# n1 = len(c0_trust_1)
# u1 = np.mean(c0_trust_1)
# n2 = len(c0_trust_2)
# u2 = np.mean(c0_trust_2)
# s1, s2 = np.var(c0_trust_1, ddof=1), np.var(c0_trust_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("trust d c0:", d)

# c_trust_1 = coop_total_trust[d_trust_solo >= np.percentile(d_trust_solo, 75)]
# c_trust_2 = coop_total_trust[d_trust_solo <= np.percentile(d_trust_solo, 25)]
# n1 = len(c_trust_1)
# u1 = np.mean(c_trust_1)
# n2 = len(c_trust_2)
# u2 = np.mean(c_trust_2)
# s1, s2 = np.var(c_trust_1, ddof=1), np.var(c_trust_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("trust d c:", d)

# r_trust_1 = r_trust[d_trust_solo >= np.percentile(d_trust_solo, 75)]
# r_trust_2 = r_trust[d_trust_solo <= np.percentile(d_trust_solo, 25)]
# n1 = len(r_trust_1)
# u1 = np.mean(r_trust_1)
# n2 = len(r_trust_2)
# u2 = np.mean(r_trust_2)
# s1, s2 = np.var(r_trust_1, ddof=1), np.var(r_trust_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("trust d r:", d)

# p0_trust_1 = p0_trust[d_trust_solo <= np.percentile(d_trust_solo, 25)]
# p0_trust_2 = p0_trust[d_trust_solo >= np.percentile(d_trust_solo, 75)]
# n1 = len(p0_trust_1)
# u1 = np.mean(p0_trust_1)
# n2 = len(p0_trust_2)
# u2 = np.mean(p0_trust_2)
# s1, s2 = np.var(p0_trust_1, ddof=1), np.var(p0_trust_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("trust d p0:", d)

# p11_trust_1 = p11_trust[d_trust_solo <= np.percentile(d_trust_solo, 25)]
# p11_trust_2 = p11_trust[d_trust_solo >= np.percentile(d_trust_solo, 75)]
# n1 = len(p11_trust_1)
# u1 = np.mean(p11_trust_1)
# n2 = len(p11_trust_2)
# u2 = np.mean(p11_trust_2)
# s1, s2 = np.var(p11_trust_1, ddof=1), np.var(p11_trust_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("trust d p11:", d)

# p10_trust_1 = p10_trust[d_trust_solo <= np.percentile(d_trust_solo, 25)]
# p10_trust_2 = p10_trust[d_trust_solo >= np.percentile(d_trust_solo, 75)]
# n1 = len(p10_trust_1)
# u1 = np.mean(p10_trust_1)
# n2 = len(p10_trust_2)
# u2 = np.mean(p10_trust_2)
# s1, s2 = np.var(p10_trust_1, ddof=1), np.var(p10_trust_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("trust d p10:", d)

# p01_trust_1 = p01_trust[d_trust_solo <= np.percentile(d_trust_solo, 25)]
# p01_trust_2 = p01_trust[d_trust_solo >= np.percentile(d_trust_solo, 75)]
# n1 = len(p01_trust_1)
# u1 = np.mean(p01_trust_1)
# n2 = len(p01_trust_2)
# u2 = np.mean(p01_trust_2)
# s1, s2 = np.var(p01_trust_1, ddof=1), np.var(p01_trust_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("trust d p01:", d)

# p00_trust_1 = p00_trust[d_trust_solo <= np.percentile(d_trust_solo, 25)]
# p00_trust_2 = p00_trust[d_trust_solo >= np.percentile(d_trust_solo, 75)]
# n1 = len(p00_trust_1)
# u1 = np.mean(p00_trust_1)
# n2 = len(p00_trust_2)
# u2 = np.mean(p00_trust_2)
# s1, s2 = np.var(p00_trust_1, ddof=1), np.var(p00_trust_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("trust d p00:", d)


# ttest_gender = stats.ttest_ind(p0_trust, d_trust_solo, equal_var=False)
# print("trust p0:", ttest_gender)

# ttest_gender = stats.ttest_ind(p11_trust, d_trust_solo, equal_var=False)
# print("trust p11:", ttest_gender)

# ttest_gender = stats.ttest_ind(p10_trust, d_trust_solo, equal_var=False)
# print("trust p10:", ttest_gender)

# ttest_gender = stats.ttest_ind(p01_trust, d_trust_solo, equal_var=False)
# print("trust p01:", ttest_gender)

# ttest_gender = stats.ttest_ind(p00_trust, d_trust_solo, equal_var=False)
# print("trust p00:", ttest_gender)

# ttest_trust = stats.ttest_ind(coop_oneshot_trust, d_trust_solo, equal_var=True)
# print("trust c0: ", ttest_trust)

# ttest_trust = stats.ttest_ind(coop_total_trust, d_trust_solo, equal_var=True)
# print("trust c: ", ttest_trust)

# ttest_trust = stats.ttest_ind(r_trust, d_trust_solo, equal_var=True)
# print("trust r: ", ttest_trust)
# print()
# print()
# fig, ax = plt.subplots()
# bp1 = ax.boxplot([coop_oneshot_trust[d_trust_solo >= np.percentile(d_trust_solo, 75)]/100,
#                 coop_total_trust[d_trust_solo >= np.percentile(d_trust_solo, 75)]/500,
#                   r_trust[d_trust_solo >= np.percentile(d_trust_solo, 75)]/200],
#                   positions=[1,4, 7], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
#                  patch_artist=True, boxprops=dict(facecolor="C0"))
# bp2 = ax.boxplot([coop_oneshot_trust[d_trust_solo <= np.percentile(d_trust_solo, 25)]/100,
#                    coop_total_trust[d_trust_solo <= np.percentile(d_trust_solo, 25)]/500,
#                     r_trust[d_trust_solo <= np.percentile(d_trust_solo, 25)]/200],
#                   positions=[2,5, 8], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
#                  patch_artist=True, boxprops=dict(facecolor="C2"))
# plt.xticks([1.5, 4.5, 7.5])
# ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ['Trust >= ' + str(np.percentile(d_trust_solo, 75)),
#                                                 'Trust <= ' + str(np.percentile(d_trust_solo, 25))], loc='upper right')

# ax.set_xlim(0,9)
# plt.savefig('box_new_n/trust.png', bbox_inches='tight', dpi = 300)


# fig, ax = plt.subplots()
# bp1 = ax.boxplot([p0_trust[d_trust_solo >= np.percentile(d_trust_solo, 75)]/100, p11_trust[d_trust_solo >= np.percentile(d_trust_solo, 75)]/100, 
#                   p10_trust[d_trust_solo >= np.percentile(d_trust_solo, 75)]/100, p01_trust[d_trust_solo >= np.percentile(d_trust_solo, 75)]/100, 
#                   p00_trust[d_trust_solo >= np.percentile(d_trust_solo, 75)]/100],
#                   positions=[1.25, 2.75, 4.25, 5.75, 7.25], notch=True, widths=0.25, labels=['P1', 'P11', 'P10', 'P01', 'P00'], 
#                  patch_artist=True, boxprops=dict(facecolor="C0"))
# bp2 = ax.boxplot([p0_trust[d_trust_solo <= np.percentile(d_trust_solo, 25)]/100, p11_trust[d_trust_solo <= np.percentile(d_trust_solo, 25)]/100,
#                   p10_trust[d_trust_solo <= np.percentile(d_trust_solo, 25)]/100, p01_trust[d_trust_solo <= np.percentile(d_trust_solo, 25)]/100, 
#                   p00_trust[d_trust_solo <= np.percentile(d_trust_solo, 25)]/100],
#                   positions=[1.75, 3.25, 4.75, 6.25, 7.75], notch=True, widths=0.25, labels=['P1', 'P11', 'P10', 'P01', 'P00'],
#                  patch_artist=True, boxprops=dict(facecolor="C2"))
# plt.xticks([1.5, 3, 4.5, 6, 7.5])
# ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ['trust >=' + str(np.percentile(d_trust_solo, 75)) , 'trust <=' + str(np.percentile(d_trust_solo, 25))], 
#           loc='upper right')

# ax.set_xlim(0,9)
# plt.savefig('box_detail/pass_trust.png', bbox_inches='tight', dpi = 300)

# # Inhibitory Control total correct
# # print(np.min(d_ict), np.max(d_ict))
coop_total_ict = coop_total[d_ict == d_ict]
coop_oneshot_ict = coop_oneshot[d_ict == d_ict]
r_ict = r[d_ict == d_ict]
d_ict_solo = d_ict[d_ict == d_ict]

p0_ict = p0[d_ict == d_ict]
# d_ict_solo_p0 = d_ict_solo[p0_ict == p0_ict]
# p0_ict = p0_ict[p0_ict == p0_ict]

p11_ict = p11[d_ict == d_ict]
# d_ict_solo_p11 = d_ict_solo[p11_ict == p11_ict]
# p11_ict = p11_ict[p11_ict == p11_ict]

p10_ict = p10[d_ict == d_ict]
# d_ict_solo_p10 = d_ict_solo[p10_ict == p10_ict]
# p10_ict = p10_ict[p10_ict == p10_ict]

p01_ict = p01[d_ict == d_ict]
# d_ict_solo_p01 = d_ict_solo[p01_ict == p01_ict]
# p01_ict = p01_ict[p01_ict == p01_ict]

p00_ict = p00[d_ict == d_ict]
# d_ict_solo_p00 = d_ict_solo[p00_ict == p00_ict]
# p00_ict = p00_ict[p00_ict == p00_ict]

# print("length:", len(p0_ict), len(d_ict_solo))
# ttest_gender = stats.ttest_ind(p0_ict, d_ict_solo, equal_var=False)
# print("ict p0:", ttest_gender)

# ttest_gender = stats.ttest_ind(p11_ict, d_ict_solo, equal_var=False)
# print("ict p11:", ttest_gender)

# ttest_gender = stats.ttest_ind(p10_ict, d_ict_solo, equal_var=False)
# print("ict p10:", ttest_gender)

# ttest_gender = stats.ttest_ind(p01_ict, d_ict_solo, equal_var=False)
# print("ict p01:", ttest_gender)

# ttest_gender = stats.ttest_ind(p00_ict, d_ict_solo, equal_var=False)
# print("ict p00:", ttest_gender)

# ttest_gender = stats.ttest_ind(coop_oneshot_ict[coop_oneshot_ict == coop_oneshot_ict], d_ict_solo[coop_oneshot_ict == coop_oneshot_ict], equal_var=False)
# print("ict c0:", ttest_gender)

# ttest_gender = stats.ttest_ind(coop_total_ict[coop_total_ict == coop_total_ict], d_ict_solo[coop_total_ict == coop_total_ict], equal_var=False)
# print("ict c:", ttest_gender)

# ttest_gender = stats.ttest_ind(r_ict[r_ict == r_ict], d_ict_solo[r_ict == r_ict], equal_var=False)
# print("ict r:", ttest_gender)

# p0_ict_1 = p0_ict[d_ict_solo >= np.percentile(d_ict_solo, 75)]
# p0_ict_2 = p0_ict[d_ict_solo <= np.percentile(d_ict_solo, 25)]
# n1 = len(p0_ict_1)
# u1 = np.mean(p0_ict_1)
# n2 = len(p0_ict_2)
# u2 = np.mean(p0_ict_2)
# s1, s2 = np.var(p0_ict_1, ddof=1), np.var(p0_ict_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("p0_ict_1 median high: ", np.median(p0_ict_1))
# print("p0_ict_1 median low: ", np.median(p0_ict_2))
# print("ict d p0:", d)

# p11_ict_1 = p11_ict[d_ict_solo >= np.percentile(d_ict_solo, 75)]
# p11_ict_2 = p11_ict[d_ict_solo <= np.percentile(d_ict_solo, 25)]
# n1 = len(p11_ict_1)
# u1 = np.mean(p11_ict_1)
# n2 = len(p11_ict_2)
# u2 = np.mean(p11_ict_2)
# s1, s2 = np.var(p11_ict_1, ddof=1), np.var(p11_ict_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("p11_ict_1 median high: ", np.median(p11_ict_1))
# print("p11_ict_1 median low: ", np.median(p11_ict_2))
# print("ict d p11:", d)

# p10_ict_1 = p10_ict[d_ict_solo >= np.percentile(d_ict_solo, 75)]
# p10_ict_2 = p10_ict[d_ict_solo <= np.percentile(d_ict_solo, 25)]
# n1 = len(p10_ict_1)
# u1 = np.mean(p10_ict_1)
# n2 = len(p10_ict_2)
# u2 = np.mean(p10_ict_2)
# s1, s2 = np.var(p10_ict_1, ddof=1), np.var(p10_ict_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("p10_ict_1 median high: ", np.median(p10_ict_1))
# print("p10_ict_1 median low: ", np.median(p10_ict_2))
# print("ict d p10:", d)

# p01_ict_1 = p01_ict[d_ict_solo >= np.percentile(d_ict_solo, 75)]
# p01_ict_2 = p01_ict[d_ict_solo <= np.percentile(d_ict_solo, 25)]
# n1 = len(p01_ict_1)
# u1 = np.mean(p01_ict_1)
# n2 = len(p01_ict_2)
# u2 = np.mean(p01_ict_2)
# s1, s2 = np.var(p01_ict_1, ddof=1), np.var(p01_ict_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("p01_ict_1 median high: ", np.median(p01_ict_1))
# print("p01_ict_1 median low: ", np.median(p01_ict_2))
# print("ict d p01:", d)

# p00_ict_1 = p00_ict[d_ict_solo >= np.percentile(d_ict_solo, 75)]
# p00_ict_2 = p00_ict[d_ict_solo <= np.percentile(d_ict_solo, 25)]
# n1 = len(p00_ict_1)
# u1 = np.mean(p00_ict_1)
# n2 = len(p00_ict_2)
# u2 = np.mean(p00_ict_2)
# s1, s2 = np.var(p00_ict_1, ddof=1), np.var(p00_ict_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("p00_ict_1 median high: ", np.median(p00_ict_1))
# print("p00_ict_1 median low: ", np.median(p00_ict_2))
# print("ict d p00:", d)
# print("coop_oneshot_ict.shape", coop_oneshot_ict.shape)
# print("coop_total_ict.shape", coop_total_ict.shape)
# print("r_ict.shape", r_ict.shape)
# c0_ict_1 = coop_oneshot_ict[d_ict_solo >= np.percentile(d_ict_solo, 75)]
# c0_ict_2 = coop_oneshot_ict[d_ict_solo <= np.percentile(d_ict_solo, 25)]
# n1 = len(c0_ict_1)
# u1 = np.mean(c0_ict_1)
# n2 = len(c0_ict_2)
# u2 = np.mean(c0_ict_2)
# s1, s2 = np.var(c0_ict_1, ddof=1), np.var(c0_ict_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("c0_ict_1 median high: ", np.median(c0_ict_1))
# print("c0_ict_1 median low: ", np.median(c0_ict_2))
# print("ict d c0:", d)

# c_ict_1 = coop_total_ict[d_ict_solo >= np.percentile(d_ict_solo, 75)]
# c_ict_2 = coop_total_ict[d_ict_solo <= np.percentile(d_ict_solo, 25)]
# n1 = len(c_ict_1)
# u1 = np.mean(c_ict_1)
# n2 = len(c_ict_2)
# u2 = np.mean(c_ict_2)
# s1, s2 = np.var(c_ict_1, ddof=1), np.var(c_ict_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("c_ict_1 median high: ", np.median(c_ict_1))
# print("c_ict_1 median low: ", np.median(c_ict_2))
# print("ict d c:", d)

# r_ict_1 = r_ict[d_ict_solo >= np.percentile(d_ict_solo, 75)]
# r_ict_2 = r_ict[d_ict_solo <= np.percentile(d_ict_solo, 25)]
# n1 = len(r_ict_1)
# u1 = np.mean(r_ict_1)
# n2 = len(r_ict_2)
# u2 = np.mean(r_ict_2)
# s1, s2 = np.var(r_ict_1, ddof=1), np.var(r_ict_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("r_ict_1 median high: ", np.median(r_ict_1))
# print("r_ict_1 median low: ", np.median(r_ict_2))
# print("ict d r:", d)
# print()
# print()
# # d_ict_solo = d_ict_solo[(coop_total_ict == coop_total_ict)*(coop_oneshot_ict == coop_oneshot_ict)*(r_ict == r_ict)]

# # coop_total_ict_n = coop_total_ict[(coop_total_ict == coop_total_ict)*(coop_oneshot_ict == coop_oneshot_ict)*(r_ict == r_ict)]
# # coop_oneshot_ict_n = coop_oneshot_ict[(coop_total_ict == coop_total_ict)*(coop_oneshot_ict == coop_oneshot_ict)*(r_ict == r_ict)]
# # r_ict_n = r_ict[(coop_total_ict == coop_total_ict)*(coop_oneshot_ict == coop_oneshot_ict)*(r_ict == r_ict)]
# # coop_total_ict = coop_total_ict_n
# # coop_oneshot_ict = coop_oneshot_ict_n
# # r_ict = r_ict_n

# # print(d_ict_solo)

# fig, ax = plt.subplots()
# bp1 = ax.boxplot([coop_oneshot_ict[d_ict_solo >= np.percentile(d_ict_solo, 75)]/100,
#                 coop_total_ict[d_ict_solo >= np.percentile(d_ict_solo, 75)]/500,
#                 r_ict[d_ict_solo >= np.percentile(d_ict_solo, 75)]/200],
#                 positions=[1,4, 7], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
#                 patch_artist=True, boxprops=dict(facecolor="C0"))
# bp2 = ax.boxplot([coop_oneshot_ict[d_ict_solo <= np.percentile(d_ict_solo, 25)]/100, 
#                   coop_total_ict[d_ict_solo <= np.percentile(d_ict_solo, 25)]/500, 
#                   r_ict[d_ict_solo <= np.percentile(d_ict_solo, 25)]/200],
#                   positions=[2,5,8], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
#                  patch_artist=True, boxprops=dict(facecolor="C2"))
# plt.xticks([1.5, 4.5, 7.5])
# ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ['Inhibitory Control Score >= ' + str(np.around(np.percentile(d_ict_solo, 75), decimals = 2)),
#                                                 'Inhibitory Control Score <= ' + str(np.around(np.percentile(d_ict_solo, 25), decimals = 2))],loc='upper right')

# ax.set_xlim(0,9)
# plt.savefig('box_new_n/ict.png', bbox_inches='tight', dpi = 300)

fig, ax = plt.subplots()
bp1 = ax.boxplot([p0_ict[d_ict_solo >= np.percentile(d_ict_solo, 75)]/100, p11_ict[d_ict_solo >= np.percentile(d_ict_solo, 75)]/100, 
                  p10_ict[d_ict_solo >= np.percentile(d_ict_solo, 75)]/100, p01_ict[d_ict_solo >= np.percentile(d_ict_solo, 75)]/100, 
                  p00_ict[d_ict_solo >= np.percentile(d_ict_solo, 75)]/100],
                  positions=[1.25, 2.75, 4.25, 5.75, 7.25], notch=True, widths=0.25, labels=['P1', 'P11', 'P10', 'P01', 'P00'], 
                 patch_artist=True, boxprops=dict(facecolor="C0"))
bp2 = ax.boxplot([p0_ict[d_ict_solo <= np.percentile(d_ict_solo, 25)]/100, p11_ict[d_ict_solo <= np.percentile(d_ict_solo, 25)]/100,
                  p10_ict[d_ict_solo <= np.percentile(d_ict_solo, 25)]/100, p01_ict[d_ict_solo <= np.percentile(d_ict_solo, 25)]/100, 
                  p00_ict[d_ict_solo <= np.percentile(d_ict_solo, 25)]/100],
                  positions=[1.75, 3.25, 4.75, 6.25, 7.75], notch=True, widths=0.25, labels=['P1', 'P11', 'P10', 'P01', 'P00'],
                 patch_artist=True, boxprops=dict(facecolor="C2"))
plt.xticks([1.5, 3, 4.5, 6, 7.5])
ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ['High IC Score', 'Low IC Score'], 
          loc='upper right')

ax.set_xlim(0,9)
plt.savefig('box_detail/pass_ict.png', bbox_inches='tight', dpi = 300)

# # # Inhibitory Control mean rt go
# coop_total_icrt = coop_total[d_icrt == d_icrt]
# coop_oneshot_icrt = coop_oneshot[d_icrt == d_icrt]
# r_icrt = r[d_icrt == d_icrt]
# d_icrt_solo = d_icrt[d_icrt == d_icrt]
# p0_icrt = p0[d_icrt == d_icrt]
# p11_icrt = p11[d_icrt == d_icrt]
# p10_icrt = p10[d_icrt == d_icrt]
# p01_icrt = p01[d_icrt == d_icrt]
# p00_icrt = p00[d_icrt == d_icrt]
# # d_icrt_solo = d_icrt_solo[coop_total_icrt == coop_total_icrt]
# # # d_ict = d_ict[coop_oneshot_ict == coop_oneshot_ict]
# # # d_ict = d_ict[r_ict == r_ict]


# d_gender_crt = d_gender[d_crt == d_crt]
# coop_total_crt = coop_total[d_crt == d_crt]
# coop_oneshot_crt = coop_oneshot[d_crt == d_crt]
# r_crt = r[d_crt == d_crt]
# d_crt_solo = d_crt[d_crt == d_crt]
# p0_crt = p0[d_crt == d_crt]
# p11_crt = p11[d_crt == d_crt]
# p10_crt = p10[d_crt == d_crt]
# p01_crt = p01[d_crt == d_crt]
# p00_crt = p00[d_crt == d_crt]


# p0_crt_1 = p0_crt[d_crt_solo == 0]
# p0_crt_2 = p0_crt[d_crt_solo == 3]
# n1 = len(p0_crt_1)
# u1 = np.mean(p0_crt_1)
# n2 = len(p0_crt_2)
# u2 = np.mean(p0_crt_2)
# s1, s2 = np.var(p0_crt_1, ddof=1), np.var(p0_crt_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("crt d p0:", d)
# print("crt low p0 median: ", np.median(p0_crt_1))
# print("crt high p0 median: ", np.median(p0_crt_2))


# p11_crt_1 = p11_crt[d_crt_solo == 0]
# p11_crt_2 = p11_crt[d_crt_solo == 3]
# n1 = len(p11_crt_1)
# u1 = np.mean(p11_crt_1)
# n2 = len(p11_crt_2)
# u2 = np.mean(p11_crt_2)
# s1, s2 = np.var(p11_crt_1, ddof=1), np.var(p11_crt_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("crt d p11:", d)
# print("crt low p11 median: ", np.median(p11_crt_1))
# print("crt high p11 median: ", np.median(p11_crt_2))

# p10_crt_1 = p10_crt[d_crt_solo == 0]
# p10_crt_2 = p10_crt[d_crt_solo == 3]
# n1 = len(p10_crt_1)
# u1 = np.mean(p10_crt_1)
# n2 = len(p10_crt_2)
# u2 = np.mean(p10_crt_2)
# s1, s2 = np.var(p10_crt_1, ddof=1), np.var(p10_crt_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("crt d p10:", d)
# print("crt low p10 median: ", np.median(p10_crt_1))
# print("crt high p10 median: ", np.median(p10_crt_2))

# p01_crt_1 = p01_crt[d_crt_solo == 0]
# p01_crt_2 = p01_crt[d_crt_solo == 3]
# n1 = len(p01_crt_1)
# u1 = np.mean(p01_crt_1)
# n2 = len(p01_crt_2)
# u2 = np.mean(p01_crt_2)
# s1, s2 = np.var(p01_crt_1, ddof=1), np.var(p01_crt_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("crt d p01:", d)
# print("crt low p01 median: ", np.median(p01_crt_1))
# print("crt high p01 median: ", np.median(p01_crt_2))

# p00_crt_1 = p00_crt[d_crt_solo == 0]
# p00_crt_2 = p00_crt[d_crt_solo == 3]
# n1 = len(p00_crt_1)
# u1 = np.mean(p00_crt_1)
# n2 = len(p00_crt_2)
# u2 = np.mean(p00_crt_2)
# s1, s2 = np.var(p00_crt_1, ddof=1), np.var(p00_crt_2, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s
# print("crt d p00:", d)
# print("crt low p00 median: ", np.median(p00_crt_1))
# print("crt high p00 median: ", np.median(p00_crt_2))



# ttest_gender = stats.ttest_ind(p0_icrt, d_icrt_solo, equal_var=False)
# print("icrt p0:", ttest_gender)

# ttest_gender = stats.ttest_ind(p11_icrt, d_icrt_solo, equal_var=False)
# print("icrt p11:", ttest_gender)

# ttest_gender = stats.ttest_ind(p10_icrt, d_icrt_solo, equal_var=False)
# print("icrt p10:", ttest_gender)

# ttest_gender = stats.ttest_ind(p01_icrt, d_icrt_solo, equal_var=False)
# print("icrt p01:", ttest_gender)

# ttest_gender = stats.ttest_ind(p00_icrt, d_icrt_solo, equal_var=False)
# print("icrt p00:", ttest_gender)


# coop_total_icrt = coop_total_icrt[coop_total_icrt == coop_total_icrt]
# coop_oneshot_icrt = coop_oneshot_icrt[coop_oneshot_icrt == coop_oneshot_icrt]
# r_icrt = r_icrt[r_icrt == r_icrt]

# print(np.sum(d_icrt >= np.percentile(d_icrt, 75)), np.sum(d_icrt <= np.percentile(d_icrt, 25)))
# fig, ax = plt.subplots()
# bp1 = ax.boxplot([coop_oneshot_icrt[d_icrt_solo >= np.percentile(d_icrt_solo, 75)]/100,
#                 coop_total_icrt[d_icrt_solo >= np.percentile(d_icrt_solo, 75)]/500, 
#                 r_icrt[d_icrt_solo >= np.percentile(d_icrt_solo, 75)]/200],
#                 positions=[1,4, 7], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
#                 patch_artist=True, boxprops=dict(facecolor="C0"))
# bp2 = ax.boxplot([coop_oneshot_icrt[d_icrt_solo <= np.percentile(d_icrt_solo, 25)]/100, 
#                   coop_total_icrt[d_icrt_solo <= np.percentile(d_icrt_solo, 25)]/500, 
#                   r_icrt[d_icrt_solo <= np.percentile(d_icrt_solo, 25)]/200],
#                   positions=[2,5, 8], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
#                  patch_artist=True, boxprops=dict(facecolor="C2"))
# plt.xticks([1.5, 4.5, 7.5])
# ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ['Inhibitory Control mean rt go >= ' + str(np.around(np.percentile(d_icrt_solo, 75), decimals = 2)),
#                                                 'Inhibitory Control mean rt go <= ' + str(np.around(np.percentile(d_icrt_solo, 25), decimals = 2))],
#                                                 loc='upper right')
# ax.set_xlim(0,9)
# plt.savefig('box_new_n/icrt.png', bbox_inches='tight', dpi = 300)


# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([p0_icrt[d_icrt_solo >= np.percentile(d_icrt_solo, 75)]/100, p11_icrt[d_icrt_solo >= np.percentile(d_icrt_solo, 75)]/100, 
# #                   p10_icrt[d_icrt_solo >= np.percentile(d_icrt_solo, 75)]/100, p01_icrt[d_icrt_solo >= np.percentile(d_icrt_solo, 75)]/100, 
# #                   p00_icrt[d_icrt_solo >= np.percentile(d_icrt_solo, 75)]/100],
# #                   positions=[1.25, 2.75, 4.25, 5.75, 7.25], notch=True, widths=0.25, labels=['P0', 'P11', 'P10', 'P01', 'P00'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))
# # bp2 = ax.boxplot([p0_icrt[d_icrt_solo <= np.percentile(d_icrt_solo, 25)]/100, p11_icrt[d_icrt_solo <= np.percentile(d_icrt_solo, 25)]/100,
# #                   p10_icrt[d_icrt_solo <= np.percentile(d_icrt_solo, 25)]/100, p01_icrt[d_icrt_solo <= np.percentile(d_icrt_solo, 25)]/100, 
# #                   p00_icrt[d_icrt_solo <= np.percentile(d_icrt_solo, 25)]/100],
# #                   positions=[1.75, 3.25, 4.75, 6.25, 7.75], notch=True, widths=0.25, labels=['P0', 'P11', 'P10', 'P01', 'P00'],
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))
# # plt.xticks([1.5, 3, 4.5, 6, 7.5])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ['High Inhibitory Control RT', 'Low Inhibitory Control RT'], 
# #           loc='upper right')

# # ax.set_xlim(0,9)
# # plt.show()

# # # Gender Age 
# # coop_oneshot_gender_age = coop_oneshot[(d_gender == d_gender) * (d_age == d_age)]
# # coop_total_gender_age = coop_total[(d_gender == d_gender) * (d_age == d_age)]
# # r_gender_age = r[(d_gender == d_gender) * (d_age == d_age)]

# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([coop_oneshot_gender_age[(d_gender_age == 1) * (d_age_gender >= np.percentile(d_age_gender, 75))]/100, 
# #                   coop_total_gender_age[(d_gender_age == 1) * (d_age_gender >= np.percentile(d_age_gender, 75))]/500, 
# #                   r_gender_age[(d_gender_age == 1) * (d_age_gender >= np.percentile(d_age_gender, 75))]/200],
# #                   positions=[0.5,5.5,10.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))
# # bp2 = ax.boxplot([coop_oneshot_gender_age[(d_gender_age == 2) * (d_age_gender >= np.percentile(d_age_gender, 75))]/100, 
# #                   coop_total_gender_age[(d_gender_age == 2) * (d_age_gender >= np.percentile(d_age_gender, 75))]/500, 
# #                   r_gender_age[(d_gender_age == 2) * (d_age_gender >= np.percentile(d_age_gender, 75))]/200],
# #                   positions=[1.5,6.5,11.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C1"))
# # bp3 = ax.boxplot([coop_oneshot_gender_age[(d_gender_age == 1) * (d_age_gender <= np.percentile(d_age_gender, 25))]/100, 
# #                   coop_total_gender_age[(d_gender_age == 1) * (d_age_gender <= np.percentile(d_age_gender, 25))]/500, 
# #                   r_gender_age[(d_gender_age == 1) * (d_age_gender <= np.percentile(d_age_gender, 25))]/200],
# #                   positions=[2.5,7.5,12.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))
# # bp4 = ax.boxplot([coop_oneshot_gender_age[(d_gender_age == 2) * (d_age_gender <= np.percentile(d_age_gender, 25))]/100, 
# #                   coop_total_gender_age[(d_gender_age == 2) * (d_age_gender <= np.percentile(d_age_gender, 25))]/500, 
# #                   r_gender_age[(d_gender_age == 2) * (d_age_gender <= np.percentile(d_age_gender, 25))]/200],
# #                   positions=[3.5,8.5,13.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C3"))
# # plt.xticks([2, 7, 12])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
# #         ['Old, Male', 'Old, Female', 'Young, Male', 'Young, Female'],
# #         loc='upper right')

# # ax.set_xlim(0,15)
# # plt.savefig('box_new_hhll/age_gender.png', bbox_inches='tight', dpi = 300)



# # # Gender: Male = 1, Female = 2 and crt

# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([coop_oneshot_crt[(d_crt_solo >= np.percentile(d_crt_solo, 75)) * (d_gender_crt == 1)]/100, 
# #                   coop_total_crt[(d_crt_solo >= np.percentile(d_crt_solo, 75)) * (d_gender_crt == 1)]/500, 
# #                   r_crt[(d_crt_solo >= np.percentile(d_crt_solo, 75)) * (d_gender_crt == 1)]/200],
# #                   positions=[0.5,5.5,10.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))
# # bp2 = ax.boxplot([coop_oneshot_crt[(d_crt_solo >= np.percentile(d_crt_solo, 75)) * (d_gender_crt == 2)]/100, 
# #                   coop_total_crt[(d_crt_solo >= np.percentile(d_crt_solo, 75)) * (d_gender_crt == 2)]/500, 
# #                   r_crt[(d_crt_solo >= np.percentile(d_crt_solo, 75)) * (d_gender_crt == 2)]/200],
# #                   positions=[1.5,6.5,11.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))
# # bp3 = ax.boxplot([coop_oneshot_crt[(d_crt_solo <= np.percentile(d_crt_solo, 25)) * (d_gender_crt == 1)]/100, 
# #                   coop_total_crt[(d_crt_solo <= np.percentile(d_crt_solo, 25)) * (d_gender_crt == 1)]/500, 
# #                   r_crt[(d_crt_solo <= np.percentile(d_crt_solo, 25)) * (d_gender_crt == 1)]/200],
# #                   positions=[2.5,7.5,12.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C1"))
# # bp4 = ax.boxplot([coop_oneshot_crt[(d_crt_solo <= np.percentile(d_crt_solo, 25)) * (d_gender_crt == 2)]/100, 
# #                   coop_total_crt[(d_crt_solo <= np.percentile(d_crt_solo, 25)) * (d_gender_crt == 2)]/500, 
# #                   r_crt[(d_crt_solo <= np.percentile(d_crt_solo, 25)) * (d_gender_crt == 2)]/200],
# #                   positions=[3.5,8.5,13.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C3"))
# # plt.xticks([2, 7, 12])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
# #         ['Male, High CRT', 'Female, High CRT', 'Male, Low CRT', 'Female, Low CRT'],
# #         loc='upper right')

# # ax.set_xlim(0,15)
# # plt.savefig('box_new_hhll/gender_crt.png', bbox_inches='tight', dpi = 300)

# fig, ax = plt.subplots()
# bp1 = ax.boxplot([coop_total_crt[(d_crt_solo == 0) * (d_gender_crt == 1)]/500,
#                 coop_total_crt[(d_crt_solo == 1) * (d_gender_crt == 1)]/500, 
#                 coop_total_crt[(d_crt_solo == 2) * (d_gender_crt == 1)]/500,
#                 coop_total_crt[(d_crt_solo == 3) * (d_gender_crt == 1)]/500],
#                   positions=[1.75, 3.75, 5.75, 7.75], notch=True, widths=0.25, labels=['0', '1', '2', '3'], 
#                  patch_artist=True, boxprops=dict(facecolor="C0"))
# bp2 = ax.boxplot([coop_total_crt[(d_crt_solo == 0) * (d_gender_crt == 2)]/500,
#                 coop_total_crt[(d_crt_solo == 1) * (d_gender_crt == 2)]/500, 
#                 coop_total_crt[(d_crt_solo == 2) * (d_gender_crt == 2)]/500,
#                 coop_total_crt[(d_crt_solo == 3) * (d_gender_crt == 2)]/500],
#                   positions=[2.25, 4.25, 6.25, 8.25], notch=True, widths=0.25, labels=['0', '1', '2', '3'], 
#                  patch_artist=True, boxprops=dict(facecolor="C1"))
# plt.xticks([2, 4, 6, 8])
# plt.xlabel("CRT Score")
# plt.xlabel("C")
# ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ['Male', 'Female'], 
#           loc='upper right')
# ax.set_xlim(1,9)
# plt.show()

# p0_crt_low_male = p0_crt[(d_crt_solo == 0) * (d_gender_crt == 1)]
# p0_crt_low_female = p0_crt[(d_crt_solo == 0) * (d_gender_crt == 2)]
# n1 = len(p0_crt_low_male)
# u1 = np.mean(p0_crt_low_male)
# n2 = len(p0_crt_low_female)
# u2 = np.mean(p0_crt_low_female)
# s1, s2 = np.var(p0_crt_low_male, ddof=1), np.var(p0_crt_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("crt low male female d p0:", d)

# p11_crt_low_male = p11_crt[(d_crt_solo == 0) * (d_gender_crt == 1)]
# p11_crt_low_female = p11_crt[(d_crt_solo == 0) * (d_gender_crt == 2)]
# n1 = len(p11_crt_low_male)
# u1 = np.mean(p11_crt_low_male)
# n2 = len(p11_crt_low_female)
# u2 = np.mean(p11_crt_low_female)
# s1, s2 = np.var(p11_crt_low_male, ddof=1), np.var(p11_crt_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("crt low male female d p11:", d)

# p10_crt_low_male = p10_crt[(d_crt_solo == 0) * (d_gender_crt == 1)]
# p10_crt_low_female = p10_crt[(d_crt_solo == 0) * (d_gender_crt == 2)]
# n1 = len(p10_crt_low_male)
# u1 = np.mean(p10_crt_low_male)
# n2 = len(p10_crt_low_female)
# u2 = np.mean(p10_crt_low_female)
# s1, s2 = np.var(p10_crt_low_male, ddof=1), np.var(p10_crt_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("crt low male female d p10:", d)

# p01_crt_low_male = p01_crt[(d_crt_solo == 0) * (d_gender_crt == 1)]
# p01_crt_low_female = p01_crt[(d_crt_solo == 0) * (d_gender_crt == 2)]
# n1 = len(p01_crt_low_male)
# u1 = np.mean(p01_crt_low_male)
# n2 = len(p01_crt_low_female)
# u2 = np.mean(p01_crt_low_female)
# s1, s2 = np.var(p01_crt_low_male, ddof=1), np.var(p01_crt_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("crt low male female d p01:", d)

# p00_crt_low_male = p00_crt[(d_crt_solo == 0) * (d_gender_crt == 1)]
# p00_crt_low_female = p00_crt[(d_crt_solo == 0) * (d_gender_crt == 2)]
# n1 = len(p00_crt_low_male)
# u1 = np.mean(p00_crt_low_male)
# n2 = len(p00_crt_low_female)
# u2 = np.mean(p00_crt_low_female)
# s1, s2 = np.var(p00_crt_low_male, ddof=1), np.var(p00_crt_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("crt low male female d p00:", d)

# c0_crt_low_male = coop_oneshot_crt[(d_crt_solo == 0) * (d_gender_crt == 1)]
# c0_crt_low_female = coop_oneshot_crt[(d_crt_solo == 0) * (d_gender_crt == 2)]
# n1 = len(c0_crt_low_male)
# u1 = np.mean(c0_crt_low_male)
# n2 = len(c0_crt_low_female)
# u2 = np.mean(c0_crt_low_female)
# s1, s2 = np.var(c0_crt_low_male, ddof=1), np.var(c0_crt_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("crt low male female d c0:", d)

# c_crt_low_male = coop_total_crt[(d_crt_solo == 0) * (d_gender_crt == 1)]
# c_crt_low_female = coop_total_crt[(d_crt_solo == 0) * (d_gender_crt == 2)]
# n1 = len(c_crt_low_male)
# u1 = np.mean(c_crt_low_male)
# n2 = len(c_crt_low_female)
# u2 = np.mean(c_crt_low_female)
# s1, s2 = np.var(c_crt_low_male, ddof=1), np.var(c_crt_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("crt low male female d c:", d)

# r_crt_low_male = r_crt[(d_crt_solo == 0) * (d_gender_crt == 1)]
# r_crt_low_female = r_crt[(d_crt_solo == 0) * (d_gender_crt == 2)]
# n1 = len(r_crt_low_male)
# u1 = np.mean(r_crt_low_male)
# n2 = len(r_crt_low_female)
# u2 = np.mean(r_crt_low_female)
# s1, s2 = np.var(r_crt_low_male, ddof=1), np.var(r_crt_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("crt low male female d r:", d)
# print()
# print()

# p0_crt_high_male = p0_crt[(d_crt_solo == 3) * (d_gender_crt == 1)]
# p0_crt_high_female = p0_crt[(d_crt_solo == 3) * (d_gender_crt == 2)]
# n1 = len(p0_crt_high_male)
# u1 = np.mean(p0_crt_high_male)
# n2 = len(p0_crt_high_female)
# u2 = np.mean(p0_crt_high_female)
# s1, s2 = np.var(p0_crt_high_male, ddof=1), np.var(p0_crt_high_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("crt high male female d p0:", d)

# p11_crt_high_male = p11_crt[(d_crt_solo == 3) * (d_gender_crt == 1)]
# p11_crt_high_female = p11_crt[(d_crt_solo == 3) * (d_gender_crt == 2)]
# n1 = len(p11_crt_high_male)
# u1 = np.mean(p11_crt_high_male)
# n2 = len(p11_crt_high_female)
# u2 = np.mean(p11_crt_high_female)
# s1, s2 = np.var(p11_crt_high_male, ddof=1), np.var(p11_crt_high_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("crt high male female d p11:", d)

# p10_crt_high_male = p10_crt[(d_crt_solo == 3) * (d_gender_crt == 1)]
# p10_crt_high_female = p10_crt[(d_crt_solo == 3) * (d_gender_crt == 2)]
# n1 = len(p10_crt_high_male)
# u1 = np.mean(p10_crt_high_male)
# n2 = len(p10_crt_high_female)
# u2 = np.mean(p10_crt_high_female)
# s1, s2 = np.var(p10_crt_high_male, ddof=1), np.var(p10_crt_high_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("crt high male female d p10:", d)

# p01_crt_high_male = p01_crt[(d_crt_solo == 3) * (d_gender_crt == 1)]
# p01_crt_high_female = p01_crt[(d_crt_solo == 3) * (d_gender_crt == 2)]
# n1 = len(p01_crt_high_male)
# u1 = np.mean(p01_crt_high_male)
# n2 = len(p01_crt_high_female)
# u2 = np.mean(p01_crt_high_female)
# s1, s2 = np.var(p01_crt_high_male, ddof=1), np.var(p01_crt_high_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("crt high male female d p01:", d)

# p00_crt_high_male = p00_crt[(d_crt_solo == 3) * (d_gender_crt == 1)]
# p00_crt_high_female = p00_crt[(d_crt_solo == 3) * (d_gender_crt == 2)]
# n1 = len(p00_crt_high_male)
# u1 = np.mean(p00_crt_high_male)
# n2 = len(p00_crt_high_female)
# u2 = np.mean(p00_crt_high_female)
# s1, s2 = np.var(p00_crt_high_male, ddof=1), np.var(p00_crt_high_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("crt high male female d p00:", d)

# c0_crt_high_male = coop_oneshot_crt[(d_crt_solo == 3) * (d_gender_crt == 1)]
# c0_crt_high_female = coop_oneshot_crt[(d_crt_solo == 3) * (d_gender_crt == 2)]
# n1 = len(c0_crt_high_male)
# u1 = np.mean(c0_crt_high_male)
# n2 = len(c0_crt_high_female)
# u2 = np.mean(c0_crt_high_female)
# s1, s2 = np.var(c0_crt_high_male, ddof=1), np.var(c0_crt_high_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("crt high male female d c0:", d)

# c_crt_high_male = coop_total_crt[(d_crt_solo == 3) * (d_gender_crt == 1)]
# c_crt_high_female = coop_total_crt[(d_crt_solo == 3) * (d_gender_crt == 2)]
# n1 = len(c_crt_high_male)
# u1 = np.mean(c_crt_high_male)
# n2 = len(c_crt_high_female)
# u2 = np.mean(c_crt_high_female)
# s1, s2 = np.var(c_crt_high_male, ddof=1), np.var(c_crt_high_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("crt high male female d c:", d)

# r_crt_high_male = r_crt[(d_crt_solo == 3) * (d_gender_crt == 1)]
# r_crt_high_female = r_crt[(d_crt_solo == 3) * (d_gender_crt == 2)]
# n1 = len(r_crt_high_male)
# u1 = np.mean(r_crt_high_male)
# n2 = len(r_crt_high_female)
# u2 = np.mean(r_crt_high_female)
# s1, s2 = np.var(r_crt_high_male, ddof=1), np.var(r_crt_high_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("crt high male female d r:", d)

# print()
# print()

# c0_crt_high_male = coop_oneshot_crt[(d_crt_solo == 3) * (d_gender_crt == 1)]
# c0_crt_low_male = coop_oneshot_crt[(d_crt_solo == 0) * (d_gender_crt == 1)]
# c0_crt_mid_male = coop_oneshot_crt[((d_crt_solo == 1) + (d_crt_solo == 2)) * (d_gender_crt == 1)]
# n1 = len(c0_crt_high_male)
# u1 = np.mean(c0_crt_high_male)
# n2 = len(c0_crt_low_male)
# u2 = np.mean(c0_crt_low_male)
# s1, s2 = np.var(c0_crt_high_male, ddof=1), np.var(c0_crt_low_male, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len high male: ", n1)
# print("len low male: ", n2)
# print("len total male: ", n1 + n2 + len(c0_crt_mid_male))
# print("male crt high low d c0:", d)

# c_crt_high_male = coop_total_crt[(d_crt_solo == 3) * (d_gender_crt == 1)]
# c_crt_low_male = coop_total_crt[(d_crt_solo == 0) * (d_gender_crt == 1)]
# c_crt_mid_male = coop_total_crt[((d_crt_solo == 1) + (d_crt_solo == 2)) * (d_gender_crt == 1)]
# n1 = len(c_crt_high_male)
# u1 = np.mean(c_crt_high_male)
# n2 = len(c_crt_low_male)
# u2 = np.mean(c_crt_low_male)
# s1, s2 = np.var(c_crt_high_male, ddof=1), np.var(c_crt_low_male, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len crt high: ", n1)
# print("len crt low: ", n2)
# print("len crt mid: ", n1 + n2 + len(c_crt_mid_male))
# print("male crt high low d c:", d)

# r_crt_high_male = r_crt[(d_crt_solo == 3) * (d_gender_crt == 1)]
# r_crt_low_male = r_crt[(d_crt_solo == 0) * (d_gender_crt == 1)]
# r_crt_mid_male = r_crt[((d_crt_solo == 1) + (d_crt_solo == 2)) * (d_gender_crt == 1)]
# n1 = len(r_crt_high_male)
# u1 = np.mean(r_crt_high_male)
# n2 = len(r_crt_low_male)
# u2 = np.mean(r_crt_low_male)
# s1, s2 = np.var(r_crt_high_male, ddof=1), np.var(r_crt_low_male, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len high male: ", n1)
# print("len low male: ", n2)
# print("len total male: ", n1 + n2 + len(r_crt_mid_male))
# print("male crt high low d r:", d)
# print()
# print()

# c0_crt_high_female = coop_oneshot_crt[(d_crt_solo == 3) * (d_gender_crt == 2)]
# c0_crt_low_female = coop_oneshot_crt[(d_crt_solo == 0) * (d_gender_crt == 2)]
# c0_crt_mid_female = coop_oneshot_crt[((d_crt_solo == 1) + (d_crt_solo == 2)) * (d_gender_crt == 2)]
# n1 = len(c0_crt_high_female)
# u1 = np.mean(c0_crt_high_female)
# n2 = len(c0_crt_low_female)
# u2 = np.mean(c0_crt_low_female)
# s1, s2 = np.var(c0_crt_high_female, ddof=1), np.var(c0_crt_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len high female: ", n1)
# print("len low female: ", n2)
# print("len total female: ", n1 + n2 + len(c0_crt_mid_female))
# print("female crt high low d c0:", d)

# c_crt_high_female = coop_total_crt[(d_crt_solo == 3) * (d_gender_crt == 2)]
# c_crt_low_female = coop_total_crt[(d_crt_solo == 0) * (d_gender_crt == 2)]
# c_crt_mid_female = coop_total_crt[((d_crt_solo == 1) + (d_crt_solo == 2)) * (d_gender_crt == 2)]
# n1 = len(c_crt_high_female)
# u1 = np.mean(c_crt_high_female)
# n2 = len(c_crt_low_female)
# u2 = np.mean(c_crt_low_female)
# s1, s2 = np.var(c_crt_high_female, ddof=1), np.var(c_crt_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len crt high: ", n1)
# print("len crt low: ", n2)
# print("len crt mid: ", n1 + n2 + len(c_crt_mid_female))
# print("female crt high low d c:", d)

# r_crt_high_female = r_crt[(d_crt_solo == 3) * (d_gender_crt == 2)]
# r_crt_low_female = r_crt[(d_crt_solo == 0) * (d_gender_crt == 2)]
# r_crt_mid_female = r_crt[((d_crt_solo == 1) + (d_crt_solo == 2)) * (d_gender_crt == 2)]
# n1 = len(r_crt_high_female)
# u1 = np.mean(r_crt_high_female)
# n2 = len(r_crt_low_female)
# u2 = np.mean(r_crt_low_female)
# s1, s2 = np.var(r_crt_high_female, ddof=1), np.var(r_crt_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len high female: ", n1)
# print("len low female: ", n2)
# print("len total female: ", n1 + n2 + len(r_crt_mid_female))
# print("female crt high low d r:", d)
# print()
# print()
# print("len total d_gender_crt:", len(d_gender_crt))

# ########################later
# # ttest_gender = stats.ttest_ind(p0_crt_low_male, d_icrt_solo, equal_var=False)
# # print("crt p0:", ttest_gender)

# # ttest_gender = stats.ttest_ind(p11_crt_low_male, d_icrt_solo, equal_var=False)
# # print("crt p11:", ttest_gender)

# # ttest_gender = stats.ttest_ind(p10_crt_low_male, d_icrt_solo, equal_var=False)
# # print("crt p10:", ttest_gender)

# # ttest_gender = stats.ttest_ind(p01_crt_low_male, d_icrt_solo, equal_var=False)
# # print("icrt p01:", ttest_gender)

# # ttest_gender = stats.ttest_ind(p00_crt_low_male, d_icrt_solo, equal_var=False)
# # print("icrt p00:", ttest_gender)


# # Race: white = 1, non-white = 2 and crt
# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([coop_oneshot_crt[(d_crt_race >= np.percentile(d_crt_race, 75)) * (d_race_crt == 1)]/100, 
# #                   coop_total_crt[(d_crt_race >= np.percentile(d_crt_race, 75)) * (d_race_crt == 1)]/500, 
# #                   r_crt[(d_crt_race >= np.percentile(d_crt_race, 75)) * (d_race_crt == 1)]/200],
# #                   positions=[0.5,5.5,10.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))

# # bp2 = ax.boxplot([coop_oneshot_crt[(d_crt_race >= np.percentile(d_crt_race, 75)) * (d_race_crt == 2)]/100, 
# #                   coop_total_crt[(d_crt_race >= np.percentile(d_crt_race, 75)) * (d_race_crt == 2)]/500, 
# #                   r_crt[(d_crt_race >= np.percentile(d_crt_race, 75)) * (d_race_crt == 2)]/200],
# #                   positions=[1.5,6.5,11.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))

# # bp3 = ax.boxplot([coop_oneshot_crt[(d_crt_race <= np.percentile(d_crt_race, 25)) * (d_race_crt == 1)]/100, 
# #                   coop_total_crt[(d_crt_race <= np.percentile(d_crt_race, 25)) * (d_race_crt == 1)]/500, 
# #                   r_crt[(d_crt_race <= np.percentile(d_crt_race, 25)) * (d_race_crt == 1)]/200],
# #                   positions=[2.5,7.5,12.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C1"))

# # bp4 = ax.boxplot([coop_oneshot_crt[(d_crt_race <= np.percentile(d_crt_race, 25)) * (d_race_crt == 2)]/100, 
# #                   coop_total_crt[(d_crt_race <= np.percentile(d_crt_race, 25)) * (d_race_crt == 2)]/500, 
# #                   r_crt[(d_crt_race <= np.percentile(d_crt_race, 25)) * (d_race_crt == 2)]/200],
# #                   positions=[3.5,8.5,13.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C3"))
# # plt.xticks([2, 7, 12])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
# #         ['White, High CRT', 'Non-White, High CRT', 'White, Low CRT', 'Non-White, Low CRT'],
# #         loc='upper right')

# # ax.set_xlim(0,15)
# # plt.savefig('box_new_hhll/race_crt.png', bbox_inches='tight', dpi = 300)

# p0_crt_low_white = p0_crt[(d_crt_solo == 0) * (d_race_crt == 1)]
# p0_crt_low_nonwhite = p0_crt[(d_crt_solo == 0) * (d_race_crt == 2)]
# n1 = len(p0_crt_low_white)
# u1 = np.mean(p0_crt_low_white)
# n2 = len(p0_crt_low_nonwhite)
# u2 = np.mean(p0_crt_low_nonwhite)
# s1, s2 = np.var(p0_crt_low_white, ddof=1), np.var(p0_crt_low_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("crt low white nonwhite d p0:", d)

# p11_crt_low_white = p11_crt[(d_crt_solo == 0) * (d_race_crt == 1)]
# p11_crt_low_nonwhite = p11_crt[(d_crt_solo == 0) * (d_race_crt == 2)]
# n1 = len(p11_crt_low_white)
# u1 = np.mean(p11_crt_low_white)
# n2 = len(p11_crt_low_nonwhite)
# u2 = np.mean(p11_crt_low_nonwhite)
# s1, s2 = np.var(p11_crt_low_white, ddof=1), np.var(p11_crt_low_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("crt low white nonwhite d p11:", d)

# p10_crt_low_white = p10_crt[(d_crt_solo == 0) * (d_race_crt == 1)]
# p10_crt_low_nonwhite = p10_crt[(d_crt_solo == 0) * (d_race_crt == 2)]
# n1 = len(p10_crt_low_white)
# u1 = np.mean(p10_crt_low_white)
# n2 = len(p10_crt_low_nonwhite)
# u2 = np.mean(p10_crt_low_nonwhite)
# s1, s2 = np.var(p10_crt_low_white, ddof=1), np.var(p10_crt_low_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("crt low white nonwhite d p10:", d)

# p01_crt_low_white = p01_crt[(d_crt_solo == 0) * (d_race_crt == 1)]
# p01_crt_low_nonwhite = p01_crt[(d_crt_solo == 0) * (d_race_crt == 2)]
# n1 = len(p01_crt_low_white)
# u1 = np.mean(p01_crt_low_white)
# n2 = len(p01_crt_low_nonwhite)
# u2 = np.mean(p01_crt_low_nonwhite)
# s1, s2 = np.var(p01_crt_low_white, ddof=1), np.var(p01_crt_low_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("crt low white nonwhite d p01:", d)

# p00_crt_low_white = p00_crt[(d_crt_solo == 0) * (d_race_crt == 1)]
# p00_crt_low_nonwhite = p00_crt[(d_crt_solo == 0) * (d_race_crt == 2)]
# n1 = len(p00_crt_low_white)
# u1 = np.mean(p00_crt_low_white)
# n2 = len(p00_crt_low_nonwhite)
# u2 = np.mean(p00_crt_low_nonwhite)
# s1, s2 = np.var(p00_crt_low_white, ddof=1), np.var(p00_crt_low_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("crt low white nonwhite d p00:", d)

# c0_crt_high_white = coop_oneshot_crt[(d_crt_solo == 0) * (d_race_crt == 1)]
# c0_crt_high_nonwhite = coop_oneshot_crt[(d_crt_solo == 0) * (d_race_crt == 2)]
# n1 = len(c0_crt_high_white)
# u1 = np.mean(c0_crt_high_white)
# n2 = len(c0_crt_high_nonwhite)
# u2 = np.mean(c0_crt_high_nonwhite)
# s1, s2 = np.var(c0_crt_high_white, ddof=1), np.var(c0_crt_high_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("crt high white nonwhite d c0:", d)

# c_crt_high_white = coop_total_crt[(d_crt_solo == 0) * (d_race_crt == 1)]
# c_crt_high_nonwhite = coop_total_crt[(d_crt_solo == 0) * (d_race_crt == 2)]
# n1 = len(c_crt_high_white)
# u1 = np.mean(c_crt_high_white)
# n2 = len(c_crt_high_nonwhite)
# u2 = np.mean(c_crt_high_nonwhite)
# s1, s2 = np.var(c_crt_high_white, ddof=1), np.var(c_crt_high_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("crt high white nonwhite d c:", d)

# r_crt_high_white = r_crt[(d_crt_solo == 0) * (d_race_crt == 1)]
# r_crt_high_nonwhite = r_crt[(d_crt_solo == 0) * (d_race_crt == 2)]
# n1 = len(r_crt_high_white)
# u1 = np.mean(r_crt_high_white)
# n2 = len(r_crt_high_nonwhite)
# u2 = np.mean(r_crt_high_nonwhite)
# s1, s2 = np.var(r_crt_high_white, ddof=1), np.var(r_crt_high_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("crt high white nonwhite d r:", d)
# print()
# print()

# p0_crt_high_white = p0_crt[(d_crt_solo == 3) * (d_race_crt == 1)]
# p0_crt_high_nonwhite = p0_crt[(d_crt_solo == 3) * (d_race_crt == 2)]
# n1 = len(p0_crt_high_white)
# u1 = np.mean(p0_crt_high_white)
# n2 = len(p0_crt_high_nonwhite)
# u2 = np.mean(p0_crt_high_nonwhite)
# s1, s2 = np.var(p0_crt_high_white, ddof=1), np.var(p0_crt_high_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("crt high white nonwhite d p0:", d)

# p11_crt_high_white = p11_crt[(d_crt_solo == 3) * (d_race_crt == 1)]
# p11_crt_high_nonwhite = p11_crt[(d_crt_solo == 3) * (d_race_crt == 2)]
# n1 = len(p11_crt_high_white)
# u1 = np.mean(p11_crt_high_white)
# n2 = len(p11_crt_high_nonwhite)
# u2 = np.mean(p11_crt_high_nonwhite)
# s1, s2 = np.var(p11_crt_high_white, ddof=1), np.var(p11_crt_high_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("crt high white nonwhite d p11:", d)

# p10_crt_high_white = p10_crt[(d_crt_solo == 3) * (d_race_crt == 1)]
# p10_crt_high_nonwhite = p10_crt[(d_crt_solo == 3) * (d_race_crt == 2)]
# n1 = len(p10_crt_high_white)
# u1 = np.mean(p10_crt_high_white)
# n2 = len(p10_crt_high_nonwhite)
# u2 = np.mean(p10_crt_high_nonwhite)
# s1, s2 = np.var(p10_crt_high_white, ddof=1), np.var(p10_crt_high_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("crt high white nonwhite d p10:", d)

# p01_crt_high_white = p01_crt[(d_crt_solo == 3) * (d_race_crt == 1)]
# p01_crt_high_nonwhite = p01_crt[(d_crt_solo == 3) * (d_race_crt == 2)]
# n1 = len(p01_crt_high_white)
# u1 = np.mean(p01_crt_high_white)
# n2 = len(p01_crt_high_nonwhite)
# u2 = np.mean(p01_crt_high_nonwhite)
# s1, s2 = np.var(p01_crt_high_white, ddof=1), np.var(p01_crt_high_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("crt high white nonwhite d p01:", d)

# p00_crt_high_white = p00_crt[(d_crt_solo == 3) * (d_race_crt == 1)]
# p00_crt_high_nonwhite = p00_crt[(d_crt_solo == 3) * (d_race_crt == 2)]
# n1 = len(p00_crt_high_white)
# u1 = np.mean(p00_crt_high_white)
# n2 = len(p00_crt_high_nonwhite)
# u2 = np.mean(p00_crt_high_nonwhite)
# s1, s2 = np.var(p00_crt_high_white, ddof=1), np.var(p00_crt_high_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("crt high white nonwhite d p00:", d)

# c0_crt_high_white = coop_oneshot_crt[(d_crt_solo == 3) * (d_race_crt == 1)]
# c0_crt_high_nonwhite = coop_oneshot_crt[(d_crt_solo == 3) * (d_race_crt == 2)]
# n1 = len(c0_crt_high_white)
# u1 = np.mean(c0_crt_high_white)
# n2 = len(c0_crt_high_nonwhite)
# u2 = np.mean(c0_crt_high_nonwhite)
# s1, s2 = np.var(c0_crt_high_white, ddof=1), np.var(c0_crt_high_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("crt high white nonwhite d c0:", d)

# c_crt_high_white = coop_total_crt[(d_crt_solo == 3) * (d_race_crt == 1)]
# c_crt_high_nonwhite = coop_total_crt[(d_crt_solo == 3) * (d_race_crt == 2)]
# n1 = len(c_crt_high_white)
# u1 = np.mean(c_crt_high_white)
# n2 = len(c_crt_high_nonwhite)
# u2 = np.mean(c_crt_high_nonwhite)
# s1, s2 = np.var(c_crt_high_white, ddof=1), np.var(c_crt_high_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("crt high white nonwhite d c:", d)

# r_crt_high_white = r_crt[(d_crt_solo == 3) * (d_race_crt == 1)]
# r_crt_high_nonwhite = r_crt[(d_crt_solo == 3) * (d_race_crt == 2)]
# n1 = len(r_crt_high_white)
# u1 = np.mean(r_crt_high_white)
# n2 = len(r_crt_high_nonwhite)
# u2 = np.mean(r_crt_high_nonwhite)
# s1, s2 = np.var(r_crt_high_white, ddof=1), np.var(r_crt_high_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("crt high white nonwhite d r:", d)
# print()
# print()

# c0_crt_high_white = coop_oneshot_crt[(d_crt_race == 3) * (d_race_crt == 1)]
# c0_crt_low_white = coop_oneshot_crt[(d_crt_race == 0) * (d_race_crt == 1)]
# c0_crt_mid_white = coop_oneshot_crt[((d_crt_race == 1) + (d_crt_race == 2)) * (d_race_crt == 1)]
# n1 = len(c0_crt_high_white)
# u1 = np.mean(c0_crt_high_white)
# n2 = len(c0_crt_low_white)
# u2 = np.mean(c0_crt_low_white)
# s1, s2 = np.var(c0_crt_high_white, ddof=1), np.var(c0_crt_low_white, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len high white: ", n1)
# print("len low white: ", n2)
# print("len total white: ", n1 + n2 + len(c0_crt_mid_white))
# print("white crt high low d c0:", d)

# c_crt_high_white = coop_total_crt[(d_crt_race == 3) * (d_race_crt == 1)]
# c_crt_low_white = coop_total_crt[(d_crt_race == 0) * (d_race_crt == 1)]
# c_crt_mid_white = coop_total_crt[((d_crt_race == 1) + (d_crt_race == 2)) * (d_race_crt == 1)]
# n1 = len(c_crt_high_white)
# u1 = np.mean(c_crt_high_white)
# n2 = len(c_crt_low_white)
# u2 = np.mean(c_crt_low_white)
# s1, s2 = np.var(c_crt_high_white, ddof=1), np.var(c_crt_low_white, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len crt high: ", n1)
# print("len crt low: ", n2)
# print("len crt total: ", n1 + n2 + len(c_crt_mid_white))
# print("white crt high low d c:", d)

# r_crt_high_white = r_crt[(d_crt_race == 3) * (d_race_crt == 1)]
# r_crt_low_white = r_crt[(d_crt_race == 0) * (d_race_crt == 1)]
# r_crt_mid_white = r_crt[((d_crt_race == 1) + (d_crt_race == 2)) * (d_race_crt == 1)]
# n1 = len(r_crt_high_white)
# u1 = np.mean(r_crt_high_white)
# n2 = len(r_crt_low_white)
# u2 = np.mean(r_crt_low_white)
# s1, s2 = np.var(r_crt_high_white, ddof=1), np.var(r_crt_low_white, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len high white: ", n1)
# print("len low white: ", n2)
# print("len total white: ", n1 + n2 + len(r_crt_mid_white))
# print("white crt high low d r:", d)
# print()
# print()

# c0_crt_high_nonwhite = coop_oneshot_crt[(d_crt_race == 3) * (d_race_crt == 2)]
# c0_crt_low_nonwhite = coop_oneshot_crt[(d_crt_race == 0) * (d_race_crt == 2)]
# c0_crt_mid_nonwhite = coop_oneshot_crt[((d_crt_race == 1) + (d_crt_race == 2)) * (d_race_crt == 2)]
# n1 = len(c0_crt_high_nonwhite)
# u1 = np.mean(c0_crt_high_nonwhite)
# n2 = len(c0_crt_low_nonwhite)
# u2 = np.mean(c0_crt_low_nonwhite)
# s1, s2 = np.var(c0_crt_high_nonwhite, ddof=1), np.var(c0_crt_low_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len high nonwhite: ", n1)
# print("len low nonwhite: ", n2)
# print("len total nonwhite: ", n1 + n2 + len(c0_crt_mid_nonwhite))
# print("nonwhite crt high low d c0:", d)

# c_crt_high_nonwhite = coop_total_crt[(d_crt_race == 3) * (d_race_crt == 2)]
# c_crt_low_nonwhite = coop_total_crt[(d_crt_race == 0) * (d_race_crt == 2)]
# c_crt_mid_nonwhite = coop_total_crt[((d_crt_race == 1) + (d_crt_race == 2)) * (d_race_crt == 2)]
# n1 = len(c_crt_high_nonwhite)
# u1 = np.mean(c_crt_high_nonwhite)
# n2 = len(c_crt_low_nonwhite)
# u2 = np.mean(c_crt_low_nonwhite)
# s1, s2 = np.var(c_crt_high_nonwhite, ddof=1), np.var(c_crt_low_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len crt high: ", n1)
# print("len crt low: ", n2)
# print("len crt total: ", n1 + len(c_crt_mid_nonwhite) + n2)
# print("nonwhite crt high low d c:", d)

# r_crt_high_nonwhite = r_crt[(d_crt_race == 3) * (d_race_crt == 2)]
# r_crt_low_nonwhite = r_crt[(d_crt_race == 0) * (d_race_crt == 2)]
# r_crt_mid_nonwhite = r_crt[((d_crt_race == 1) + (d_crt_race == 2)) * (d_race_crt == 2)]
# n1 = len(r_crt_high_nonwhite)
# u1 = np.mean(r_crt_high_nonwhite)
# n2 = len(r_crt_low_nonwhite)
# u2 = np.mean(r_crt_low_nonwhite)
# s1, s2 = np.var(r_crt_high_nonwhite, ddof=1), np.var(r_crt_low_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len high nonwhite: ", n1)
# print("len low nonwhite: ", n2)
# print("len total nonwhite: ", n1 + n2 + len(r_crt_mid_nonwhite))
# print("nonwhite crt high low d r:", d)
# print("len total d_crt_race:", len(d_crt_race))
# print()
# print()
# # # Age CRT
# # coop_oneshot_crt_age = coop_oneshot[(d_crt == d_crt) * (d_age == d_age)]
# # coop_total_crt_age = coop_total[(d_crt == d_crt) * (d_age == d_age)]
# # r_crt_age = r[(d_crt == d_crt) * (d_age == d_age)]

# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([coop_oneshot_crt_age[(d_crt_age >= np.percentile(d_crt_age, 75)) * (d_age_crt >= np.percentile(d_age_crt, 75))]/100, 
# #                   coop_total_crt_age[(d_crt_age >= np.percentile(d_crt_age, 75)) * (d_age_crt >= np.percentile(d_age_crt, 75))]/500, 
# #                   r_crt_age[(d_crt_age >= np.percentile(d_crt_age, 75)) * (d_age_crt >= np.percentile(d_age_crt, 75))]/200],
# #                   positions=[0.5,5.5,10.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))
# # bp3 = ax.boxplot([coop_oneshot_crt_age[(d_crt_age <= np.percentile(d_crt_age, 25)) * (d_age_crt >= np.percentile(d_age_crt, 75))]/100, 
# #                   coop_total_crt_age[(d_crt_age <= np.percentile(d_crt_age, 25)) * (d_age_crt >= np.percentile(d_age_crt, 75))]/500, 
# #                   r_crt_age[(d_crt_age <= np.percentile(d_crt_age, 25)) * (d_age_crt >= np.percentile(d_age_crt, 75))]/200],
# #                   positions=[2.5,7.5,12.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C1"))
# # bp2 = ax.boxplot([coop_oneshot_crt_age[(d_crt_age >= np.percentile(d_crt_age, 75)) * (d_age_crt <= np.percentile(d_age_crt, 25))]/100, 
# #                   coop_total_crt_age[(d_crt_age >= np.percentile(d_crt_age, 75)) * (d_age_crt <= np.percentile(d_age_crt, 25))]/500, 
# #                   r_crt_age[(d_crt_age >= np.percentile(d_crt_age, 75)) * (d_age_crt <= np.percentile(d_age_crt, 25))]/200],
# #                   positions=[1.5,6.5,11.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))
# # bp4 = ax.boxplot([coop_oneshot_crt_age[(d_crt_age <= np.percentile(d_crt_age, 25)) * (d_age_crt <= np.percentile(d_age_crt, 25))]/100, 
# #                   coop_total_crt_age[(d_crt_age <= np.percentile(d_crt_age, 25)) * (d_age_crt <= np.percentile(d_age_crt, 25))]/500, 
# #                   r_crt_age[(d_crt_age <= np.percentile(d_crt_age, 25)) * (d_age_crt <= np.percentile(d_age_crt, 25))]/200],
# #                   positions=[3.5,8.5,13.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C3"))
# # plt.xticks([2, 7, 12])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
# #         ['Old, High CRT', 'Young, High CRT', 'Old, Low CRT', 'Young, Low CRT'],
# #         loc='upper right')

# # ax.set_xlim(0,15)
# # plt.savefig('box_new_hhll/age_crt.png', bbox_inches='tight', dpi = 300)
# # print(len(p0_crt), len(d_crt), len(d_age_crt))
# p0_crt_age = p0_crt[(d_age_crt == d_age_crt)]
# p11_crt_age = p11_crt[(d_age_crt == d_age_crt)]
# p10_crt_age = p10_crt[(d_age_crt == d_age_crt)]
# p01_crt_age = p01_crt[(d_age_crt == d_age_crt)]
# p00_crt_age = p00_crt[(d_age_crt == d_age_crt)]

# p0_crt_low_old = p0_crt_age[(d_crt_solo == 0) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# p0_crt_low_young = p0_crt_age[(d_crt_solo == 0) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# n1 = len(p0_crt_low_old)
# u1 = np.mean(p0_crt_low_old)
# n2 = len(p0_crt_low_young)
# u2 = np.mean(p0_crt_low_young)
# s1, s2 = np.var(p0_crt_low_old, ddof=1), np.var(p0_crt_low_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("crt low old young d p0:", d)

# p11_crt_low_old = p11_crt_age[(d_crt_solo == 0) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# p11_crt_low_young = p11_crt_age[(d_crt_solo == 0) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# n1 = len(p11_crt_low_old)
# u1 = np.mean(p11_crt_low_old)
# n2 = len(p11_crt_low_young)
# u2 = np.mean(p11_crt_low_young)
# s1, s2 = np.var(p11_crt_low_old, ddof=1), np.var(p11_crt_low_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("crt low old young d p11:", d)

# p10_crt_low_old = p10_crt_age[(d_crt_solo == 0) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# p10_crt_low_young = p10_crt_age[(d_crt_solo == 0) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# n1 = len(p10_crt_low_old)
# u1 = np.mean(p10_crt_low_old)
# n2 = len(p10_crt_low_young)
# u2 = np.mean(p10_crt_low_young)
# s1, s2 = np.var(p10_crt_low_old, ddof=1), np.var(p10_crt_low_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("crt low old young d p10:", d)

# p01_crt_low_old = p01_crt_age[(d_crt_solo == 0) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# p01_crt_low_young = p01_crt_age[(d_crt_solo == 0) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# n1 = len(p01_crt_low_old)
# u1 = np.mean(p01_crt_low_old)
# n2 = len(p01_crt_low_young)
# u2 = np.mean(p01_crt_low_young)
# s1, s2 = np.var(p01_crt_low_old, ddof=1), np.var(p01_crt_low_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("crt low old young d p01:", d)

# p00_crt_low_old = p00_crt_age[(d_crt_solo == 0) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# p00_crt_low_young = p00_crt_age[(d_crt_solo == 0) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# n1 = len(p00_crt_low_old)
# u1 = np.mean(p00_crt_low_old)
# n2 = len(p00_crt_low_young)
# u2 = np.mean(p00_crt_low_young)
# s1, s2 = np.var(p00_crt_low_old, ddof=1), np.var(p00_crt_low_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("crt low old young d p00:", d)

# c0_crt_low_young = coop_oneshot_crt[(d_crt_solo == 0) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# c0_crt_low_old = coop_oneshot_crt[(d_crt_solo == 0) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# n1 = len(c0_crt_low_young)
# u1 = np.mean(c0_crt_low_young)
# n2 = len(c0_crt_low_old)
# u2 = np.mean(c0_crt_low_old)
# s1, s2 = np.var(c0_crt_low_young, ddof=1), np.var(c0_crt_low_old, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len young: ", n1)
# print("len old: ", n2)
# print("crt low young old d c0:", d)

# c_crt_low_young = coop_total_crt[(d_crt_solo == 0) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# c_crt_low_old = coop_total_crt[(d_crt_solo == 0) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# n1 = len(c_crt_low_young)
# u1 = np.mean(c_crt_low_young)
# n2 = len(c_crt_low_old)
# u2 = np.mean(c_crt_low_old)
# s1, s2 = np.var(c_crt_low_young, ddof=1), np.var(c_crt_low_old, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len young: ", n1)
# print("len old: ", n2)
# print("crt low young old d c:", d)

# r_crt_low_young = r_crt[(d_crt_solo == 0) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# r_crt_low_old = r_crt[(d_crt_solo == 0) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# n1 = len(r_crt_low_young)
# u1 = np.mean(r_crt_low_young)
# n2 = len(r_crt_low_old)
# u2 = np.mean(r_crt_low_old)
# s1, s2 = np.var(r_crt_low_young, ddof=1), np.var(r_crt_low_old, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len young: ", n1)
# print("len old: ", n2)
# print("crt low young old d r:", d)
# print()
# print()

# p0_crt_high_old = p0_crt_age[(d_crt_solo == 3) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# p0_crt_high_young = p0_crt_age[(d_crt_solo == 3) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# n1 = len(p0_crt_high_old)
# u1 = np.mean(p0_crt_high_old)
# n2 = len(p0_crt_high_young)
# u2 = np.mean(p0_crt_high_young)
# s1, s2 = np.var(p0_crt_high_old, ddof=1), np.var(p0_crt_high_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("crt high old young d p0:", d)

# p11_crt_high_old = p11_crt_age[(d_crt_solo == 3) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# p11_crt_high_young = p11_crt_age[(d_crt_solo == 3) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# n1 = len(p11_crt_high_old)
# u1 = np.mean(p11_crt_high_old)
# n2 = len(p11_crt_high_young)
# u2 = np.mean(p11_crt_high_young)
# s1, s2 = np.var(p11_crt_high_old, ddof=1), np.var(p11_crt_high_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("crt high old young d p11:", d)

# p10_crt_high_old = p10_crt_age[(d_crt_solo == 3) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# p10_crt_high_young = p10_crt_age[(d_crt_solo == 3) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# n1 = len(p10_crt_high_old)
# u1 = np.mean(p10_crt_high_old)
# n2 = len(p10_crt_high_young)
# u2 = np.mean(p10_crt_high_young)
# s1, s2 = np.var(p10_crt_high_old, ddof=1), np.var(p10_crt_high_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("crt high old young d p10:", d)

# p01_crt_high_old = p01_crt_age[(d_crt_solo == 3) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# p01_crt_high_young = p01_crt_age[(d_crt_solo == 3) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# n1 = len(p01_crt_high_old)
# u1 = np.mean(p01_crt_high_old)
# n2 = len(p01_crt_high_young)
# u2 = np.mean(p01_crt_high_young)
# s1, s2 = np.var(p01_crt_high_old, ddof=1), np.var(p01_crt_high_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("crt high old young d p01:", d)

# p00_crt_high_old = p00_crt_age[(d_crt_solo == 3) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# p00_crt_high_young = p00_crt_age[(d_crt_solo == 3) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# n1 = len(p00_crt_high_old)
# u1 = np.mean(p00_crt_high_old)
# n2 = len(p00_crt_high_young)
# u2 = np.mean(p00_crt_high_young)
# s1, s2 = np.var(p00_crt_high_old, ddof=1), np.var(p00_crt_high_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("crt high old young d p00:", d)

# c0_crt_high_young = coop_oneshot_crt[(d_crt_solo == 3) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# c0_crt_high_old = coop_oneshot_crt[(d_crt_solo == 3) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# n1 = len(c0_crt_high_young)
# u1 = np.mean(c0_crt_high_young)
# n2 = len(c0_crt_high_old)
# u2 = np.mean(c0_crt_high_old)
# s1, s2 = np.var(c0_crt_high_young, ddof=1), np.var(c0_crt_high_old, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len young: ", n1)
# print("len old: ", n2)
# print("crt high young old d c0:", d)

# c_crt_high_young = coop_total_crt[(d_crt_solo == 3) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# c_crt_high_old = coop_total_crt[(d_crt_solo == 3) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# n1 = len(c_crt_high_young)
# u1 = np.mean(c_crt_high_young)
# n2 = len(c_crt_high_old)
# u2 = np.mean(c_crt_high_old)
# s1, s2 = np.var(c_crt_high_young, ddof=1), np.var(c_crt_high_old, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len young: ", n1)
# print("len old: ", n2)
# print("crt high young old d c:", d)

# r_crt_high_young = r_crt[(d_crt_solo == 3) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# r_crt_high_old = r_crt[(d_crt_solo == 3) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# n1 = len(r_crt_high_young)
# u1 = np.mean(r_crt_high_young)
# n2 = len(r_crt_high_old)
# u2 = np.mean(r_crt_high_old)
# s1, s2 = np.var(r_crt_high_young, ddof=1), np.var(r_crt_high_old, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len young: ", n1)
# print("len old: ", n2)
# print("crt high young old d r:", d)
# print()
# print()

# c0_crt_high_old = coop_oneshot_crt[(d_crt_age == 3) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# c0_crt_low_old = coop_oneshot_crt[(d_crt_age == 0) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# c0_crt_mid_old = coop_oneshot_crt[((d_crt_age == 1) + (d_crt_age == 2)) *
#                          (d_age_crt >= np.percentile(d_age_crt, 75))]
# n1 = len(c0_crt_high_old)
# u1 = np.mean(c0_crt_high_old)
# n2 = len(c0_crt_low_old)
# u2 = np.mean(c0_crt_low_old)
# s1, s2 = np.var(c0_crt_high_old, ddof=1), np.var(c0_crt_low_old, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len old: ", n1)
# print("len old: ", n2)
# print("len old: ", n1 + n2 + len(c0_crt_mid_old))
# print("old crt high low d c0:", d)

# c_crt_high_old = coop_total_crt[(d_crt_age == 3) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# c_crt_low_old = coop_total_crt[(d_crt_age == 0) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# c_crt_mid_old = coop_total_crt[((d_crt_age == 1) + (d_crt_age == 2)) *
#                          (d_age_crt >= np.percentile(d_age_crt, 75))]
# n1 = len(c_crt_high_old)
# u1 = np.mean(c_crt_high_old)
# n2 = len(c_crt_low_old)
# u2 = np.mean(c_crt_low_old)
# s1, s2 = np.var(c_crt_high_old, ddof=1), np.var(c_crt_low_old, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len crt high: ", n1)
# print("len crt low: ", n2)
# print("len crt total: ", n1 + n2 + len(c_crt_mid_old))
# print("old crt high low d c:", d)

# r_crt_high_old = r_crt[(d_crt_age == 3) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# r_crt_low_old = r_crt[(d_crt_age == 0) * (d_age_crt >= np.percentile(d_age_crt, 75))]
# r_crt_mid_old = r_crt[((d_crt_age == 1) + (d_crt_age == 2)) *
#                          (d_age_crt >= np.percentile(d_age_crt, 75))]
# n1 = len(r_crt_high_old)
# u1 = np.mean(r_crt_high_old)
# n2 = len(r_crt_low_old)
# u2 = np.mean(r_crt_low_old)
# s1, s2 = np.var(r_crt_high_old, ddof=1), np.var(r_crt_low_old, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len high old: ", n1)
# print("len low old: ", n2)
# print("len total old: ", n1 + n2 + len(r_crt_mid_old))
# print("old crt high low d r:", d)
# print()
# print()

# c0_crt_high_young = coop_oneshot_crt[(d_crt_age == 3) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# c0_crt_low_young = coop_oneshot_crt[(d_crt_age == 0) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# c0_crt_mid_young = coop_oneshot_crt[((d_crt_age == 1) + (d_crt_age == 2)) *
#                          (d_age_crt <= np.percentile(d_age_crt, 25))]
# n1 = len(c0_crt_high_young)
# u1 = np.mean(c0_crt_high_young)
# n2 = len(c0_crt_low_young)
# u2 = np.mean(c0_crt_low_young)
# s1, s2 = np.var(c0_crt_high_young, ddof=1), np.var(c0_crt_low_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len high young: ", n1)
# print("len low young: ", n2)
# print("len total young: ", n1 + n2 + len(c0_crt_mid_young))
# print("young crt high low d c0:", d)

# c_crt_high_young = coop_total_crt[(d_crt_age == 3) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# c_crt_low_young = coop_total_crt[(d_crt_age == 0) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# c_crt_mid_young = coop_total_crt[((d_crt_age == 1) + (d_crt_age == 2)) *
#                          (d_age_crt <= np.percentile(d_age_crt, 25))]
# n1 = len(c_crt_high_young)
# u1 = np.mean(c_crt_high_young)
# n2 = len(c_crt_low_young)
# u2 = np.mean(c_crt_low_young)
# s1, s2 = np.var(c_crt_high_young, ddof=1), np.var(c_crt_low_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len crt high: ", n1)
# print("len crt low: ", n2)
# print("len crt total: ", n1 + n2 + len(c_crt_mid_young))
# print("young crt high low d c:", d)

# r_crt_high_young = r_crt[(d_crt_age == 3) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# r_crt_low_young = r_crt[(d_crt_age == 0) * (d_age_crt <= np.percentile(d_age_crt, 25))]
# r_crt_mid_young = r_crt[((d_crt_age == 1) + (d_crt_age == 2)) *
#                          (d_age_crt <= np.percentile(d_age_crt, 25))]
# n1 = len(r_crt_high_young)
# u1 = np.mean(r_crt_high_young)
# n2 = len(r_crt_low_young)
# u2 = np.mean(r_crt_low_young)
# s1, s2 = np.var(r_crt_high_young, ddof=1), np.var(r_crt_low_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len high young: ", n1)
# print("len low young: ", n2)
# print("len total young: ", n1 + n2 + len(r_crt_mid_young))
# print("young crt high low d r:", d)
# print("len total d_crt_age:", len(d_crt_age))
# print()
# print()
# # # trust CRT
# # coop_oneshot_crt_trust = coop_oneshot[(d_crt == d_crt) * (d_trust == d_trust)]
# # coop_total_crt_trust = coop_total[(d_crt == d_crt) * (d_trust == d_trust)]
# # r_crt_trust = r[(d_crt == d_crt) * (d_trust == d_trust)]
# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([coop_oneshot_crt_trust[(d_crt_trust >= np.percentile(d_crt_trust, 75)) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]/100, 
# #                   coop_total_crt_trust[(d_crt_trust >= np.percentile(d_crt_trust, 75)) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]/500, 
# #                   r_crt_trust[(d_crt_trust >= np.percentile(d_crt_trust, 75)) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]/200],
# #                   positions=[0.5,5.5,10.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))
# # bp3 = ax.boxplot([coop_oneshot_crt_trust[(d_crt_trust <= np.percentile(d_crt_trust, 25)) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]/100, 
# #                   coop_total_crt_trust[(d_crt_trust <= np.percentile(d_crt_trust, 25)) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]/500, 
# #                   r_crt_trust[(d_crt_trust <= np.percentile(d_crt_trust, 25)) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]/200],
# #                   positions=[2.5,7.5,12.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C1"))
# # bp2 = ax.boxplot([coop_oneshot_crt_trust[(d_crt_trust >= np.percentile(d_crt_trust, 75)) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]/100, 
# #                   coop_total_crt_trust[(d_crt_trust >= np.percentile(d_crt_trust, 75)) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]/500, 
# #                   r_crt_trust[(d_crt_trust >= np.percentile(d_crt_trust, 75)) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]/200],
# #                   positions=[1.5,6.5,11.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))
# # bp4 = ax.boxplot([coop_oneshot_crt_trust[(d_crt_trust <= np.percentile(d_crt_trust, 25)) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]/100, 
# #                   coop_total_crt_age[(d_crt_trust <= np.percentile(d_crt_trust, 25)) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]/500, 
# #                   r_crt_trust[(d_crt_trust <= np.percentile(d_crt_trust, 25)) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]/200],
# #                   positions=[3.5,8.5,13.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C3"))
# # plt.xticks([2, 7, 12])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
# #         ['High trust, High CRT', 'Low trust, High CRT', 'High trust, Low CRT', 'Low trust, Low CRT'],
# #         loc='upper right')

# # ax.set_xlim(0,15)
# # plt.savefig('box_new_hhll/trust_crt.png', bbox_inches='tight', dpi = 300)

# p0_crt_risk = p0_crt[(d_risk_crt == d_risk_crt)]
# p11_crt_risk = p11_crt[(d_risk_crt == d_risk_crt)]
# p10_crt_risk = p10_crt[(d_risk_crt == d_risk_crt)]
# p01_crt_risk = p01_crt[(d_risk_crt == d_risk_crt)]
# p00_crt_risk = p00_crt[(d_risk_crt == d_risk_crt)]

# p0_crt_low_highrisk = p0_crt_risk[(d_crt_solo == 0) * (d_risk_crt >= np.percentile(d_risk_crt, 75))]
# p0_crt_low_lowrisk = p0_crt_risk[(d_crt_solo == 0) * (d_risk_crt <= np.percentile(d_risk_crt, 25))]
# n1 = len(p0_crt_low_highrisk)
# u1 = np.mean(p0_crt_low_highrisk)
# n2 = len(p0_crt_low_lowrisk)
# u2 = np.mean(p0_crt_low_lowrisk)
# s1, s2 = np.var(p0_crt_low_highrisk, ddof=1), np.var(p0_crt_low_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("crt low highrisk lowrisk d p0:", d)

# p11_crt_low_highrisk = p11_crt_risk[(d_crt_solo == 0) * (d_risk_crt >= np.percentile(d_risk_crt, 75))]
# p11_crt_low_lowrisk = p11_crt_risk[(d_crt_solo == 0) * (d_risk_crt <= np.percentile(d_risk_crt, 25))]
# n1 = len(p11_crt_low_highrisk)
# u1 = np.mean(p11_crt_low_highrisk)
# n2 = len(p11_crt_low_lowrisk)
# u2 = np.mean(p11_crt_low_lowrisk)
# s1, s2 = np.var(p11_crt_low_highrisk, ddof=1), np.var(p11_crt_low_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("crt low highrisk lowrisk d p11:", d)

# p10_crt_low_highrisk = p10_crt_risk[(d_crt_solo == 0) * (d_risk_crt >= np.percentile(d_risk_crt, 75))]
# p10_crt_low_lowrisk = p10_crt_risk[(d_crt_solo == 0) * (d_risk_crt <= np.percentile(d_risk_crt, 25))]
# n1 = len(p10_crt_low_highrisk)
# u1 = np.mean(p10_crt_low_highrisk)
# n2 = len(p10_crt_low_lowrisk)
# u2 = np.mean(p10_crt_low_lowrisk)
# s1, s2 = np.var(p10_crt_low_highrisk, ddof=1), np.var(p10_crt_low_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("crt low highrisk lowrisk d p10:", d)

# p01_crt_low_highrisk = p01_crt_risk[(d_crt_solo == 0) * (d_risk_crt >= np.percentile(d_risk_crt, 75))]
# p01_crt_low_lowrisk = p01_crt_risk[(d_crt_solo == 0) * (d_risk_crt <= np.percentile(d_risk_crt, 25))]
# n1 = len(p01_crt_low_highrisk)
# u1 = np.mean(p01_crt_low_highrisk)
# n2 = len(p01_crt_low_lowrisk)
# u2 = np.mean(p01_crt_low_lowrisk)
# s1, s2 = np.var(p01_crt_low_highrisk, ddof=1), np.var(p01_crt_low_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("crt low highrisk lowrisk d p01:", d)

# p00_crt_low_highrisk = p00_crt_risk[(d_crt_solo == 0) * (d_risk_crt >= np.percentile(d_risk_crt, 75))]
# p00_crt_low_lowrisk = p00_crt_risk[(d_crt_solo == 0) * (d_risk_crt <= np.percentile(d_risk_crt, 25))]
# n1 = len(p00_crt_low_highrisk)
# u1 = np.mean(p00_crt_low_highrisk)
# n2 = len(p00_crt_low_lowrisk)
# u2 = np.mean(p00_crt_low_lowrisk)
# s1, s2 = np.var(p00_crt_low_highrisk, ddof=1), np.var(p00_crt_low_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("crt low highrisk lowrisk d p00:", d)

# c0_crt_low_lowrisk = coop_oneshot_crt[(d_crt_solo == 0) * (d_risk_crt >= np.percentile(d_risk_crt, 75))]
# c0_crt_low_highrisk = coop_oneshot_crt[(d_crt_solo == 0) * (d_risk_crt <= np.percentile(d_risk_crt, 25))]
# n1 = len(c0_crt_low_lowrisk)
# u1 = np.mean(c0_crt_low_lowrisk)
# n2 = len(c0_crt_low_highrisk)
# u2 = np.mean(c0_crt_low_highrisk)
# s1, s2 = np.var(c0_crt_low_lowrisk, ddof=1), np.var(c0_crt_low_highrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len lowrisk: ", n1)
# print("len highrisk: ", n2)
# print("crt low lowrisk highrisk d c0:", d)

# c_crt_low_lowrisk = coop_total_crt[(d_crt_solo == 0) * (d_risk_crt >= np.percentile(d_risk_crt, 75))]
# c_crt_low_highrisk = coop_total_crt[(d_crt_solo == 0) * (d_risk_crt <= np.percentile(d_risk_crt, 25))]
# n1 = len(c_crt_low_lowrisk)
# u1 = np.mean(c_crt_low_lowrisk)
# n2 = len(c_crt_low_highrisk)
# u2 = np.mean(c_crt_low_highrisk)
# s1, s2 = np.var(c_crt_low_lowrisk, ddof=1), np.var(c_crt_low_highrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len lowrisk: ", n1)
# print("len highrisk: ", n2)
# print("crt low lowrisk highrisk d c:", d)

# r_crt_low_lowrisk = r_crt[(d_crt_solo == 0) * (d_risk_crt >= np.percentile(d_risk_crt, 75))]
# r_crt_low_highrisk = r_crt[(d_crt_solo == 0) * (d_risk_crt <= np.percentile(d_risk_crt, 25))]
# n1 = len(r_crt_low_lowrisk)
# u1 = np.mean(r_crt_low_lowrisk)
# n2 = len(r_crt_low_highrisk)
# u2 = np.mean(r_crt_low_highrisk)
# s1, s2 = np.var(r_crt_low_lowrisk, ddof=1), np.var(r_crt_low_highrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len lowrisk: ", n1)
# print("len highrisk: ", n2)
# print("crt low lowrisk highrisk d r:", d)
# print()
# print()

# p0_crt_high_highrisk = p0_crt_risk[(d_crt_solo == 3) * (d_risk_crt >= np.percentile(d_risk_crt, 75))]
# p0_crt_high_lowrisk = p0_crt_risk[(d_crt_solo == 3) * (d_risk_crt <= np.percentile(d_risk_crt, 25))]
# n1 = len(p0_crt_high_highrisk)
# u1 = np.mean(p0_crt_high_highrisk)
# n2 = len(p0_crt_high_lowrisk)
# u2 = np.mean(p0_crt_high_lowrisk)
# s1, s2 = np.var(p0_crt_high_highrisk, ddof=1), np.var(p0_crt_high_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("crt high highrisk lowrisk d p0:", d)

# p11_crt_high_highrisk = p11_crt_risk[(d_crt_solo == 3) * (d_risk_crt >= np.percentile(d_risk_crt, 75))]
# p11_crt_high_lowrisk = p11_crt_risk[(d_crt_solo == 3) * (d_risk_crt <= np.percentile(d_risk_crt, 25))]
# n1 = len(p11_crt_high_highrisk)
# u1 = np.mean(p11_crt_high_highrisk)
# n2 = len(p11_crt_high_lowrisk)
# u2 = np.mean(p11_crt_high_lowrisk)
# s1, s2 = np.var(p11_crt_high_highrisk, ddof=1), np.var(p11_crt_high_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("crt high highrisk lowrisk d p11:", d)

# p10_crt_high_highrisk = p10_crt_risk[(d_crt_solo == 3) * (d_risk_crt >= np.percentile(d_risk_crt, 75))]
# p10_crt_high_lowrisk = p10_crt_risk[(d_crt_solo == 3) * (d_risk_crt <= np.percentile(d_risk_crt, 25))]
# n1 = len(p10_crt_high_highrisk)
# u1 = np.mean(p10_crt_high_highrisk)
# n2 = len(p10_crt_high_lowrisk)
# u2 = np.mean(p10_crt_high_lowrisk)
# s1, s2 = np.var(p10_crt_high_highrisk, ddof=1), np.var(p10_crt_high_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("crt high highrisk lowrisk d p10:", d)

# p01_crt_high_highrisk = p01_crt_risk[(d_crt_solo == 3) * (d_risk_crt >= np.percentile(d_risk_crt, 75))]
# p01_crt_high_lowrisk = p01_crt_risk[(d_crt_solo == 3) * (d_risk_crt <= np.percentile(d_risk_crt, 25))]
# n1 = len(p01_crt_high_highrisk)
# u1 = np.mean(p01_crt_high_highrisk)
# n2 = len(p01_crt_high_lowrisk)
# u2 = np.mean(p01_crt_high_lowrisk)
# s1, s2 = np.var(p01_crt_high_highrisk, ddof=1), np.var(p01_crt_high_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("crt high highrisk lowrisk d p01:", d)

# p00_crt_high_highrisk = p00_crt_risk[(d_crt_solo == 3) * (d_risk_crt >= np.percentile(d_risk_crt, 75))]
# p00_crt_high_lowrisk = p00_crt_risk[(d_crt_solo == 3) * (d_risk_crt <= np.percentile(d_risk_crt, 25))]
# n1 = len(p00_crt_high_highrisk)
# u1 = np.mean(p00_crt_high_highrisk)
# n2 = len(p00_crt_high_lowrisk)
# u2 = np.mean(p00_crt_high_lowrisk)
# s1, s2 = np.var(p00_crt_high_highrisk, ddof=1), np.var(p00_crt_high_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("crt high highrisk lowrisk d p00:", d)

# c0_crt_high_lowrisk = coop_oneshot_crt[(d_crt_solo == 3) * (d_risk_crt >= np.percentile(d_risk_crt, 75))]
# c0_crt_high_highrisk = coop_oneshot_crt[(d_crt_solo == 3) * (d_risk_crt <= np.percentile(d_risk_crt, 25))]
# n1 = len(c0_crt_high_lowrisk)
# u1 = np.mean(c0_crt_high_lowrisk)
# n2 = len(c0_crt_high_highrisk)
# u2 = np.mean(c0_crt_high_highrisk)
# s1, s2 = np.var(c0_crt_high_lowrisk, ddof=1), np.var(c0_crt_high_highrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len lowrisk: ", n1)
# print("len highrisk: ", n2)
# print("crt high lowrisk highrisk d c0:", d)

# c_crt_high_lowrisk = coop_total_crt[(d_crt_solo == 3) * (d_risk_crt >= np.percentile(d_risk_crt, 75))]
# c_crt_high_highrisk = coop_total_crt[(d_crt_solo == 3) * (d_risk_crt <= np.percentile(d_risk_crt, 25))]
# n1 = len(c_crt_high_lowrisk)
# u1 = np.mean(c_crt_high_lowrisk)
# n2 = len(c_crt_high_highrisk)
# u2 = np.mean(c_crt_high_highrisk)
# s1, s2 = np.var(c_crt_high_lowrisk, ddof=1), np.var(c_crt_high_highrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len lowrisk: ", n1)
# print("len highrisk: ", n2)
# print("crt high lowrisk highrisk d c:", d)

# r_crt_high_lowrisk = r_crt[(d_crt_solo == 3) * (d_risk_crt >= np.percentile(d_risk_crt, 75))]
# r_crt_high_highrisk = r_crt[(d_crt_solo == 3) * (d_risk_crt <= np.percentile(d_risk_crt, 25))]
# n1 = len(r_crt_high_lowrisk)
# u1 = np.mean(r_crt_high_lowrisk)
# n2 = len(r_crt_high_highrisk)
# u2 = np.mean(r_crt_high_highrisk)
# s1, s2 = np.var(r_crt_high_lowrisk, ddof=1), np.var(r_crt_high_highrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len lowrisk: ", n1)
# print("len highrisk: ", n2)
# print("crt high lowrisk highrisk d r:", d)
# print("len total r_trust_crt:", len(d_trust_crt))
# print()
# print()
# # Trust CRT
# # coop_oneshot_crt_trust = coop_oneshot[(d_crt == d_crt) * (d_trust == d_trust)]
# # coop_total_crt_trust = coop_total[(d_crt == d_crt) * (d_trust == d_trust)]
# # r_crt_trust = r[(d_crt == d_crt) * (d_trust == d_trust)]

# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([coop_oneshot_crt_trust[(d_crt_trust >= np.percentile(d_crt_trust, 75)) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]/100, 
# #                   coop_total_crt_trust[(d_crt_trust >= np.percentile(d_crt_trust, 75)) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]/500, 
# #                   r_crt_trust[(d_crt_trust >= np.percentile(d_crt_trust, 75)) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]/200],
# #                   positions=[0.5,5.5,10.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))
# # bp3 = ax.boxplot([coop_oneshot_crt_trust[(d_crt_trust <= np.percentile(d_crt_trust, 25)) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]/100, 
# #                   coop_total_crt_trust[(d_crt_trust <= np.percentile(d_crt_trust, 25)) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]/500, 
# #                   r_crt_trust[(d_crt_trust <= np.percentile(d_crt_trust, 25)) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]/200],
# #                   positions=[2.5,7.5,12.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C1"))
# # bp2 = ax.boxplot([coop_oneshot_crt_trust[(d_crt_trust >= np.percentile(d_crt_trust, 75)) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]/100, 
# #                   coop_total_crt_trust[(d_crt_trust >= np.percentile(d_crt_trust, 75)) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]/500, 
# #                   r_crt_trust[(d_crt_trust >= np.percentile(d_crt_trust, 75)) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]/200],
# #                   positions=[1.5,6.5,11.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))
# # bp4 = ax.boxplot([coop_oneshot_crt_trust[(d_crt_trust <= np.percentile(d_crt_trust, 25)) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]/100, 
# #                   coop_total_crt_trust[(d_crt_trust <= np.percentile(d_crt_trust, 25)) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]/500, 
# #                   r_crt_trust[(d_crt_trust <= np.percentile(d_crt_trust, 25)) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]/200],
# #                   positions=[3.5,8.5,13.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C3"))
# # plt.xticks([2, 7, 12])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
# #         ['High Trust, High CRT', 'Low Trust, High CRT', 'High Trust, Low CRT', 'Low Trust, Low CRT'],
# #         loc='upper right')

# # ax.set_xlim(0,15)
# # plt.savefig('box_new_hhll/trust_crt.png', bbox_inches='tight', dpi = 300)

# p0_crt_trust = p0_crt[(d_trust_crt == d_trust_crt)]
# p11_crt_trust = p11_crt[(d_trust_crt == d_trust_crt)]
# p10_crt_trust = p10_crt[(d_trust_crt == d_trust_crt)]
# p01_crt_trust = p01_crt[(d_trust_crt == d_trust_crt)]
# p00_crt_trust = p00_crt[(d_trust_crt == d_trust_crt)]

# p0_crt_low_hightrust = p0_crt_trust[(d_crt_solo == 0) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]
# p0_crt_low_lowtrust = p0_crt_trust[(d_crt_solo == 0) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]
# n1 = len(p0_crt_low_hightrust)
# u1 = np.mean(p0_crt_low_hightrust)
# n2 = len(p0_crt_low_lowtrust)
# u2 = np.mean(p0_crt_low_lowtrust)
# s1, s2 = np.var(p0_crt_low_hightrust, ddof=1), np.var(p0_crt_low_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("crt low hightrust lowtrust d p0:", d)

# p11_crt_low_hightrust = p11_crt_trust[(d_crt_solo == 0) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]
# p11_crt_low_lowtrust = p11_crt_trust[(d_crt_solo == 0) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]
# n1 = len(p11_crt_low_hightrust)
# u1 = np.mean(p11_crt_low_hightrust)
# n2 = len(p11_crt_low_lowtrust)
# u2 = np.mean(p11_crt_low_lowtrust)
# s1, s2 = np.var(p11_crt_low_hightrust, ddof=1), np.var(p11_crt_low_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("crt low hightrust lowtrust d p11:", d)

# p10_crt_low_hightrust = p10_crt_trust[(d_crt_solo == 0) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]
# p10_crt_low_lowtrust = p10_crt_trust[(d_crt_solo == 0) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]
# n1 = len(p10_crt_low_hightrust)
# u1 = np.mean(p10_crt_low_hightrust)
# n2 = len(p10_crt_low_lowtrust)
# u2 = np.mean(p10_crt_low_lowtrust)
# s1, s2 = np.var(p10_crt_low_hightrust, ddof=1), np.var(p10_crt_low_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("crt low hightrust lowtrust d p10:", d)

# p01_crt_low_hightrust = p01_crt_trust[(d_crt_solo == 0) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]
# p01_crt_low_lowtrust = p01_crt_trust[(d_crt_solo == 0) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]
# n1 = len(p01_crt_low_hightrust)
# u1 = np.mean(p01_crt_low_hightrust)
# n2 = len(p01_crt_low_lowtrust)
# u2 = np.mean(p01_crt_low_lowtrust)
# s1, s2 = np.var(p01_crt_low_hightrust, ddof=1), np.var(p01_crt_low_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("crt low hightrust lowtrust d p01:", d)

# p00_crt_low_hightrust = p00_crt_trust[(d_crt_solo == 0) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]
# p00_crt_low_lowtrust = p00_crt_trust[(d_crt_solo == 0) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]
# n1 = len(p00_crt_low_hightrust)
# u1 = np.mean(p00_crt_low_hightrust)
# n2 = len(p00_crt_low_lowtrust)
# u2 = np.mean(p00_crt_low_lowtrust)
# s1, s2 = np.var(p00_crt_low_hightrust, ddof=1), np.var(p00_crt_low_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("crt low hightrust lowtrust d p00:", d)

# c0_crt_low_lowtrust = coop_oneshot_crt[(d_crt_solo == 0) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]
# c0_crt_low_hightrust = coop_oneshot_crt[(d_crt_solo == 0) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]
# n1 = len(c0_crt_low_lowtrust)
# u1 = np.mean(c0_crt_low_lowtrust)
# n2 = len(c0_crt_low_hightrust)
# u2 = np.mean(c0_crt_low_hightrust)
# s1, s2 = np.var(c0_crt_low_lowtrust, ddof=1), np.var(c0_crt_low_hightrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len lowtrust: ", n1)
# print("len hightrust: ", n2)
# print("crt low lowtrust hightrust d c0:", d)

# c_crt_low_lowtrust = coop_total_crt[(d_crt_solo == 0) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]
# c_crt_low_hightrust = coop_total_crt[(d_crt_solo == 0) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]
# n1 = len(c_crt_low_lowtrust)
# u1 = np.mean(c_crt_low_lowtrust)
# n2 = len(c_crt_low_hightrust)
# u2 = np.mean(c_crt_low_hightrust)
# s1, s2 = np.var(c_crt_low_lowtrust, ddof=1), np.var(c_crt_low_hightrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len lowtrust: ", n1)
# print("len hightrust: ", n2)
# print("crt low lowtrust hightrust d c:", d)

# r_crt_low_lowtrust = r_crt[(d_crt_solo == 0) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]
# r_crt_low_hightrust = r_crt[(d_crt_solo == 0) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]
# n1 = len(r_crt_low_lowtrust)
# u1 = np.mean(r_crt_low_lowtrust)
# n2 = len(r_crt_low_hightrust)
# u2 = np.mean(r_crt_low_hightrust)
# s1, s2 = np.var(r_crt_low_lowtrust, ddof=1), np.var(r_crt_low_hightrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len lowtrust: ", n1)
# print("len hightrust: ", n2)
# print("crt low lowtrust hightrust d r:", d)
# print()
# print()


# p0_crt_high_hightrust = p0_crt_trust[(d_crt_solo == 3) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]
# p0_crt_high_lowtrust = p0_crt_trust[(d_crt_solo == 3) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]
# n1 = len(p0_crt_high_hightrust)
# u1 = np.mean(p0_crt_high_hightrust)
# n2 = len(p0_crt_high_lowtrust)
# u2 = np.mean(p0_crt_high_lowtrust)
# s1, s2 = np.var(p0_crt_high_hightrust, ddof=1), np.var(p0_crt_high_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("crt high hightrust lowtrust d p0:", d)

# p11_crt_high_hightrust = p11_crt_trust[(d_crt_solo == 3) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]
# p11_crt_high_lowtrust = p11_crt_trust[(d_crt_solo == 3) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]
# n1 = len(p11_crt_high_hightrust)
# u1 = np.mean(p11_crt_high_hightrust)
# n2 = len(p11_crt_high_lowtrust)
# u2 = np.mean(p11_crt_high_lowtrust)
# s1, s2 = np.var(p11_crt_high_hightrust, ddof=1), np.var(p11_crt_high_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("crt high hightrust lowtrust d p11:", d)

# p10_crt_high_hightrust = p10_crt_trust[(d_crt_solo == 3) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]
# p10_crt_high_lowtrust = p10_crt_trust[(d_crt_solo == 3) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]
# n1 = len(p10_crt_high_hightrust)
# u1 = np.mean(p10_crt_high_hightrust)
# n2 = len(p10_crt_high_lowtrust)
# u2 = np.mean(p10_crt_high_lowtrust)
# s1, s2 = np.var(p10_crt_high_hightrust, ddof=1), np.var(p10_crt_high_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("crt high hightrust lowtrust d p10:", d)

# p01_crt_high_hightrust = p01_crt_trust[(d_crt_solo == 3) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]
# p01_crt_high_lowtrust = p01_crt_trust[(d_crt_solo == 3) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]
# n1 = len(p01_crt_high_hightrust)
# u1 = np.mean(p01_crt_high_hightrust)
# n2 = len(p01_crt_high_lowtrust)
# u2 = np.mean(p01_crt_high_lowtrust)
# s1, s2 = np.var(p01_crt_high_hightrust, ddof=1), np.var(p01_crt_high_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("crt high hightrust lowtrust d p01:", d)

# p00_crt_high_hightrust = p00_crt_trust[(d_crt_solo == 3) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]
# p00_crt_high_lowtrust = p00_crt_trust[(d_crt_solo == 3) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]
# n1 = len(p00_crt_high_hightrust)
# u1 = np.mean(p00_crt_high_hightrust)
# n2 = len(p00_crt_high_lowtrust)
# u2 = np.mean(p00_crt_high_lowtrust)
# s1, s2 = np.var(p00_crt_high_hightrust, ddof=1), np.var(p00_crt_high_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("crt high hightrust lowtrust d p00:", d)

# c0_crt_high_lowtrust = coop_oneshot_crt[(d_crt_solo == 3) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]
# c0_crt_high_hightrust = coop_oneshot_crt[(d_crt_solo == 3) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]
# n1 = len(c0_crt_high_lowtrust)
# u1 = np.mean(c0_crt_high_lowtrust)
# n2 = len(c0_crt_high_hightrust)
# u2 = np.mean(c0_crt_high_hightrust)
# s1, s2 = np.var(c0_crt_high_lowtrust, ddof=1), np.var(c0_crt_high_hightrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len lowtrust: ", n1)
# print("len hightrust: ", n2)
# print("crt high lowtrust hightrust d c0:", d)

# c_crt_high_lowtrust = coop_total_crt[(d_crt_solo == 3) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]
# c_crt_high_hightrust = coop_total_crt[(d_crt_solo == 3) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]
# n1 = len(c_crt_high_lowtrust)
# u1 = np.mean(c_crt_high_lowtrust)
# n2 = len(c_crt_high_hightrust)
# u2 = np.mean(c_crt_high_hightrust)
# s1, s2 = np.var(c_crt_high_lowtrust, ddof=1), np.var(c_crt_high_hightrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len lowtrust: ", n1)
# print("len hightrust: ", n2)
# print("crt high lowtrust hightrust d c:", d)

# r_crt_high_lowtrust = r_crt[(d_crt_solo == 3) * (d_trust_crt >= np.percentile(d_trust_crt, 75))]
# r_crt_high_hightrust = r_crt[(d_crt_solo == 3) * (d_trust_crt <= np.percentile(d_trust_crt, 25))]
# n1 = len(r_crt_high_lowtrust)
# u1 = np.mean(r_crt_high_lowtrust)
# n2 = len(r_crt_high_hightrust)
# u2 = np.mean(r_crt_high_hightrust)
# s1, s2 = np.var(r_crt_high_lowtrust, ddof=1), np.var(r_crt_high_hightrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("crt u1:", u1, "crt u2:", u2, "crt s:", s)
# print("len lowtrust: ", n1)
# print("len hightrust: ", n2)
# print("crt high lowtrust hightrust d r:", d)
# print("len total r_trust_crt:", len(d_trust_crt))
# print()
# print()

# # # Inhibitory Control total correct CRT
# # coop_oneshot_crt_ict = coop_oneshot[(d_crt == d_crt) * (d_ict == d_ict)]
# # coop_total_crt_ict = coop_total[(d_crt == d_crt) * (d_ict == d_ict)]
# # r_crt_ict = r[(d_crt == d_crt) * (d_ict == d_ict)]

# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([coop_oneshot_crt_ict[(d_crt_ict >= np.percentile(d_crt_ict, 75)) * (d_ict_crt >= np.percentile(d_ict_crt, 75))]/100, 
# #                   coop_total_crt_ict[(d_crt_ict >= np.percentile(d_crt_ict, 75)) * (d_ict_crt >= np.percentile(d_ict_crt, 75))]/500, 
# #                   r_crt_ict[(d_crt_ict >= np.percentile(d_crt_ict, 75)) * (d_ict_crt >= np.percentile(d_ict_crt, 75))]/200],
# #                   positions=[0.5,5.5,10.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))
# # bp2 = ax.boxplot([coop_oneshot_crt_ict[(d_crt_ict <= np.percentile(d_crt_ict, 25)) * (d_ict_crt >= np.percentile(d_ict_crt, 75))]/100, 
# #                   coop_total_crt_ict[(d_crt_ict <= np.percentile(d_crt_ict, 25)) * (d_ict_crt >= np.percentile(d_ict_crt, 75))]/500, 
# #                   r_crt_ict[(d_crt_ict <= np.percentile(d_crt_ict, 25)) * (d_ict_crt >= np.percentile(d_ict_crt, 75))]/200],
# #                   positions=[1.5,6.5,11.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C1"))
# # bp3 = ax.boxplot([coop_oneshot_crt_ict[(d_crt_ict >= np.percentile(d_crt_ict, 75)) * (d_ict_crt <= np.percentile(d_ict_crt, 25))]/100, 
# #                   coop_total_crt_ict[(d_crt_ict >= np.percentile(d_crt_ict, 75)) * (d_ict_crt <= np.percentile(d_ict_crt, 25))]/500, 
# #                   r_crt_ict[(d_crt_ict >= np.percentile(d_crt_ict, 75)) * (d_ict_crt <= np.percentile(d_ict_crt, 25))]/200],
# #                   positions=[2.5,7.5,12.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))
# # bp4 = ax.boxplot([coop_oneshot_crt_ict[(d_crt_ict <= np.percentile(d_crt_ict, 25)) * (d_ict_crt <= np.percentile(d_ict_crt, 25))]/100, 
# #                   coop_total_crt_ict[(d_crt_ict <= np.percentile(d_crt_ict, 25)) * (d_ict_crt <= np.percentile(d_ict_crt, 25))]/500, 
# #                   r_crt_ict[(d_crt_ict <= np.percentile(d_crt_ict, 25)) * (d_ict_crt <= np.percentile(d_ict_crt, 25))]/200],
# #                   positions=[3.5,8.5,13.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C3"))
# # plt.xticks([2, 7, 12])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
# #         ['High Inhibitory Control Score, High CRT', 'High Inhibitory Control Score, Low CRT', 'Low Inhibitory Control Score, High CRT', 'Low Inhibitory Control Score, Low CRT'],
# #         loc='upper right')

# # ax.set_xlim(0,15)
# # plt.savefig('box_new_hhll/ict_crt.png', bbox_inches='tight', dpi = 300)

# # # icrt CRT
# # coop_oneshot_crt_icrt = coop_oneshot[(d_crt == d_crt) * (d_icrt == d_icrt)]
# # coop_total_crt_icrt = coop_total[(d_crt == d_crt) * (d_icrt == d_icrt)]
# # r_crt_icrt = r[(d_crt == d_crt) * (d_icrt == d_icrt)]


# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([coop_oneshot_crt_icrt[(d_crt_icrt >= np.percentile(d_crt_icrt, 75)) * (d_icrt_crt >= np.percentile(d_icrt_crt, 75))]/100, 
# #                   coop_total_crt_icrt[(d_crt_icrt >= np.percentile(d_crt_icrt, 75)) * (d_icrt_crt >= np.percentile(d_icrt_crt, 75))]/500, 
# #                   r_crt_icrt[(d_crt_icrt >= np.percentile(d_crt_icrt, 75)) * (d_icrt_crt >= np.percentile(d_icrt_crt, 75))]/200],
# #                   positions=[0.5,5.5,10.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))
# # bp2 = ax.boxplot([coop_oneshot_crt_icrt[(d_crt_icrt <= np.percentile(d_crt_icrt, 25)) * (d_icrt_crt >= np.percentile(d_icrt_crt, 75))]/100, 
# #                   coop_total_crt_icrt[(d_crt_icrt <= np.percentile(d_crt_icrt, 25)) * (d_icrt_crt >= np.percentile(d_icrt_crt, 75))]/500, 
# #                   r_crt_icrt[(d_crt_icrt <= np.percentile(d_crt_icrt, 25)) * (d_icrt_crt >= np.percentile(d_icrt_crt, 75))]/200],
# #                   positions=[1.5,6.5,11.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C1"))
# # bp3 = ax.boxplot([coop_oneshot_crt_icrt[(d_crt_icrt >= np.percentile(d_crt_icrt, 75)) * (d_icrt_crt <= np.percentile(d_icrt_crt, 25))]/100, 
# #                   coop_total_crt_icrt[(d_crt_icrt >= np.percentile(d_crt_icrt, 75)) * (d_icrt_crt <= np.percentile(d_icrt_crt, 25))]/500, 
# #                   r_crt_icrt[(d_crt_icrt >= np.percentile(d_crt_icrt, 75)) * (d_icrt_crt <= np.percentile(d_icrt_crt, 25))]/200],
# #                   positions=[2.5,7.5,12.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))
# # bp4 = ax.boxplot([coop_oneshot_crt_icrt[(d_crt_icrt <= np.percentile(d_crt_icrt, 25)) * (d_icrt_crt <= np.percentile(d_icrt_crt, 25))]/100, 
# #                   coop_total_crt_icrt[(d_crt_icrt <= np.percentile(d_crt_icrt, 25)) * (d_icrt_crt <= np.percentile(d_icrt_crt, 25))]/500, 
# #                   r_crt_icrt[(d_crt_icrt <= np.percentile(d_crt_icrt, 25)) * (d_icrt_crt <= np.percentile(d_icrt_crt, 25))]/200],
# #                   positions=[3.5,8.5,13.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C3"))
# # plt.xticks([2, 7, 12])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
# #         ['High Inhibitory Control RT, High CRT', 'High Inhibitory Control RT, Low CRT', 'Low Inhibitory Control RT, High CRT', 'Low Inhibitory Control RT, Low CRT'],
# #         loc='upper right')

# # ax.set_xlim(0,15)
# # plt.savefig('box_new_hhll/icrt_crt.png', bbox_inches='tight', dpi = 300)

# # Inhibitory Control total correct gender
# # coop_oneshot_gender_ict = coop_oneshot[(d_gender == d_gender) * (d_ict == d_ict)]
# # coop_total_gender_ict = coop_total[(d_gender == d_gender) * (d_ict == d_ict)]
# # r_gender_ict = r[(d_gender == d_gender) * (d_ict == d_ict)]

# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([coop_oneshot_gender_ict[(d_gender_ict == 1) * (d_ict_gender >= np.percentile(d_ict_gender, 75))]/100, 
# #                   coop_total_gender_ict[(d_gender_ict == 1) * (d_ict_gender >= np.percentile(d_ict_gender, 75))]/500, 
# #                   r_gender_ict[(d_gender_ict == 1) * (d_ict_gender >= np.percentile(d_ict_gender, 75))]/200],
# #                   positions=[0.5,5.5,10.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))
# # bp2 = ax.boxplot([coop_oneshot_gender_ict[(d_gender_ict == 2) * (d_ict_gender >= np.percentile(d_ict_gender, 75))]/100, 
# #                   coop_total_gender_ict[(d_gender_ict == 2) * (d_ict_gender >= np.percentile(d_ict_gender, 75))]/500, 
# #                   r_gender_ict[(d_gender_ict == 2) * (d_ict_gender >= np.percentile(d_ict_gender, 75))]/200],
# #                   positions=[1.5,6.5,11.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C1"))
# # bp3 = ax.boxplot([coop_oneshot_gender_ict[(d_gender_ict == 1) * (d_ict_gender <= np.percentile(d_ict_gender, 25))]/100, 
# #                   coop_total_gender_ict[(d_gender_ict == 1) * (d_ict_gender <= np.percentile(d_ict_gender, 25))]/500, 
# #                   r_gender_ict[(d_gender_ict == 1) * (d_ict_gender <= np.percentile(d_ict_gender, 25))]/200],
# #                   positions=[2.5,7.5,12.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))
# # bp4 = ax.boxplot([coop_oneshot_gender_ict[(d_gender_ict == 2) * (d_ict_gender <= np.percentile(d_ict_gender, 25))]/100, 
# #                   coop_total_gender_ict[(d_gender_ict == 2) * (d_ict_gender <= np.percentile(d_ict_gender, 25))]/500, 
# #                   r_gender_ict[(d_gender_ict == 2) * (d_ict_gender <= np.percentile(d_ict_gender, 25))]/200],
# #                   positions=[3.5,8.5,13.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C3"))
# # plt.xticks([2, 7, 12])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
# #         ['Male, High Inhibitory Control Score', 'Female, High Inhibitory Control Score', 'Male, Low Inhibitory Control Score', 'Female, Low Inhibitory Control Score'],
# #         loc='upper right')

# # ax.set_xlim(0,15)
# # plt.savefig('box_new_hhll/ict_gender.png', bbox_inches='tight', dpi = 300)

# p0_ict_gender = p0[(d_gender == d_gender) * (d_ict == d_ict)]
# p11_ict_gender = p11[(d_gender == d_gender) * (d_ict == d_ict)]
# p10_ict_gender = p10[(d_gender == d_gender) * (d_ict == d_ict)]
# p01_ict_gender = p01[(d_gender == d_gender) * (d_ict == d_ict)]
# p00_ict_gender = p00[(d_gender == d_gender) * (d_ict == d_ict)]
# coop_oneshot_ict_gender = coop_oneshot[(d_gender == d_gender) * (d_ict == d_ict)]
# coop_total_ict_gender = coop_total[(d_gender == d_gender) * (d_ict == d_ict)]
# r_ict_gender = r[(d_gender == d_gender) * (d_ict == d_ict)]

# p0_ict_low_male = p0_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 1)]
# p0_ict_low_female = p0_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 2)]
# n1 = len(p0_ict_low_male)
# u1 = np.mean(p0_ict_low_male)
# n2 = len(p0_ict_low_female)
# u2 = np.mean(p0_ict_low_female)
# s1, s2 = np.var(p0_ict_low_male, ddof=1), np.var(p0_ict_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("ict low male female d p0:", d)

# p11_ict_low_male = p11_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 1)]
# p11_ict_low_female = p11_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 2)]
# n1 = len(p11_ict_low_male)
# u1 = np.mean(p11_ict_low_male)
# n2 = len(p11_ict_low_female)
# u2 = np.mean(p11_ict_low_female)
# s1, s2 = np.var(p11_ict_low_male, ddof=1), np.var(p11_ict_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("ict low male female d p11:", d)

# p10_ict_low_male = p10_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 1)]
# p10_ict_low_female = p10_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 2)]
# n1 = len(p10_ict_low_male)
# u1 = np.mean(p10_ict_low_male)
# n2 = len(p10_ict_low_female)
# u2 = np.mean(p10_ict_low_female)
# s1, s2 = np.var(p10_ict_low_male, ddof=1), np.var(p10_ict_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("ict low male female d p10:", d)
# p01_ict_low_male = p01_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 1)]
# p01_ict_low_female = p01_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 2)]
# n1 = len(p01_ict_low_male)
# u1 = np.mean(p01_ict_low_male)
# n2 = len(p01_ict_low_female)
# u2 = np.mean(p01_ict_low_female)
# s1, s2 = np.var(p01_ict_low_male, ddof=1), np.var(p01_ict_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("ict low male female d p01:", d)

# p00_ict_low_male = p00_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 1)]
# p00_ict_low_female = p00_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 2)]
# n1 = len(p00_ict_low_male)
# u1 = np.mean(p00_ict_low_male)
# n2 = len(p00_ict_low_female)
# u2 = np.mean(p00_ict_low_female)
# s1, s2 = np.var(p00_ict_low_male, ddof=1), np.var(p00_ict_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("ict low male female d p00:", d)

# c0_ict_low_male = coop_oneshot_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 1)]
# c0_ict_low_female = coop_oneshot_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 2)]
# n1 = len(c0_ict_low_male)
# u1 = np.mean(c0_ict_low_male)
# n2 = len(c0_ict_low_female)
# u2 = np.mean(c0_ict_low_female)
# s1, s2 = np.var(c0_ict_low_male, ddof=1), np.var(c0_ict_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("ict low male female d c0:", d)

# c_ict_low_male = coop_total_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 1)]
# c_ict_low_female = coop_total_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 2)]
# n1 = len(c_ict_low_male)
# u1 = np.mean(c_ict_low_male)
# n2 = len(c_ict_low_female)
# u2 = np.mean(c_ict_low_female)
# s1, s2 = np.var(c_ict_low_male, ddof=1), np.var(c_ict_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("ict low male female d c:", d)

# r_ict_low_male = r_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 1)]
# r_ict_low_female = r_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 2)]
# n1 = len(r_ict_low_male)
# u1 = np.mean(r_ict_low_male)
# n2 = len(r_ict_low_female)
# u2 = np.mean(r_ict_low_female)
# s1, s2 = np.var(r_ict_low_male, ddof=1), np.var(r_ict_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("ict low male female d r:", d)
# print()
# print()

# p0_ict_high_male = p0_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 1)]
# p0_ict_high_female = p0_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 2)]
# n1 = len(p0_ict_high_male)
# u1 = np.mean(p0_ict_high_male)
# n2 = len(p0_ict_high_female)
# u2 = np.mean(p0_ict_high_female)
# s1, s2 = np.var(p0_ict_high_male, ddof=1), np.var(p0_ict_high_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("ict high male female d p0:", d)

# p11_ict_high_male = p11_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 1)]
# p11_ict_high_female = p11_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 2)]
# n1 = len(p11_ict_high_male)
# u1 = np.mean(p11_ict_high_male)
# n2 = len(p11_ict_high_female)
# u2 = np.mean(p11_ict_high_female)
# s1, s2 = np.var(p11_ict_high_male, ddof=1), np.var(p11_ict_high_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("ict high male female d p11:", d)

# p10_ict_high_male = p10_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 1)]
# p10_ict_high_female = p10_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 2)]
# n1 = len(p10_ict_high_male)
# u1 = np.mean(p10_ict_high_male)
# n2 = len(p10_ict_high_female)
# u2 = np.mean(p10_ict_high_female)
# s1, s2 = np.var(p10_ict_high_male, ddof=1), np.var(p10_ict_high_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("ict high male female d p10:", d)

# p01_ict_high_male = p01_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 1)]
# p01_ict_high_female = p01_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 2)]
# n1 = len(p01_ict_high_male)
# u1 = np.mean(p01_ict_high_male)
# n2 = len(p01_ict_high_female)
# u2 = np.mean(p01_ict_high_female)
# s1, s2 = np.var(p01_ict_high_male, ddof=1), np.var(p01_ict_high_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("ict high male female d p01:", d)

# p00_ict_high_male = p00_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 1)]
# p00_ict_high_female = p00_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 2)]
# n1 = len(p00_ict_high_male)
# u1 = np.mean(p00_ict_high_male)
# n2 = len(p00_ict_high_female)
# u2 = np.mean(p00_ict_high_female)
# s1, s2 = np.var(p00_ict_high_male, ddof=1), np.var(p00_ict_high_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("ict high male female d p00:", d)

# c0_ict_high_male = coop_oneshot_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 1)]
# c0_ict_high_female = coop_oneshot_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 2)]
# n1 = len(c0_ict_high_male)
# u1 = np.mean(c0_ict_high_male)
# n2 = len(c0_ict_high_female)
# u2 = np.mean(c0_ict_high_female)
# s1, s2 = np.var(c0_ict_high_male, ddof=1), np.var(c0_ict_high_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("ict high male female d c0:", d)

# c_ict_high_male = coop_total_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 1)]
# c_ict_high_female = coop_total_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 2)]
# n1 = len(c_ict_high_male)
# u1 = np.mean(c_ict_high_male)
# n2 = len(c_ict_high_female)
# u2 = np.mean(c_ict_high_female)
# s1, s2 = np.var(c_ict_high_male, ddof=1), np.var(c_ict_high_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("ict high male female d c:", d)

# r_ict_high_male = r_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 1)]
# r_ict_high_female = r_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 2)]
# n1 = len(r_ict_high_male)
# u1 = np.mean(r_ict_high_male)
# n2 = len(r_ict_high_female)
# u2 = np.mean(r_ict_high_female)
# s1, s2 = np.var(r_ict_high_male, ddof=1), np.var(r_ict_high_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len male: ", n1)
# print("len female: ", n2)
# print("ict high male female d r:", d)
# print()
# print()

# c0_ict_high_male = coop_oneshot_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 1)]
# c0_ict_low_male = coop_oneshot_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 1)]
# c0_ict_mid_male = coop_oneshot_ict_gender[((d_ict_gender >= np.percentile(d_ict_gender, 25)) + 
#                                  (d_ict_gender <= np.percentile(d_ict_gender, 75))) * (d_gender_ict == 1)]
# n1 = len(c0_ict_high_male)
# u1 = np.mean(c0_ict_high_male)
# n2 = len(c0_ict_low_male)
# u2 = np.mean(c0_ict_low_male)
# s1, s2 = np.var(c0_ict_high_male, ddof=1), np.var(c0_ict_low_male, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len male: ", n1)
# print("len male: ", n2)
# print("len male: ", n1 + n2 + len(c0_ict_mid_male))
# print("male ict high low d c0:", d)

# c_ict_high_male = coop_total_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 1)]
# c_ict_low_male = coop_total_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 1)]
# c_ict_mid_male = coop_total_ict_gender[((d_ict_gender >= np.percentile(d_ict_gender, 25)) + 
#                                  (d_ict_gender <= np.percentile(d_ict_gender, 75))) * (d_gender_ict == 1)]
# n1 = len(c_ict_high_male)
# u1 = np.mean(c_ict_high_male)
# n2 = len(c_ict_low_male)
# u2 = np.mean(c_ict_low_male)
# s1, s2 = np.var(c_ict_high_male, ddof=1), np.var(c_ict_low_male, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len ict high: ", n1)
# print("len ict low: ", n2)
# print("len ict mid: ", n1 + n2 + len(c_ict_mid_male))
# print("male ict high low d c:", d)

# r_ict_high_male = r_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 1)]
# r_ict_low_male = r_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 1)]
# n1 = len(r_ict_high_male)
# u1 = np.mean(r_ict_high_male)
# n2 = len(r_ict_low_male)
# u2 = np.mean(r_ict_low_male)
# s1, s2 = np.var(r_ict_high_male, ddof=1), np.var(r_ict_low_male, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len male: ", n1)
# print("len male: ", n2)
# print("male ict high low d r:", d)
# print()
# print()

# c0_ict_high_female = coop_oneshot_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 2)]
# c0_ict_low_female = coop_oneshot_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 2)]
# n1 = len(c0_ict_high_female)
# u1 = np.mean(c0_ict_high_female)
# n2 = len(c0_ict_low_female)
# u2 = np.mean(c0_ict_low_female)
# s1, s2 = np.var(c0_ict_high_female, ddof=1), np.var(c0_ict_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len female: ", n1)
# print("len female: ", n2)
# print("female ict high low d c0:", d)

# c_ict_high_female = coop_total_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 2)]
# c_ict_low_female = coop_total_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 2)]
# c_ict_mid_female = coop_total_ict_gender[((d_ict_gender >= np.percentile(d_ict_gender, 25)) + 
#                                  (d_ict_gender <= np.percentile(d_ict_gender, 75))) * (d_gender_ict == 2)]
# n1 = len(c_ict_high_female)
# u1 = np.mean(c_ict_high_female)
# n2 = len(c_ict_low_female)
# u2 = np.mean(c_ict_low_female)
# s1, s2 = np.var(c_ict_high_female, ddof=1), np.var(c_ict_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len ict high: ", n1)
# print("len ict low: ", n2)
# print("len ict total: ", n1 + n2 + len(c_ict_mid_female))
# print("female ict high low d c:", d)

# r_ict_high_female = r_ict_gender[(d_ict_gender >= np.percentile(d_ict_gender, 75)) * (d_gender_ict == 2)]
# r_ict_low_female = r_ict_gender[(d_ict_gender <= np.percentile(d_ict_gender, 25)) * (d_gender_ict == 2)]
# r_ict_mid_female = r_ict_gender[((d_ict_gender >= np.percentile(d_ict_gender, 25)) + 
#                                  (d_ict_gender <= np.percentile(d_ict_gender, 75))) * (d_gender_ict == 2)]
# n1 = len(r_ict_high_female)
# u1 = np.mean(r_ict_high_female)
# n2 = len(r_ict_low_female)
# u2 = np.mean(r_ict_low_female)
# s1, s2 = np.var(r_ict_high_female, ddof=1), np.var(r_ict_low_female, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len high female: ", n1)
# print("len low female: ", n2)
# print("len total female: ", n1 + n2 + len(r_ict_mid_female))
# print("female ict high low d r:", d)
# print("len total r_ict_gender:", len(r_ict_gender))
# print()
# print()
# # # Inhibitory Control rt gender
# # coop_oneshot_gender_icrt = coop_oneshot[(d_gender == d_gender) * (d_icrt == d_icrt)]
# # coop_total_gender_icrt = coop_total[(d_gender == d_gender) * (d_icrt == d_icrt)]
# # r_gender_icrt = r[(d_gender == d_gender) * (d_icrt == d_icrt)]

# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([coop_oneshot_gender_icrt[(d_gender_icrt == 1) * (d_icrt_gender >= np.percentile(d_icrt_gender,75))]/100, 
# #                   coop_total_gender_icrt[(d_gender_icrt == 1) * (d_icrt_gender >= np.percentile(d_icrt_gender,75))]/500, 
# #                   r_gender_icrt[(d_gender_icrt == 1) * (d_icrt_gender >= np.percentile(d_icrt_gender,75))]/200],
# #                   positions=[0.5,5.5,10.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))
# # bp2 = ax.boxplot([coop_oneshot_gender_icrt[(d_gender_icrt == 2) * (d_icrt_gender >= np.percentile(d_icrt_gender,75))]/100, 
# #                   coop_total_gender_icrt[(d_gender_icrt == 2) * (d_icrt_gender >= np.percentile(d_icrt_gender,75))]/500, 
# #                   r_gender_icrt[(d_gender_icrt == 2) * (d_icrt_gender >= np.percentile(d_icrt_gender,75))]/200],
# #                   positions=[1.5,6.5,11.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C1"))
# # bp3 = ax.boxplot([coop_oneshot_gender_icrt[(d_gender_icrt == 1) * (d_icrt_gender <= np.percentile(d_icrt_gender, 25))]/100, 
# #                   coop_total_gender_icrt[(d_gender_icrt == 1) * (d_icrt_gender <= np.percentile(d_icrt_gender, 25))]/500, 
# #                   r_gender_icrt[(d_gender_icrt == 1) * (d_icrt_gender <= np.percentile(d_icrt_gender, 25))]/200],
# #                   positions=[2.5,7.5,12.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))
# # bp4 = ax.boxplot([coop_oneshot_gender_icrt[(d_gender_icrt == 2) * (d_icrt_gender <= np.percentile(d_icrt_gender, 25))]/100, 
# #                   coop_total_gender_icrt[(d_gender_icrt == 2) * (d_icrt_gender <= np.percentile(d_icrt_gender, 25))]/500, 
# #                   r_gender_icrt[(d_gender_icrt == 2) * (d_icrt_gender <= np.percentile(d_icrt_gender, 25))]/200],
# #                   positions=[3.5,8.5,13.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C3"))
# # plt.xticks([2, 7, 12])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
# #         ['Male, High Inhibitory Control RT', 'Female, High Inhibitory Control RT', 'Male, Low Inhibitory Control RT', 'Female, Low Inhibitory Control RT'],
# #         loc='upper right')

# # ax.set_xlim(0,15)
# # plt.savefig('box_new_hhll/icrt_gender.png', bbox_inches='tight', dpi = 300)

# # Inhibitory Control total correct race
# # coop_oneshot_race_ict = coop_oneshot[(d_race == d_race) * (d_ict == d_ict)]
# # coop_total_race_ict = coop_total[(d_race == d_race) * (d_ict == d_ict)]
# # r_race_ict = r[(d_race == d_race) * (d_ict == d_ict)]

# # d_race_ict = d_race_ict[(coop_total_race_ict == coop_total_race_ict) * (coop_oneshot_race_ict == coop_oneshot_race_ict)
# #                                 * (r_race_ict == r_race_ict)]
# # d_ict_race = d_ict_race[(coop_total_race_ict == coop_total_race_ict) * (coop_oneshot_race_ict == coop_oneshot_race_ict)
# #                                 * (r_race_ict == r_race_ict)]
# # coop_oneshot_race_ict_1 = coop_oneshot_race_ict[(coop_total_race_ict == coop_total_race_ict) * (coop_oneshot_race_ict == coop_oneshot_race_ict)
# #                                 * (r_race_ict == r_race_ict)]
# # coop_total_race_ict_1 = coop_total_race_ict[(coop_total_race_ict == coop_total_race_ict) * (coop_oneshot_race_ict == coop_oneshot_race_ict)
# #                                 * (r_race_ict == r_race_ict)]
# # r_race_ict_1 = r_race_ict[(coop_total_race_ict == coop_total_race_ict) * (coop_oneshot_race_ict == coop_oneshot_race_ict)
# #                                 * (r_race_ict == r_race_ict)]
# # coop_oneshot_race_ict = coop_oneshot_race_ict_1
# # coop_total_race_ict = coop_total_race_ict_1
# # r_race_ict = r_race_ict_1



# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([coop_oneshot_race_ict[(d_race_ict == 1) * (d_ict_race >= np.percentile(d_ict_race, 75))]/100, 
# #                   coop_total_race_ict[(d_race_ict == 1) * (d_ict_race >= np.percentile(d_ict_race, 75))]/500, 
# #                   r_race_ict[(d_race_ict == 1) * (d_ict_race >= np.percentile(d_ict_race, 75))]/200],
# #                   positions=[0.5,5.5,10.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))
# # bp2 = ax.boxplot([coop_oneshot_race_ict[(d_race_ict == 2) * (d_ict_race >= np.percentile(d_ict_race, 75))]/100, 
# #                   coop_total_race_ict[(d_race_ict == 2) * (d_ict_race >= np.percentile(d_ict_race, 75))]/500, 
# #                   r_race_ict[(d_race_ict == 2) * (d_ict_race >= np.percentile(d_ict_race, 75))]/200],
# #                   positions=[1.5,6.5,11.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C1"))
# # bp3 = ax.boxplot([coop_oneshot_race_ict[(d_race_ict == 1) * (d_ict_race <= np.percentile(d_ict_race, 25))]/100, 
# #                   coop_total_race_ict[(d_race_ict == 1) * (d_ict_race <= np.percentile(d_ict_race, 25))]/500, 
# #                   r_race_ict[(d_race_ict == 1) * (d_ict_race <= np.percentile(d_ict_race, 25))]/200],
# #                   positions=[2.5,7.5,12.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))
# # bp4 = ax.boxplot([coop_oneshot_race_ict[(d_race_ict == 2) * (d_ict_race <= np.percentile(d_ict_race, 25))]/100, 
# #                   coop_total_race_ict[(d_race_ict == 2) * (d_ict_race <= np.percentile(d_ict_race, 25))]/500, 
# #                   r_race_ict[(d_race_ict == 2) * (d_ict_race <= np.percentile(d_ict_race, 25))]/200],
# #                   positions=[3.5,8.5,13.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C3"))
# # plt.xticks([2, 7, 12])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
# #         ['White, High Inhibitory Control Score', 'Non-white, High Inhibitory Control Score', 'White, Low Inhibitory Control Score', 'Non-white, Low Inhibitory Control Score'],
# #         loc='upper right')

# # ax.set_xlim(0,15)
# # plt.savefig('box_new_hhll/ict_race.png', bbox_inches='tight', dpi = 300)

# p0_ict_race = p0[(d_race == d_race) * (d_ict == d_ict)]
# p11_ict_race = p11[(d_race == d_race) * (d_ict == d_ict)]
# p10_ict_race = p10[(d_race == d_race) * (d_ict == d_ict)]
# p01_ict_race = p01[(d_race == d_race) * (d_ict == d_ict)]
# p00_ict_race = p00[(d_race == d_race) * (d_ict == d_ict)]

# p0_ict_low_white = p0_ict_race[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 1)]
# p0_ict_low_nonwhite = p0_ict_race[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 2)]
# n1 = len(p0_ict_low_white)
# u1 = np.mean(p0_ict_low_white)
# n2 = len(p0_ict_low_nonwhite)
# u2 = np.mean(p0_ict_low_nonwhite)
# s1, s2 = np.var(p0_ict_low_white, ddof=1), np.var(p0_ict_low_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("ict low white nonwhite d p0:", d)

# p11_ict_low_white = p11_ict_race[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 1)]
# p11_ict_low_nonwhite = p11_ict_race[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 2)]
# n1 = len(p11_ict_low_white)
# u1 = np.mean(p11_ict_low_white)
# n2 = len(p11_ict_low_nonwhite)
# u2 = np.mean(p11_ict_low_nonwhite)
# s1, s2 = np.var(p11_ict_low_white, ddof=1), np.var(p11_ict_low_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("ict low white nonwhite d p11:", d)

# p10_ict_low_white = p10_ict_race[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 1)]
# p10_ict_low_nonwhite = p10_ict_race[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 2)]
# n1 = len(p10_ict_low_white)
# u1 = np.mean(p10_ict_low_white)
# n2 = len(p10_ict_low_nonwhite)
# u2 = np.mean(p10_ict_low_nonwhite)
# s1, s2 = np.var(p10_ict_low_white, ddof=1), np.var(p10_ict_low_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("ict low white nonwhite d p10:", d)

# p01_ict_low_white = p01_ict_race[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 1)]
# p01_ict_low_nonwhite = p01_ict_race[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 2)]
# n1 = len(p01_ict_low_white)
# u1 = np.mean(p01_ict_low_white)
# n2 = len(p01_ict_low_nonwhite)
# u2 = np.mean(p01_ict_low_nonwhite)
# s1, s2 = np.var(p01_ict_low_white, ddof=1), np.var(p01_ict_low_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("ict low white nonwhite d p01:", d)

# p00_ict_low_white = p00_ict_race[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 1)]
# p00_ict_low_nonwhite = p00_ict_race[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 2)]
# n1 = len(p00_ict_low_white)
# u1 = np.mean(p00_ict_low_white)
# n2 = len(p00_ict_low_nonwhite)
# u2 = np.mean(p00_ict_low_nonwhite)
# s1, s2 = np.var(p00_ict_low_white, ddof=1), np.var(p00_ict_low_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("ict low white nonwhite d p00:", d)

# c0_ict_low_white = coop_oneshot_ict[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 1)]
# c0_ict_low_nonwhite = coop_oneshot_ict[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 2)]
# n1 = len(c0_ict_low_white)
# u1 = np.mean(c0_ict_low_white)
# n2 = len(c0_ict_low_nonwhite)
# u2 = np.mean(c0_ict_low_nonwhite)
# s1, s2 = np.var(c0_ict_low_white, ddof=1), np.var(c0_ict_low_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("ict low white nonwhite d c0:", d)

# c_ict_low_white = coop_total_ict[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 1)]
# c_ict_low_nonwhite = coop_total_ict[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 2)]
# n1 = len(c_ict_low_white)
# u1 = np.mean(c_ict_low_white)
# n2 = len(c_ict_low_nonwhite)
# u2 = np.mean(c_ict_low_nonwhite)
# s1, s2 = np.var(c_ict_low_white, ddof=1), np.var(c_ict_low_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("ict low white nonwhite d c:", d)

# r_ict_low_white = r_ict[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 1)]
# r_ict_low_nonwhite = r_ict[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 2)]
# n1 = len(r_ict_low_white)
# u1 = np.mean(r_ict_low_white)
# n2 = len(r_ict_low_nonwhite)
# u2 = np.mean(r_ict_low_nonwhite)
# s1, s2 = np.var(r_ict_low_white, ddof=1), np.var(r_ict_low_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("ict low white nonwhite d r:", d)
# print()
# print()

# p0_ict_high_white = p0_ict_race[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 1)]
# p0_ict_high_nonwhite = p0_ict_race[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 2)]
# n1 = len(p0_ict_high_white)
# u1 = np.mean(p0_ict_high_white)
# n2 = len(p0_ict_high_nonwhite)
# u2 = np.mean(p0_ict_high_nonwhite)
# s1, s2 = np.var(p0_ict_high_white, ddof=1), np.var(p0_ict_high_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("ict high white nonwhite d p0:", d)

# p11_ict_high_white = p11_ict_race[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 1)]
# p11_ict_high_nonwhite = p11_ict_race[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 2)]
# n1 = len(p11_ict_high_white)
# u1 = np.mean(p11_ict_high_white)
# n2 = len(p11_ict_high_nonwhite)
# u2 = np.mean(p11_ict_high_nonwhite)
# s1, s2 = np.var(p11_ict_high_white, ddof=1), np.var(p11_ict_high_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("ict high white nonwhite d p11:", d)

# p10_ict_high_white = p10_ict_race[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 1)]
# p10_ict_high_nonwhite = p10_ict_race[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 2)]
# n1 = len(p10_ict_high_white)
# u1 = np.mean(p10_ict_high_white)
# n2 = len(p10_ict_high_nonwhite)
# u2 = np.mean(p10_ict_high_nonwhite)
# s1, s2 = np.var(p10_ict_high_white, ddof=1), np.var(p10_ict_high_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("ict high white nonwhite d p10:", d)

# p01_ict_high_white = p01_ict_race[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 1)]
# p01_ict_high_nonwhite = p01_ict_race[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 2)]
# n1 = len(p01_ict_high_white)
# u1 = np.mean(p01_ict_high_white)
# n2 = len(p01_ict_high_nonwhite)
# u2 = np.mean(p01_ict_high_nonwhite)
# s1, s2 = np.var(p01_ict_high_white, ddof=1), np.var(p01_ict_high_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("ict high white nonwhite d p01:", d)

# p00_ict_high_white = p00_ict_race[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 1)]
# p00_ict_high_nonwhite = p00_ict_race[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 2)]
# n1 = len(p00_ict_high_white)
# u1 = np.mean(p00_ict_high_white)
# n2 = len(p00_ict_high_nonwhite)
# u2 = np.mean(p00_ict_high_nonwhite)
# s1, s2 = np.var(p00_ict_high_white, ddof=1), np.var(p00_ict_high_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("ict high white nonwhite d p00:", d)

# c0_ict_high_white = coop_oneshot_ict[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 1)]
# c0_ict_high_nonwhite = coop_oneshot_ict[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 2)]
# n1 = len(c0_ict_high_white)
# u1 = np.mean(c0_ict_high_white)
# n2 = len(c0_ict_high_nonwhite)
# u2 = np.mean(c0_ict_high_nonwhite)
# s1, s2 = np.var(c0_ict_high_white, ddof=1), np.var(c0_ict_high_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("ict high white nonwhite d c0:", d)

# c_ict_high_white = coop_total_ict[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 1)]
# c_ict_high_nonwhite = coop_total_ict[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 2)]
# n1 = len(c_ict_high_white)
# u1 = np.mean(c_ict_high_white)
# n2 = len(c_ict_high_nonwhite)
# u2 = np.mean(c_ict_high_nonwhite)
# s1, s2 = np.var(c_ict_high_white, ddof=1), np.var(c_ict_high_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("ict high white nonwhite d c:", d)

# r_ict_high_white = r_ict[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 1)]
# r_ict_high_nonwhite = r_ict[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 2)]
# n1 = len(r_ict_high_white)
# u1 = np.mean(r_ict_high_white)
# n2 = len(r_ict_high_nonwhite)
# u2 = np.mean(r_ict_high_nonwhite)
# s1, s2 = np.var(r_ict_high_white, ddof=1), np.var(r_ict_high_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len white: ", n1)
# print("len nonwhite: ", n2)
# print("ict high white nonwhite d r:", d)
# print()
# print()

# c0_ict_high_white = coop_oneshot_ict[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 1)]
# c0_ict_low_white = coop_oneshot_ict[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 1)]
# n1 = len(c0_ict_high_white)
# u1 = np.mean(c0_ict_high_white)
# n2 = len(c0_ict_low_white)
# u2 = np.mean(c0_ict_low_white)
# s1, s2 = np.var(c0_ict_high_white, ddof=1), np.var(c0_ict_low_white, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len white: ", n1)
# print("len white: ", n2)
# print("white ict high low d c0:", d)

# c_ict_high_white = coop_total_ict[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 1)]
# c_ict_low_white = coop_total_ict[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 1)]
# n1 = len(c_ict_high_white)
# u1 = np.mean(c_ict_high_white)
# n2 = len(c_ict_low_white)
# u2 = np.mean(c_ict_low_white)
# s1, s2 = np.var(c_ict_high_white, ddof=1), np.var(c_ict_low_white, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len ict high: ", n1)
# print("len ict low: ", n2)
# print("white ict high low d c:", d)

# r_ict_high_white = r_ict[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 1)]
# r_ict_low_white = r_ict[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 1)]
# r_ict_mid_white = r_ict[((d_ict_race >= np.percentile(d_ict_race, 25)) 
#                             + (d_ict_race <= np.percentile(d_ict_race, 75))) * (d_race_ict == 1)]
# n1 = len(r_ict_high_white)
# u1 = np.mean(r_ict_high_white)
# n2 = len(r_ict_low_white)
# u2 = np.mean(r_ict_low_white)
# s1, s2 = np.var(r_ict_high_white, ddof=1), np.var(r_ict_low_white, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len white: ", n1)
# print("len white: ", n2)
# print("len total white: ", n1 + n2 + len(r_ict_mid_white))
# print("white ict high low d r:", d)
# print()
# print()

# c0_ict_high_nonwhite = coop_oneshot_ict[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 2)]
# c0_ict_low_nonwhite = coop_oneshot_ict[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 2)]
# c0_ict_mid_nonwhite = coop_oneshot_ict[((d_ict_race >= np.percentile(d_ict_race, 25)) 
#                             + (d_ict_race <= np.percentile(d_ict_race, 75))) * (d_race_ict == 2)]
# n1 = len(c0_ict_high_nonwhite)
# u1 = np.mean(c0_ict_high_nonwhite)
# n2 = len(c0_ict_low_nonwhite)
# u2 = np.mean(c0_ict_low_nonwhite)
# s1, s2 = np.var(c0_ict_high_nonwhite, ddof=1), np.var(c0_ict_low_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len nonwhite: ", n1)
# print("len nonwhite: ", n2)
# print("len total nonwhite: ", n1 + n2 + len(c0_ict_mid_nonwhite))
# print("nonwhite ict high low d c0:", d)

# c_ict_high_nonwhite = coop_total_ict[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 2)]
# c_ict_low_nonwhite = coop_total_ict[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 2)]
# c_ict_mid_nonwhite = coop_total_ict[((d_ict_race >= np.percentile(d_ict_race, 25)) 
#                             + (d_ict_race <= np.percentile(d_ict_race, 75))) * (d_race_ict == 2)]
# n1 = len(c_ict_high_nonwhite)
# u1 = np.mean(c_ict_high_nonwhite)
# n2 = len(c_ict_low_nonwhite)
# u2 = np.mean(c_ict_low_nonwhite)
# s1, s2 = np.var(c_ict_high_nonwhite, ddof=1), np.var(c_ict_low_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len ict high: ", n1)
# print("len ict low: ", n2)
# print("len ict total: ", n1 + n2 + len(c_ict_mid_nonwhite))
# print("nonwhite ict high low d c:", d)

# r_ict_high_nonwhite = r_ict[(d_ict_race >= np.percentile(d_ict_race, 75)) * (d_race_ict == 2)]
# r_ict_low_nonwhite = r_ict[(d_ict_race <= np.percentile(d_ict_race, 25)) * (d_race_ict == 2)]
# r_ict_mid_nonwhite = r_ict[((d_ict_race >= np.percentile(d_ict_race, 25)) 
#                             + (d_ict_race <= np.percentile(d_ict_race, 75))) * (d_race_ict == 2)]
# n1 = len(r_ict_high_nonwhite)
# u1 = np.mean(r_ict_high_nonwhite)
# n2 = len(r_ict_low_nonwhite)
# u2 = np.mean(r_ict_low_nonwhite)
# s1, s2 = np.var(r_ict_high_nonwhite, ddof=1), np.var(r_ict_low_nonwhite, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len nonwhite: ", n1)
# print("len nonwhite: ", n2)
# print("len nonwhite: ", n1 + n2 + len(r_ict_mid_nonwhite))
# print("nonwhite ict high low d r:", d)
# print("len total r_ict_race:", len(d_ict_race))
# print()
# print()
# # # Inhibitory Control rt race
# # coop_oneshot_race_icrt = coop_oneshot[(d_race == d_race) * (d_icrt == d_icrt)]
# # coop_total_race_icrt = coop_total[(d_race == d_race) * (d_icrt == d_icrt)]
# # r_race_icrt = r[(d_race == d_race) * (d_icrt == d_icrt)]


# # d_race_icrt = d_race_icrt[(coop_total_race_icrt == coop_total_race_icrt) * (coop_oneshot_race_icrt == coop_oneshot_race_icrt)
# #                                 * (r_race_icrt == r_race_icrt)]
# # d_icrt_race = d_icrt_race[(coop_total_race_icrt == coop_total_race_icrt) * (coop_oneshot_race_icrt == coop_oneshot_race_icrt)
# #                                 * (r_race_icrt == r_race_icrt)]
# # coop_oneshot_race_icrt_1 = coop_oneshot_race_icrt[(coop_total_race_icrt == coop_total_race_icrt) * (coop_oneshot_race_icrt == coop_oneshot_race_icrt)
# #                                 * (r_race_icrt == r_race_icrt)]
# # coop_total_race_icrt_1 = coop_total_race_icrt[(coop_total_race_icrt == coop_total_race_icrt) * (coop_oneshot_race_icrt == coop_oneshot_race_icrt)
# #                                 * (r_race_icrt == r_race_icrt)]
# # r_race_icrt_1 = r_race_icrt[(coop_total_race_icrt == coop_total_race_icrt) * (coop_oneshot_race_icrt == coop_oneshot_race_icrt)
# #                                 * (r_race_icrt == r_race_icrt)]
# # coop_oneshot_race_icrt = coop_oneshot_race_icrt_1
# # coop_total_race_icrt = coop_total_race_icrt_1
# # r_race_icrt = r_race_icrt_1

# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([coop_oneshot_race_icrt[(d_race_icrt == 1) * (d_icrt_race >= np.percentile(d_icrt_race, 75))]/100, 
# #                   coop_total_race_icrt[(d_race_icrt == 1) * (d_icrt_race >= np.percentile(d_icrt_race, 75))]/500, 
# #                   r_race_icrt[(d_race_icrt == 1) * (d_icrt_race >= np.percentile(d_icrt_race, 75))]/200],
# #                   positions=[0.5,5.5,10.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))
# # bp2 = ax.boxplot([coop_oneshot_race_icrt[(d_race_icrt == 2) * (d_icrt_race >= np.percentile(d_icrt_race, 75))]/100, 
# #                   coop_total_race_icrt[(d_race_icrt == 2) * (d_icrt_race >= np.percentile(d_icrt_race, 75))]/500, 
# #                   r_race_icrt[(d_race_icrt == 2) * (d_icrt_race >= np.percentile(d_icrt_race, 75))]/200],
# #                   positions=[1.5,6.5,11.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C1"))
# # bp3 = ax.boxplot([coop_oneshot_race_icrt[(d_race_icrt == 1) * (d_icrt_race <= np.percentile(d_icrt_race, 25))]/100, 
# #                   coop_total_race_icrt[(d_race_icrt == 1) * (d_icrt_race <= np.percentile(d_icrt_race, 25))]/500, 
# #                   r_race_icrt[(d_race_icrt == 1) * (d_icrt_race <= np.percentile(d_icrt_race, 25))]/200],
# #                   positions=[2.5,7.5,12.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))
# # bp4 = ax.boxplot([coop_oneshot_race_icrt[(d_race_icrt == 2) * (d_icrt_race <= np.percentile(d_icrt_race, 25))]/100, 
# #                   coop_total_race_icrt[(d_race_icrt == 2) * (d_icrt_race <= np.percentile(d_icrt_race, 25))]/500, 
# #                   r_race_icrt[(d_race_icrt == 2) * (d_icrt_race <= np.percentile(d_icrt_race, 25))]/200],
# #                   positions=[3.5,8.5,13.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C3"))
# # plt.xticks([2, 7, 12])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
# #         ['White, High Inhibitory Control RT', 'Non-white, High Inhibitory Control RT', 'White, Low Inhibitory Control RT', 'Non-white, Low Inhibitory Control RT'],
# #         loc='upper right')

# # ax.set_xlim(0,15)
# # plt.savefig('box_new_hhll/icrt_race.png', bbox_inches='tight', dpi = 300)

# # # Inhibitory Control total correct age
# # coop_oneshot_age_ict = coop_oneshot[(d_age == d_age) * (d_ict == d_ict)]
# # coop_total_age_ict = coop_total[(d_age == d_age) * (d_ict == d_ict)]
# # r_age_ict = r[(d_age == d_age) * (d_ict == d_ict)]
# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([coop_oneshot_age_ict[(d_age_ict >= np.percentile(d_age_ict, 75)) * (d_ict_age >= np.percentile(d_ict_age, 75))]/100, 
# #                   coop_total_age_ict[(d_age_ict >= np.percentile(d_age_ict, 75)) * (d_ict_age >= np.percentile(d_ict_age, 75))]/500, 
# #                   r_age_ict[(d_age_ict >= np.percentile(d_age_ict, 75)) * (d_ict_age >= np.percentile(d_ict_age, 75))]/200],
# #                   positions=[0.5,5.5,10.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))
# # bp2 = ax.boxplot([coop_oneshot_age_ict[(d_age_ict <= np.percentile(d_age_ict, 25)) * (d_ict_age >= np.percentile(d_ict_age, 75))]/100, 
# #                   coop_total_age_ict[(d_age_ict <= np.percentile(d_age_ict, 25)) * (d_ict_age >= np.percentile(d_ict_age, 75))]/500, 
# #                   r_age_ict[(d_age_ict <= np.percentile(d_age_ict, 25)) * (d_ict_age >= np.percentile(d_ict_age, 75))]/200],
# #                   positions=[1.5,6.5,11.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C1"))
# # bp3 = ax.boxplot([coop_oneshot_age_ict[(d_age_ict >= np.percentile(d_age_ict, 75)) * (d_ict_age <= np.percentile(d_ict_age, 25))]/100, 
# #                   coop_total_age_ict[(d_age_ict >= np.percentile(d_age_ict, 75)) * (d_ict_age <= np.percentile(d_ict_age, 25))]/500, 
# #                   r_age_ict[(d_age_ict >= np.percentile(d_age_ict, 75)) * (d_ict_age <= np.percentile(d_ict_age, 25))]/200],
# #                   positions=[2.5,7.5,12.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))
# # bp4 = ax.boxplot([coop_oneshot_age_ict[(d_age_ict <= np.percentile(d_age_ict, 25)) * (d_ict_age <= np.percentile(d_ict_age, 25))]/100, 
# #                   coop_total_age_ict[(d_age_ict <= np.percentile(d_age_ict, 25)) * (d_ict_age <= np.percentile(d_ict_age, 25))]/500, 
# #                   r_age_ict[(d_age_ict <= np.percentile(d_age_ict, 25)) * (d_ict_age <= np.percentile(d_ict_age, 25))]/200],
# #                   positions=[3.5,8.5,13.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C3"))
# # plt.xticks([2, 7, 12])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
# #         ['Old, High Inhibitory Control Score', 'Young, High Inhibitory Control Score', 'Old, Low Inhibitory Control Score', 'Young, Low Inhibitory Control Score'],
# #         loc='upper right')

# # ax.set_xlim(0,15)
# # plt.savefig('box_new_hhll/ict_age.png', bbox_inches='tight', dpi = 300)

p0_ict_age = p0[(d_age == d_age) * (d_ict == d_ict)]
p11_ict_age = p11[(d_age == d_age) * (d_ict == d_ict)]
p10_ict_age = p10[(d_age == d_age) * (d_ict == d_ict)]
p01_ict_age = p01[(d_age == d_age) * (d_ict == d_ict)]
p00_ict_age = p00[(d_age == d_age) * (d_ict == d_ict)]
coop_oneshot_ict_age = coop_oneshot[(d_age == d_age) * (d_ict == d_ict)]
coop_total_ict_age = coop_total[(d_age == d_age) * (d_ict == d_ict)]
r_ict_age = r[(d_age == d_age) * (d_ict == d_ict)]

# p0_ict_low_old = p0_ict_age[(d_ict_age <= np.percentile(d_ict_age, 25)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# p0_ict_low_young = p0_ict_age[(d_ict_age <= np.percentile(d_ict_age, 25)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# n1 = len(p0_ict_low_old)
# u1 = np.mean(p0_ict_low_old)
# n2 = len(p0_ict_low_young)
# u2 = np.mean(p0_ict_low_young)
# s1, s2 = np.var(p0_ict_low_old, ddof=1), np.var(p0_ict_low_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("ict low old young d p0:", d)

# p11_ict_low_old = p11_ict_age[(d_ict_age <= np.percentile(d_ict_age, 25)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# p11_ict_low_young = p11_ict_age[(d_ict_age <= np.percentile(d_ict_age, 25)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# n1 = len(p11_ict_low_old)
# u1 = np.mean(p11_ict_low_old)
# n2 = len(p11_ict_low_young)
# u2 = np.mean(p11_ict_low_young)
# s1, s2 = np.var(p11_ict_low_old, ddof=1), np.var(p11_ict_low_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("ict low old young d p11:", d)

# p10_ict_low_old = p10_ict_age[(d_ict_age <= np.percentile(d_ict_age, 25)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# p10_ict_low_young = p10_ict_age[(d_ict_age <= np.percentile(d_ict_age, 25)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# n1 = len(p10_ict_low_old)
# u1 = np.mean(p10_ict_low_old)
# n2 = len(p10_ict_low_young)
# u2 = np.mean(p10_ict_low_young)
# s1, s2 = np.var(p10_ict_low_old, ddof=1), np.var(p10_ict_low_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("ict low old young d p10:", d)

# p01_ict_low_old = p01_ict_age[(d_ict_age <= np.percentile(d_ict_age, 25)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# p01_ict_low_young = p01_ict_age[(d_ict_age <= np.percentile(d_ict_age, 25)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# n1 = len(p01_ict_low_old)
# u1 = np.mean(p01_ict_low_old)
# n2 = len(p01_ict_low_young)
# u2 = np.mean(p01_ict_low_young)
# s1, s2 = np.var(p01_ict_low_old, ddof=1), np.var(p01_ict_low_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("ict low old young d p01:", d)

# p00_ict_low_old = p00_ict_age[(d_ict_age <= np.percentile(d_ict_age, 25)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# p00_ict_low_young = p00_ict_age[(d_ict_age <= np.percentile(d_ict_age, 25)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# n1 = len(p00_ict_low_old)
# u1 = np.mean(p00_ict_low_old)
# n2 = len(p00_ict_low_young)
# u2 = np.mean(p00_ict_low_young)
# s1, s2 = np.var(p00_ict_low_old, ddof=1), np.var(p00_ict_low_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("ict low old young d p00:", d)

# c0_ict_low_young = coop_oneshot_ict_age[(d_ict_age >= np.percentile(d_ict_gender, 75)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# c0_ict_low_old = coop_oneshot_ict_age[(d_ict_age >= np.percentile(d_ict_gender, 75)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# n1 = len(c0_ict_low_young)
# u1 = np.mean(c0_ict_low_young)
# n2 = len(c0_ict_low_old)
# u2 = np.mean(c0_ict_low_old)
# s1, s2 = np.var(c0_ict_low_young, ddof=1), np.var(c0_ict_low_old, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len young: ", n1)
# print("len old: ", n2)
# print("ict low young old d c0:", d)

# c_ict_low_young = coop_total_ict_age[(d_ict_age >= np.percentile(d_ict_gender, 75)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# c_ict_low_old = coop_total_ict_age[(d_ict_age >= np.percentile(d_ict_gender, 75)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# n1 = len(c_ict_low_young)
# u1 = np.mean(c_ict_low_young)
# n2 = len(c_ict_low_old)
# u2 = np.mean(c_ict_low_old)
# s1, s2 = np.var(c_ict_low_young, ddof=1), np.var(c_ict_low_old, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len young: ", n1)
# print("len old: ", n2)
# print("ict low young old d c:", d)

# r_ict_low_young = r_ict_age[(d_ict_age >= np.percentile(d_ict_gender, 75)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# r_ict_low_old = r_ict_age[(d_ict_age >= np.percentile(d_ict_gender, 75)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# n1 = len(r_ict_low_young)
# u1 = np.mean(r_ict_low_young)
# n2 = len(r_ict_low_old)
# u2 = np.mean(r_ict_low_old)
# s1, s2 = np.var(r_ict_low_young, ddof=1), np.var(r_ict_low_old, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len young: ", n1)
# print("len old: ", n2)
# print("ict low young old d r:", d)
# print()
# print()

# p0_ict_high_old = p0_ict_age[(d_ict_age >= np.percentile(d_ict_age, 75)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# p0_ict_high_young = p0_ict_age[(d_ict_age >= np.percentile(d_ict_age, 75)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# n1 = len(p0_ict_high_old)
# u1 = np.mean(p0_ict_high_old)
# n2 = len(p0_ict_high_young)
# u2 = np.mean(p0_ict_high_young)
# s1, s2 = np.var(p0_ict_high_old, ddof=1), np.var(p0_ict_high_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("ict high old young d p0:", d)

# p11_ict_high_old = p11_ict_age[(d_ict_age >= np.percentile(d_ict_age, 75)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# p11_ict_high_young = p11_ict_age[(d_ict_age >= np.percentile(d_ict_age, 75)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# n1 = len(p11_ict_high_old)
# u1 = np.mean(p11_ict_high_old)
# n2 = len(p11_ict_high_young)
# u2 = np.mean(p11_ict_high_young)
# s1, s2 = np.var(p11_ict_high_old, ddof=1), np.var(p11_ict_high_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("ict high old young d p11:", d)

# p10_ict_high_old = p10_ict_age[(d_ict_age >= np.percentile(d_ict_age, 75)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# p10_ict_high_young = p10_ict_age[(d_ict_age >= np.percentile(d_ict_age, 75)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# n1 = len(p10_ict_high_old)
# u1 = np.mean(p10_ict_high_old)
# n2 = len(p10_ict_high_young)
# u2 = np.mean(p10_ict_high_young)
# s1, s2 = np.var(p10_ict_high_old, ddof=1), np.var(p10_ict_high_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("ict high old young d p10:", d)

# p01_ict_high_old = p01_ict_age[(d_ict_age >= np.percentile(d_ict_age, 75)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# p01_ict_high_young = p01_ict_age[(d_ict_age >= np.percentile(d_ict_age, 75)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# n1 = len(p01_ict_high_old)
# u1 = np.mean(p01_ict_high_old)
# n2 = len(p01_ict_high_young)
# u2 = np.mean(p01_ict_high_young)
# s1, s2 = np.var(p01_ict_high_old, ddof=1), np.var(p01_ict_high_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("ict high old young d p01:", d)

# p00_ict_high_old = p00_ict_age[(d_ict_age >= np.percentile(d_ict_age, 75)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# p00_ict_high_young = p00_ict_age[(d_ict_age >= np.percentile(d_ict_age, 75)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# n1 = len(p00_ict_high_old)
# u1 = np.mean(p00_ict_high_old)
# n2 = len(p00_ict_high_young)
# u2 = np.mean(p00_ict_high_young)
# s1, s2 = np.var(p00_ict_high_old, ddof=1), np.var(p00_ict_high_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len old: ", n1)
# print("len young: ", n2)
# print("ict high old young d p00:", d)

# c0_ict_high_young = coop_oneshot_ict_age[(d_ict_age <= np.percentile(d_ict_gender, 25)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# c0_ict_high_old = coop_oneshot_ict_age[(d_ict_age <= np.percentile(d_ict_gender, 25)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# n1 = len(c0_ict_high_young)
# u1 = np.mean(c0_ict_high_young)
# n2 = len(c0_ict_high_old)
# u2 = np.mean(c0_ict_high_old)
# s1, s2 = np.var(c0_ict_high_young, ddof=1), np.var(c0_ict_high_old, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len young: ", n1)
# print("len old: ", n2)
# print("ict high young old d c0:", d)

# c_ict_high_young = coop_total_ict_age[(d_ict_age <= np.percentile(d_ict_gender, 25)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# c_ict_high_old = coop_total_ict_age[(d_ict_age <= np.percentile(d_ict_gender, 25)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# n1 = len(c_ict_high_young)
# u1 = np.mean(c_ict_high_young)
# n2 = len(c_ict_high_old)
# u2 = np.mean(c_ict_high_old)
# s1, s2 = np.var(c_ict_high_young, ddof=1), np.var(c_ict_high_old, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len young: ", n1)
# print("len old: ", n2)
# print("ict high young old d c:", d)

# r_ict_high_young = r_ict_age[(d_ict_age <= np.percentile(d_ict_gender, 25)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# r_ict_high_old = r_ict_age[(d_ict_age <= np.percentile(d_ict_gender, 25)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# n1 = len(r_ict_high_young)
# u1 = np.mean(r_ict_high_young)
# n2 = len(r_ict_high_old)
# u2 = np.mean(r_ict_high_old)
# s1, s2 = np.var(r_ict_high_young, ddof=1), np.var(r_ict_high_old, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len young: ", n1)
# print("len old: ", n2)
# print("ict high young old d r:", d)
# print()
# print()

# c0_ict_high_old = coop_oneshot_ict_age[(d_ict_age >= np.percentile(d_ict_age, 75)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# c0_ict_low_old = coop_oneshot_ict_age[(d_ict_age <= np.percentile(d_ict_age, 25)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# n1 = len(c0_ict_high_old)
# u1 = np.mean(c0_ict_high_old)
# n2 = len(c0_ict_low_old)
# u2 = np.mean(c0_ict_low_old)
# s1, s2 = np.var(c0_ict_high_old, ddof=1), np.var(c0_ict_low_old, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len old: ", n1)
# print("len old: ", n2)
# print("old ict high low d c0:", d)

# c_ict_high_old = coop_total_ict_age[(d_ict_age >= np.percentile(d_ict_age, 75)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# c_ict_low_old = coop_total_ict_age[(d_ict_age <= np.percentile(d_ict_age, 25)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# n1 = len(c_ict_high_old)
# u1 = np.mean(c_ict_high_old)
# n2 = len(c_ict_low_old)
# u2 = np.mean(c_ict_low_old)
# s1, s2 = np.var(c_ict_high_old, ddof=1), np.var(c_ict_low_old, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len ict high: ", n1)
# print("len ict low: ", n2)
# print("old ict high low d c:", d)

# r_ict_high_old = r_ict_age[(d_ict_age >= np.percentile(d_ict_age, 75)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# r_ict_low_old = r_ict_age[(d_ict_age <= np.percentile(d_ict_age, 25)) * (d_age_ict >= np.percentile(d_age_ict, 75))]
# r_ict_mid_old = r_ict_age[((d_ict_age >= np.percentile(d_ict_age, 25)) + (d_ict_age <= np.percentile(d_ict_age, 75)))
#                              * (d_age_ict >= np.percentile(d_age_ict, 75))]
# n1 = len(r_ict_high_old)
# u1 = np.mean(r_ict_high_old)
# n2 = len(r_ict_low_old)
# u2 = np.mean(r_ict_low_old)
# s1, s2 = np.var(r_ict_high_old, ddof=1), np.var(r_ict_low_old, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len old: ", n1)
# print("len old: ", n2)
# print("len total old: ", n1 + n2 + len(r_ict_mid_old))
# print("old ict high low d r:", d)
# print()
# print()

# c0_ict_high_young = coop_oneshot_ict_age[(d_ict_age >= np.percentile(d_ict_age, 75)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# c0_ict_low_young = coop_oneshot_ict_age[(d_ict_age <= np.percentile(d_ict_age, 25)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# n1 = len(c0_ict_high_young)
# u1 = np.mean(c0_ict_high_young)
# n2 = len(c0_ict_low_young)
# u2 = np.mean(c0_ict_low_young)
# s1, s2 = np.var(c0_ict_high_young, ddof=1), np.var(c0_ict_low_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len young: ", n1)
# print("len young: ", n2)
# print("young ict high low d c0:", d)

# c_ict_high_young = coop_total_ict_age[(d_ict_age >= np.percentile(d_ict_age, 75)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# c_ict_low_young = coop_total_ict_age[(d_ict_age <= np.percentile(d_ict_age, 25)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# n1 = len(c_ict_high_young)
# u1 = np.mean(c_ict_high_young)
# n2 = len(c_ict_low_young)
# u2 = np.mean(c_ict_low_young)
# s1, s2 = np.var(c_ict_high_young, ddof=1), np.var(c_ict_low_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len ict high: ", n1)
# print("len ict low: ", n2)
# print("young ict high low d c:", d)

# r_ict_high_young = r_ict_age[(d_ict_age >= np.percentile(d_ict_age, 75)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# r_ict_low_young = r_ict_age[(d_ict_age <= np.percentile(d_ict_age, 25)) * (d_age_ict <= np.percentile(d_age_ict, 25))]
# r_ict_mid_young = r_ict_age[((d_ict_age >= np.percentile(d_ict_age, 25)) + (d_ict_age <= np.percentile(d_ict_age, 75)))
#                              * (d_age_ict <= np.percentile(d_age_ict, 25))]
# n1 = len(r_ict_high_young)
# u1 = np.mean(r_ict_high_young)
# n2 = len(r_ict_low_young)
# u2 = np.mean(r_ict_low_young)
# s1, s2 = np.var(r_ict_high_young, ddof=1), np.var(r_ict_low_young, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len young: ", n1)
# print("len young: ", n2)
# print("len total young: ", n1 + n2 + len(r_ict_mid_young))
# print("young ict high low d r:", d)
# print("ict high highrisk highrisk d r:", d)
# print("len total r_ict_age:", len(r_ict_age))
# print()
# print()
# # # Inhibitory Control rt age
# # coop_oneshot_age_icrt = coop_oneshot[(d_age == d_age) * (d_icrt == d_icrt)]
# # coop_total_age_icrt = coop_total[(d_age == d_age) * (d_icrt == d_icrt)]
# # r_age_icrt = r[(d_age == d_age) * (d_icrt == d_icrt)]

# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([coop_oneshot_age_icrt[(d_age_icrt >= np.percentile(d_age_icrt, 75)) * (d_icrt_age >= np.percentile(d_icrt_age, 75))]/100, 
# #                   coop_total_age_icrt[(d_age_icrt >= np.percentile(d_age_icrt, 75)) * (d_icrt_age >= np.percentile(d_icrt_age, 75))]/500, 
# #                   r_age_icrt[(d_age_icrt >= np.percentile(d_age_icrt, 75)) * (d_icrt_age >= np.percentile(d_icrt_age, 75))]/200],
# #                   positions=[0.5,5.5,10.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))
# # bp2 = ax.boxplot([coop_oneshot_age_icrt[(d_age_icrt <= np.percentile(d_age_icrt, 25)) * (d_icrt_age >= np.percentile(d_icrt_age, 75))]/100, 
# #                   coop_total_age_icrt[(d_age_icrt <= np.percentile(d_age_icrt, 25)) * (d_icrt_age >= np.percentile(d_icrt_age, 75))]/500, 
# #                   r_age_icrt[(d_age_icrt <= np.percentile(d_age_icrt, 25)) * (d_icrt_age >= np.percentile(d_icrt_age, 75))]/200],
# #                   positions=[1.5,6.5,11.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C1"))
# # bp3 = ax.boxplot([coop_oneshot_age_icrt[(d_age_icrt >= np.percentile(d_age_icrt, 75)) * (d_icrt_age <= np.percentile(d_icrt_age, 25))]/100, 
# #                   coop_total_age_icrt[(d_age_icrt >= np.percentile(d_age_icrt, 75)) * (d_icrt_age <= np.percentile(d_icrt_age, 25))]/500, 
# #                   r_age_icrt[(d_age_icrt >= np.percentile(d_age_icrt, 75)) * (d_icrt_age <= np.percentile(d_icrt_age, 25))]/200],
# #                   positions=[2.5,7.5,12.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))
# # bp4 = ax.boxplot([coop_oneshot_age_icrt[(d_age_icrt <= np.percentile(d_age_icrt, 25)) * (d_icrt_age <= np.percentile(d_icrt_age, 25))]/100, 
# #                   coop_total_age_icrt[(d_age_icrt <= np.percentile(d_age_icrt, 25)) * (d_icrt_age <= np.percentile(d_icrt_age, 25))]/500, 
# #                   r_age_icrt[(d_age_icrt <= np.percentile(d_age_icrt, 25)) * (d_icrt_age <= np.percentile(d_icrt_age, 25))]/200],
# #                   positions=[3.5,8.5,13.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C3"))
# # plt.xticks([2, 7, 12])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
# #         ['Old, High Inhibitory Control RT', 'Young, High Inhibitory Control RT', 'Old, Low Inhibitory Control RT', 'Young, Low Inhibitory Control RT'],
# #         loc='upper right')

# # ax.set_xlim(0,15)
# # plt.savefig('box_new_hhll/icrt_age.png', bbox_inches='tight', dpi = 300)

# p0_ict_risk = p0[(d_risk == d_risk) * (d_ict == d_ict)]
# p11_ict_risk = p11[(d_risk == d_risk) * (d_ict == d_ict)]
# p10_ict_risk = p10[(d_risk == d_risk) * (d_ict == d_ict)]
# p01_ict_risk = p01[(d_risk == d_risk) * (d_ict == d_ict)]
# p00_ict_risk = p00[(d_risk == d_risk) * (d_ict == d_ict)]
# coop_oneshot_ict_risk = coop_oneshot[(d_risk == d_risk) * (d_ict == d_ict)]
# coop_total_ict_risk = coop_total[(d_risk == d_risk) * (d_ict == d_ict)]
# r_ict_risk = r[(d_risk == d_risk) * (d_ict == d_ict)]

# p0_ict_low_highrisk = p0_ict_risk[(d_ict_risk <= np.percentile(d_ict_risk, 25)) * (d_risk_ict >= np.percentile(d_risk_ict, 75))]
# p0_ict_low_lowrisk = p0_ict_risk[(d_ict_risk <= np.percentile(d_ict_risk, 25)) * (d_risk_ict <= np.percentile(d_risk_ict, 25))]
# n1 = len(p0_ict_low_highrisk)
# u1 = np.mean(p0_ict_low_highrisk)
# n2 = len(p0_ict_low_lowrisk)
# u2 = np.mean(p0_ict_low_lowrisk)
# s1, s2 = np.var(p0_ict_low_highrisk, ddof=1), np.var(p0_ict_low_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("ict low highrisk lowrisk d p0:", d)

# p11_ict_low_highrisk = p11_ict_risk[(d_ict_risk <= np.percentile(d_ict_risk, 25)) * (d_risk_ict >= np.percentile(d_risk_ict, 75))]
# p11_ict_low_lowrisk = p11_ict_risk[(d_ict_risk <= np.percentile(d_ict_risk, 25)) * (d_risk_ict <= np.percentile(d_risk_ict, 25))]
# n1 = len(p11_ict_low_highrisk)
# u1 = np.mean(p11_ict_low_highrisk)
# n2 = len(p11_ict_low_lowrisk)
# u2 = np.mean(p11_ict_low_lowrisk)
# s1, s2 = np.var(p11_ict_low_highrisk, ddof=1), np.var(p11_ict_low_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("ict low highrisk lowrisk d p11:", d)

# p10_ict_low_highrisk = p10_ict_risk[(d_ict_risk <= np.percentile(d_ict_risk, 25)) * (d_risk_ict >= np.percentile(d_risk_ict, 75))]
# p10_ict_low_lowrisk = p10_ict_risk[(d_ict_risk <= np.percentile(d_ict_risk, 25)) * (d_risk_ict <= np.percentile(d_risk_ict, 25))]
# n1 = len(p10_ict_low_highrisk)
# u1 = np.mean(p10_ict_low_highrisk)
# n2 = len(p10_ict_low_lowrisk)
# u2 = np.mean(p10_ict_low_lowrisk)
# s1, s2 = np.var(p10_ict_low_highrisk, ddof=1), np.var(p10_ict_low_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("ict low highrisk lowrisk d p10:", d)

# p01_ict_low_highrisk = p01_ict_risk[(d_ict_risk <= np.percentile(d_ict_risk, 25)) * (d_risk_ict >= np.percentile(d_risk_ict, 75))]
# p01_ict_low_lowrisk = p01_ict_risk[(d_ict_risk <= np.percentile(d_ict_risk, 25)) * (d_risk_ict <= np.percentile(d_risk_ict, 25))]
# n1 = len(p01_ict_low_highrisk)
# u1 = np.mean(p01_ict_low_highrisk)
# n2 = len(p01_ict_low_lowrisk)
# u2 = np.mean(p01_ict_low_lowrisk)
# s1, s2 = np.var(p01_ict_low_highrisk, ddof=1), np.var(p01_ict_low_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("ict low highrisk lowrisk d p01:", d)

# p00_ict_low_highrisk = p00_ict_risk[(d_ict_risk <= np.percentile(d_ict_risk, 25)) * (d_risk_ict >= np.percentile(d_risk_ict, 75))]
# p00_ict_low_lowrisk = p00_ict_risk[(d_ict_risk <= np.percentile(d_ict_risk, 25)) * (d_risk_ict <= np.percentile(d_risk_ict, 25))]
# n1 = len(p00_ict_low_highrisk)
# u1 = np.mean(p00_ict_low_highrisk)
# n2 = len(p00_ict_low_lowrisk)
# u2 = np.mean(p00_ict_low_lowrisk)
# s1, s2 = np.var(p00_ict_low_highrisk, ddof=1), np.var(p00_ict_low_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("ict low highrisk lowrisk d p00:", d)

# c0_ict_low_highrisk = coop_oneshot_ict_risk[(d_ict_risk <= np.percentile(d_ict_risk, 25)) * (d_risk_ict >= np.percentile(d_risk_ict, 75))]
# c0_ict_low_lowrisk = coop_oneshot_ict_risk[(d_ict_risk <= np.percentile(d_ict_risk, 25)) * (d_risk_ict <= np.percentile(d_risk_ict, 25))]
# n1 = len(c0_ict_low_highrisk)
# u1 = np.mean(c0_ict_low_highrisk)
# n2 = len(c0_ict_low_lowrisk)
# u2 = np.mean(c0_ict_low_lowrisk)
# s1, s2 = np.var(c0_ict_low_highrisk, ddof=1), np.var(c0_ict_low_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len lowrisk: ", n1)
# print("len highrisk: ", n2)
# print("ict low lowrisk highrisk d c0:", d)

# c_ict_low_highrisk = coop_total_ict_risk[(d_ict_risk <= np.percentile(d_ict_risk, 25)) * (d_risk_ict >= np.percentile(d_risk_ict, 75))]
# c_ict_low_lowrisk = coop_total_ict_risk[(d_ict_risk <= np.percentile(d_ict_risk, 25)) * (d_risk_ict <= np.percentile(d_risk_ict, 25))]
# n1 = len(c_ict_low_lowrisk)
# u1 = np.mean(c_ict_low_lowrisk)
# n2 = len(c_ict_low_highrisk)
# u2 = np.mean(c_ict_low_highrisk)
# s1, s2 = np.var(c_ict_low_lowrisk, ddof=1), np.var(c_ict_low_highrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len lowrisk: ", n1)
# print("len highrisk: ", n2)
# print("ict low lowrisk highrisk d c:", d)

# r_ict_low_highrisk = r_ict_risk[(d_ict_risk <= np.percentile(d_ict_risk, 25)) * (d_risk_ict >= np.percentile(d_risk_ict, 75))]
# r_ict_low_lowrisk = r_ict_risk[(d_ict_risk <= np.percentile(d_ict_risk, 25)) * (d_risk_ict <= np.percentile(d_risk_ict, 25))]
# n1 = len(r_ict_low_lowrisk)
# u1 = np.mean(r_ict_low_lowrisk)
# n2 = len(r_ict_low_highrisk)
# u2 = np.mean(r_ict_low_highrisk)
# s1, s2 = np.var(r_ict_low_lowrisk, ddof=1), np.var(r_ict_low_highrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len lowrisk: ", n1)
# print("len highrisk: ", n2)
# print("ict low lowrisk highrisk d r:", d)
# print()
# print()

# p0_ict_high_highrisk = p0_ict_risk[(d_ict_risk >= np.percentile(d_ict_risk, 75)) * (d_risk_ict >= np.percentile(d_risk_ict, 75))]
# p0_ict_high_lowrisk = p0_ict_risk[(d_ict_risk >= np.percentile(d_ict_risk, 75)) * (d_risk_ict <= np.percentile(d_risk_ict, 25))]
# n1 = len(p0_ict_high_highrisk)
# u1 = np.mean(p0_ict_high_highrisk)
# n2 = len(p0_ict_high_lowrisk)
# u2 = np.mean(p0_ict_high_lowrisk)
# s1, s2 = np.var(p0_ict_high_highrisk, ddof=1), np.var(p0_ict_high_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("ict high highrisk lowrisk d p0:", d)

# p11_ict_high_highrisk = p11_ict_risk[(d_ict_risk >= np.percentile(d_ict_risk, 75)) * (d_risk_ict >= np.percentile(d_risk_ict, 75))]
# p11_ict_high_lowrisk = p11_ict_risk[(d_ict_risk >= np.percentile(d_ict_risk, 75)) * (d_risk_ict <= np.percentile(d_risk_ict, 25))]
# n1 = len(p11_ict_high_highrisk)
# u1 = np.mean(p11_ict_high_highrisk)
# n2 = len(p11_ict_high_lowrisk)
# u2 = np.mean(p11_ict_high_lowrisk)
# s1, s2 = np.var(p11_ict_high_highrisk, ddof=1), np.var(p11_ict_high_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("ict high highrisk lowrisk d p11:", d)

# p10_ict_high_highrisk = p10_ict_risk[(d_ict_risk >= np.percentile(d_ict_risk, 75)) * (d_risk_ict >= np.percentile(d_risk_ict, 75))]
# p10_ict_high_lowrisk = p10_ict_risk[(d_ict_risk >= np.percentile(d_ict_risk, 75)) * (d_risk_ict <= np.percentile(d_risk_ict, 25))]
# n1 = len(p10_ict_high_highrisk)
# u1 = np.mean(p10_ict_high_highrisk)
# n2 = len(p10_ict_high_lowrisk)
# u2 = np.mean(p10_ict_high_lowrisk)
# s1, s2 = np.var(p10_ict_high_highrisk, ddof=1), np.var(p10_ict_high_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("ict high highrisk lowrisk d p10:", d)

# p01_ict_high_highrisk = p01_ict_risk[(d_ict_risk >= np.percentile(d_ict_risk, 75)) * (d_risk_ict >= np.percentile(d_risk_ict, 75))]
# p01_ict_high_lowrisk = p01_ict_risk[(d_ict_risk >= np.percentile(d_ict_risk, 75)) * (d_risk_ict <= np.percentile(d_risk_ict, 25))]
# n1 = len(p01_ict_high_highrisk)
# u1 = np.mean(p01_ict_high_highrisk)
# n2 = len(p01_ict_high_lowrisk)
# u2 = np.mean(p01_ict_high_lowrisk)
# s1, s2 = np.var(p01_ict_high_highrisk, ddof=1), np.var(p01_ict_high_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("ict high highrisk lowrisk d p01:", d)

# p00_ict_high_highrisk = p00_ict_risk[(d_ict_risk >= np.percentile(d_ict_risk, 75)) * (d_risk_ict >= np.percentile(d_risk_ict, 75))]
# p00_ict_high_lowrisk = p00_ict_risk[(d_ict_risk >= np.percentile(d_ict_risk, 75)) * (d_risk_ict <= np.percentile(d_risk_ict, 25))]
# n1 = len(p00_ict_high_highrisk)
# u1 = np.mean(p00_ict_high_highrisk)
# n2 = len(p00_ict_high_lowrisk)
# u2 = np.mean(p00_ict_high_lowrisk)
# s1, s2 = np.var(p00_ict_high_highrisk, ddof=1), np.var(p00_ict_high_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len highrisk: ", n1)
# print("len lowrisk: ", n2)
# print("ict high highrisk lowrisk d p00:", d)

# c0_ict_high_lowrisk = coop_oneshot_ict_risk[(d_ict_risk >= np.percentile(d_ict_risk, 75)) * (d_risk_ict <= np.percentile(d_risk_ict, 25))]
# c0_ict_high_highrisk = coop_oneshot_ict_risk[(d_ict_risk >= np.percentile(d_ict_risk, 75)) * (d_risk_ict >= np.percentile(d_risk_ict, 75))]
# n1 = len(c0_ict_high_highrisk)
# u1 = np.mean(c0_ict_high_highrisk)
# n2 = len(c0_ict_high_lowrisk)
# u2 = np.mean(c0_ict_high_lowrisk)
# s1, s2 = np.var(c0_ict_high_highrisk, ddof=1), np.var(c0_ict_high_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len highrisk: ", n1)
# print("len highrisk: ", n2)
# print("ict high highrisk highrisk d c0:", d)

# c_ict_high_lowrisk = coop_total_ict_risk[(d_ict_risk >= np.percentile(d_ict_risk, 75)) * (d_risk_ict <= np.percentile(d_risk_ict, 25))]
# c_ict_high_highrisk = coop_total_ict_risk[(d_ict_risk >= np.percentile(d_ict_risk, 75)) * (d_risk_ict >= np.percentile(d_risk_ict, 75))]
# n1 = len(c_ict_high_highrisk)
# u1 = np.mean(c_ict_high_highrisk)
# n2 = len(c_ict_high_lowrisk)
# u2 = np.mean(c_ict_high_lowrisk)
# s1, s2 = np.var(c_ict_high_highrisk, ddof=1), np.var(c_ict_high_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len highrisk: ", n1)
# print("len highrisk: ", n2)
# print("ict high highrisk highrisk d c:", d)

# r_ict_high_lowrisk = r_ict_risk[(d_ict_risk >= np.percentile(d_ict_risk, 75)) * (d_risk_ict <= np.percentile(d_risk_ict, 25))]
# r_ict_high_highrisk = r_ict_risk[(d_ict_risk >= np.percentile(d_ict_risk, 75)) * (d_risk_ict >= np.percentile(d_risk_ict, 75))]
# n1 = len(r_ict_high_highrisk)
# u1 = np.mean(r_ict_high_highrisk)
# n2 = len(r_ict_high_lowrisk)
# u2 = np.mean(r_ict_high_lowrisk)
# s1, s2 = np.var(r_ict_high_highrisk, ddof=1), np.var(r_ict_high_lowrisk, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len highrisk: ", n1)
# print("len highrisk: ", n2)
# print("ict high highrisk highrisk d r:", d)
# print("len total r_ict_risk:", len(r_ict_risk))
# print()
# print()
# # # Inhibitory Control total correct trust
# # coop_oneshot_trust_ict = coop_oneshot[(d_trust == d_trust) * (d_ict == d_ict)]
# # coop_total_trust_ict = coop_total[(d_trust == d_trust) * (d_ict == d_ict)]
# # r_trust_ict = r[(d_trust == d_trust) * (d_ict == d_ict)]
# # coop_oneshot_ict_trust = coop_oneshot[(d_ict == d_ict) * (d_trust == d_trust)]
# # coop_total_ict_trust = coop_total[(d_ict == d_ict) * (d_trust == d_trust)]
# # r_ict_trust = r[(d_ict == d_ict) * (d_trust == d_trust)]

# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([coop_oneshot_trust_ict[(d_trust_ict >= np.percentile(d_trust_ict, 75)) * (d_ict_trust >= np.percentile(d_ict_trust, 75))]/100, 
# #                   coop_total_trust_ict[(d_trust_ict >= np.percentile(d_trust_ict, 75)) * (d_ict_trust >= np.percentile(d_ict_trust, 75))]/500, 
# #                   r_trust_ict[(d_trust_ict >= np.percentile(d_trust_ict, 75)) * (d_ict_trust >= np.percentile(d_ict_trust, 75))]/200],
# #                   positions=[0.5,5.5,10.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))
# # bp2 = ax.boxplot([coop_oneshot_trust_ict[(d_trust_ict <= np.percentile(d_trust_ict, 25)) * (d_ict_trust >= np.percentile(d_ict_trust, 75))]/100, 
# #                   coop_total_trust_ict[(d_trust_ict <= np.percentile(d_trust_ict, 25)) * (d_ict_trust >= np.percentile(d_ict_trust, 75))]/500, 
# #                   r_trust_ict[(d_trust_ict <= np.percentile(d_trust_ict, 25)) * (d_ict_trust >= np.percentile(d_ict_trust, 75))]/200],
# #                   positions=[1.5,6.5,11.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C1"))
# # bp3 = ax.boxplot([coop_oneshot_trust_ict[(d_trust_ict >= np.percentile(d_trust_ict, 75)) * (d_ict_trust <= np.percentile(d_ict_trust, 25))]/100, 
# #                   coop_total_trust_ict[(d_trust_ict >= np.percentile(d_trust_ict, 75)) * (d_ict_trust <= np.percentile(d_ict_trust, 25))]/500, 
# #                   r_trust_ict[(d_trust_ict >= np.percentile(d_trust_ict, 75)) * (d_ict_trust <= np.percentile(d_ict_trust, 25))]/200],
# #                   positions=[2.5,7.5,12.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))
# # bp4 = ax.boxplot([coop_oneshot_trust_ict[(d_trust_ict <= np.percentile(d_trust_ict, 25)) * (d_ict_trust <= np.percentile(d_ict_trust, 25))]/100, 
# #                   coop_total_trust_ict[(d_trust_ict <= np.percentile(d_trust_ict, 25)) * (d_ict_trust <= np.percentile(d_ict_trust, 25))]/500, 
# #                   r_trust_ict[(d_trust_ict <= np.percentile(d_trust_ict, 25)) * (d_ict_trust <= np.percentile(d_ict_trust, 25))]/200],
# #                   positions=[3.5,8.5,13.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C3"))
# # plt.xticks([2, 7, 12])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
# #         ['High trust, High Inhibitory Control Score', 'Low trust, High Inhibitory Control Score', 'High trust, Low Inhibitory Control Score', 'Low trust, Low Inhibitory Control Score'],
# #         loc='upper right')

# # ax.set_xlim(0,15)
# # plt.savefig('box_new_hhll/ict_trust.png', bbox_inches='tight', dpi = 300)

# # # Inhibitory Control total correct trust
# # coop_oneshot_trust_icrt = coop_oneshot[(d_trust == d_trust) * (d_icrt == d_icrt)]
# # coop_total_trust_icrt = coop_total[(d_trust == d_trust) * (d_icrt == d_icrt)]
# # r_trust_icrt = r[(d_trust == d_trust) * (d_icrt == d_icrt)]
# # coop_oneshot_icrt_trust = coop_oneshot[(d_icrt == d_icrt) * (d_trust == d_trust)]
# # coop_total_icrt_trust = coop_total[(d_icrt == d_icrt) * (d_trust == d_trust)]
# # r_icrt_trust = r[(d_icrt == d_icrt) * (d_trust == d_trust)]

# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([coop_oneshot_trust_icrt[(d_trust_icrt >= np.percentile(d_trust_icrt, 75)) * (d_icrt_trust >= np.percentile(d_icrt_trust, 75))]/100, 
# #                   coop_total_trust_icrt[(d_trust_icrt >= np.percentile(d_trust_icrt, 75)) * (d_icrt_trust >= np.percentile(d_icrt_trust, 75))]/500, 
# #                   r_trust_icrt[(d_trust_icrt >= np.percentile(d_trust_icrt, 75)) * (d_icrt_trust >= np.percentile(d_icrt_trust, 75))]/200],
# #                   positions=[0.5,5.5,10.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))
# # bp2 = ax.boxplot([coop_oneshot_trust_icrt[(d_trust_icrt <= np.percentile(d_trust_icrt, 25)) * (d_icrt_trust >= np.percentile(d_icrt_trust, 75))]/100, 
# #                   coop_total_trust_icrt[(d_trust_icrt <= np.percentile(d_trust_icrt, 25)) * (d_icrt_trust >= np.percentile(d_icrt_trust, 75))]/500, 
# #                   r_trust_icrt[(d_trust_icrt <= np.percentile(d_trust_icrt, 25)) * (d_icrt_trust >= np.percentile(d_icrt_trust, 75))]/200],
# #                   positions=[1.5,6.5,11.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C1"))
# # bp3 = ax.boxplot([coop_oneshot_trust_icrt[(d_trust_icrt >= np.percentile(d_trust_icrt, 75)) * (d_icrt_trust <= np.percentile(d_icrt_trust, 25))]/100, 
# #                   coop_total_trust_icrt[(d_trust_icrt >= np.percentile(d_trust_icrt, 75)) * (d_icrt_trust <= np.percentile(d_icrt_trust, 25))]/500, 
# #                   r_trust_icrt[(d_trust_icrt >= np.percentile(d_trust_icrt, 75)) * (d_icrt_trust <= np.percentile(d_icrt_trust, 25))]/200],
# #                   positions=[2.5,7.5,12.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))
# # bp4 = ax.boxplot([coop_oneshot_trust_icrt[(d_trust_icrt <= np.percentile(d_trust_icrt, 25)) * (d_icrt_trust <= np.percentile(d_icrt_trust, 25))]/100, 
# #                   coop_total_trust_icrt[(d_trust_icrt <= np.percentile(d_trust_icrt, 25)) * (d_icrt_trust <= np.percentile(d_icrt_trust, 25))]/500, 
# #                   r_trust_icrt[(d_trust_icrt <= np.percentile(d_trust_icrt, 25)) * (d_icrt_trust <= np.percentile(d_icrt_trust, 25))]/200],
# #                   positions=[3.5,8.5,13.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C3"))
# # plt.xticks([2, 7, 12])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
# #         ['High trust, High Inhibitory Control RT', 'Low trust, High Inhibitory Control RT', 'High trust, Low Inhibitory Control RT', 'Low trust, Low Inhibitory Control RT'],
# #         loc='upper right')

# # ax.set_xlim(0,15)
# # plt.savefig('box_new_hhll/icrt_trust.png', bbox_inches='tight', dpi = 300)

# p0_ict_trust = p0[(d_trust == d_trust) * (d_ict == d_ict)]
# p11_ict_trust = p11[(d_trust == d_trust) * (d_ict == d_ict)]
# p10_ict_trust = p10[(d_trust == d_trust) * (d_ict == d_ict)]
# p01_ict_trust = p01[(d_trust == d_trust) * (d_ict == d_ict)]
# p00_ict_trust = p00[(d_trust == d_trust) * (d_ict == d_ict)]
# coop_oneshot_ict_trust = coop_oneshot[(d_trust == d_trust) * (d_ict == d_ict)]
# coop_total_ict_trust = coop_total[(d_trust == d_trust) * (d_ict == d_ict)]
# r_ict_trust = r[(d_trust == d_trust) * (d_ict == d_ict)]

# p0_ict_low_hightrust = p0_ict_trust[(d_ict_trust <= np.percentile(d_ict_trust, 25)) * (d_trust_ict >= np.percentile(d_trust_ict, 75))]
# p0_ict_low_lowtrust = p0_ict_trust[(d_ict_trust <= np.percentile(d_ict_trust, 25)) * (d_trust_ict <= np.percentile(d_trust_ict, 25))]
# n1 = len(p0_ict_low_hightrust)
# u1 = np.mean(p0_ict_low_hightrust)
# n2 = len(p0_ict_low_lowtrust)
# u2 = np.mean(p0_ict_low_lowtrust)
# s1, s2 = np.var(p0_ict_low_hightrust, ddof=1), np.var(p0_ict_low_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("ict low hightrust lowtrust d p0:", d)

# p11_ict_low_hightrust = p11_ict_trust[(d_ict_trust <= np.percentile(d_ict_trust, 25)) * (d_trust_ict >= np.percentile(d_trust_ict, 75))]
# p11_ict_low_lowtrust = p11_ict_trust[(d_ict_trust <= np.percentile(d_ict_trust, 25)) * (d_trust_ict <= np.percentile(d_trust_ict, 25))]
# n1 = len(p11_ict_low_hightrust)
# u1 = np.mean(p11_ict_low_hightrust)
# n2 = len(p11_ict_low_lowtrust)
# u2 = np.mean(p11_ict_low_lowtrust)
# s1, s2 = np.var(p11_ict_low_hightrust, ddof=1), np.var(p11_ict_low_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("ict low hightrust lowtrust d p11:", d)

# p10_ict_low_hightrust = p10_ict_trust[(d_ict_trust <= np.percentile(d_ict_trust, 25)) * (d_trust_ict >= np.percentile(d_trust_ict, 75))]
# p10_ict_low_lowtrust = p10_ict_trust[(d_ict_trust <= np.percentile(d_ict_trust, 25)) * (d_trust_ict <= np.percentile(d_trust_ict, 25))]
# n1 = len(p10_ict_low_hightrust)
# u1 = np.mean(p10_ict_low_hightrust)
# n2 = len(p10_ict_low_lowtrust)
# u2 = np.mean(p10_ict_low_lowtrust)
# s1, s2 = np.var(p10_ict_low_hightrust, ddof=1), np.var(p10_ict_low_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("ict low hightrust lowtrust d p10:", d)

# p01_ict_low_hightrust = p01_ict_trust[(d_ict_trust <= np.percentile(d_ict_trust, 25)) * (d_trust_ict >= np.percentile(d_trust_ict, 75))]
# p01_ict_low_lowtrust = p01_ict_trust[(d_ict_trust <= np.percentile(d_ict_trust, 25)) * (d_trust_ict <= np.percentile(d_trust_ict, 25))]
# n1 = len(p01_ict_low_hightrust)
# u1 = np.mean(p01_ict_low_hightrust)
# n2 = len(p01_ict_low_lowtrust)
# u2 = np.mean(p01_ict_low_lowtrust)
# s1, s2 = np.var(p01_ict_low_hightrust, ddof=1), np.var(p01_ict_low_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("ict low hightrust lowtrust d p01:", d)

# p00_ict_low_hightrust = p00_ict_trust[(d_ict_trust <= np.percentile(d_ict_trust, 25)) * (d_trust_ict >= np.percentile(d_trust_ict, 75))]
# p00_ict_low_lowtrust = p00_ict_trust[(d_ict_trust <= np.percentile(d_ict_trust, 25)) * (d_trust_ict <= np.percentile(d_trust_ict, 25))]
# n1 = len(p00_ict_low_hightrust)
# u1 = np.mean(p00_ict_low_hightrust)
# n2 = len(p00_ict_low_lowtrust)
# u2 = np.mean(p00_ict_low_lowtrust)
# s1, s2 = np.var(p00_ict_low_hightrust, ddof=1), np.var(p00_ict_low_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("ict low hightrust lowtrust d p00:", d)

# c0_ict_low_hightrust = coop_oneshot_ict_trust[(d_ict_trust <= np.percentile(d_ict_trust, 25)) * (d_trust_ict >= np.percentile(d_trust_ict, 75))]
# c0_ict_low_lowtrust = coop_oneshot_ict_trust[(d_ict_trust <= np.percentile(d_ict_trust, 25)) * (d_trust_ict <= np.percentile(d_trust_ict, 25))]
# n1 = len(c0_ict_low_hightrust)
# u1 = np.mean(c0_ict_low_hightrust)
# n2 = len(c0_ict_low_lowtrust)
# u2 = np.mean(c0_ict_low_lowtrust)
# s1, s2 = np.var(c0_ict_low_hightrust, ddof=1), np.var(c0_ict_low_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len lowtrust: ", n1)
# print("len hightrust: ", n2)
# print("ict low lowtrust hightrust d c0:", d)

# c_ict_low_hightrust = coop_total_ict_trust[(d_ict_trust <= np.percentile(d_ict_trust, 25)) * (d_trust_ict >= np.percentile(d_trust_ict, 75))]
# c_ict_low_lowtrust = coop_total_ict_trust[(d_ict_trust <= np.percentile(d_ict_trust, 25)) * (d_trust_ict <= np.percentile(d_trust_ict, 25))]
# n1 = len(c_ict_low_lowtrust)
# u1 = np.mean(c_ict_low_lowtrust)
# n2 = len(c_ict_low_hightrust)
# u2 = np.mean(c_ict_low_hightrust)
# s1, s2 = np.var(c_ict_low_lowtrust, ddof=1), np.var(c_ict_low_hightrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len lowtrust: ", n1)
# print("len hightrust: ", n2)
# print("ict low lowtrust hightrust d c:", d)

# r_ict_low_hightrust = r_ict_trust[(d_ict_trust <= np.percentile(d_ict_trust, 25)) * (d_trust_ict >= np.percentile(d_trust_ict, 75))]
# r_ict_low_lowtrust = r_ict_trust[(d_ict_trust <= np.percentile(d_ict_trust, 25)) * (d_trust_ict <= np.percentile(d_trust_ict, 25))]
# n1 = len(r_ict_low_lowtrust)
# u1 = np.mean(r_ict_low_lowtrust)
# n2 = len(r_ict_low_hightrust)
# u2 = np.mean(r_ict_low_hightrust)
# s1, s2 = np.var(r_ict_low_lowtrust, ddof=1), np.var(r_ict_low_hightrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len lowtrust: ", n1)
# print("len hightrust: ", n2)
# print("ict low lowtrust hightrust d r:", d)
# print()
# print()

# p0_ict_high_hightrust = p0_ict_trust[(d_ict_trust >= np.percentile(d_ict_trust, 75)) * (d_trust_ict >= np.percentile(d_trust_ict, 75))]
# p0_ict_high_lowtrust = p0_ict_trust[(d_ict_trust >= np.percentile(d_ict_trust, 75)) * (d_trust_ict <= np.percentile(d_trust_ict, 25))]
# n1 = len(p0_ict_high_hightrust)
# u1 = np.mean(p0_ict_high_hightrust)
# n2 = len(p0_ict_high_lowtrust)
# u2 = np.mean(p0_ict_high_lowtrust)
# s1, s2 = np.var(p0_ict_high_hightrust, ddof=1), np.var(p0_ict_high_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("ict high hightrust lowtrust d p0:", d)

# p11_ict_high_hightrust = p11_ict_trust[(d_ict_trust >= np.percentile(d_ict_trust, 75)) * (d_trust_ict >= np.percentile(d_trust_ict, 75))]
# p11_ict_high_lowtrust = p11_ict_trust[(d_ict_trust >= np.percentile(d_ict_trust, 75)) * (d_trust_ict <= np.percentile(d_trust_ict, 25))]
# n1 = len(p11_ict_high_hightrust)
# u1 = np.mean(p11_ict_high_hightrust)
# n2 = len(p11_ict_high_lowtrust)
# u2 = np.mean(p11_ict_high_lowtrust)
# s1, s2 = np.var(p11_ict_high_hightrust, ddof=1), np.var(p11_ict_high_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("ict high hightrust lowtrust d p11:", d)

# p10_ict_high_hightrust = p10_ict_trust[(d_ict_trust >= np.percentile(d_ict_trust, 75)) * (d_trust_ict >= np.percentile(d_trust_ict, 75))]
# p10_ict_high_lowtrust = p10_ict_trust[(d_ict_trust >= np.percentile(d_ict_trust, 75)) * (d_trust_ict <= np.percentile(d_trust_ict, 25))]
# n1 = len(p10_ict_high_hightrust)
# u1 = np.mean(p10_ict_high_hightrust)
# n2 = len(p10_ict_high_lowtrust)
# u2 = np.mean(p10_ict_high_lowtrust)
# s1, s2 = np.var(p10_ict_high_hightrust, ddof=1), np.var(p10_ict_high_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("ict high hightrust lowtrust d p10:", d)

# p01_ict_high_hightrust = p01_ict_trust[(d_ict_trust >= np.percentile(d_ict_trust, 75)) * (d_trust_ict >= np.percentile(d_trust_ict, 75))]
# p01_ict_high_lowtrust = p01_ict_trust[(d_ict_trust >= np.percentile(d_ict_trust, 75)) * (d_trust_ict <= np.percentile(d_trust_ict, 25))]
# n1 = len(p01_ict_high_hightrust)
# u1 = np.mean(p01_ict_high_hightrust)
# n2 = len(p01_ict_high_lowtrust)
# u2 = np.mean(p01_ict_high_lowtrust)
# s1, s2 = np.var(p01_ict_high_hightrust, ddof=1), np.var(p01_ict_high_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("ict high hightrust lowtrust d p01:", d)

# p00_ict_high_hightrust = p00_ict_trust[(d_ict_trust >= np.percentile(d_ict_trust, 75)) * (d_trust_ict >= np.percentile(d_trust_ict, 75))]
# p00_ict_high_lowtrust = p00_ict_trust[(d_ict_trust >= np.percentile(d_ict_trust, 75)) * (d_trust_ict <= np.percentile(d_trust_ict, 25))]
# n1 = len(p00_ict_high_hightrust)
# u1 = np.mean(p00_ict_high_hightrust)
# n2 = len(p00_ict_high_lowtrust)
# u2 = np.mean(p00_ict_high_lowtrust)
# s1, s2 = np.var(p00_ict_high_hightrust, ddof=1), np.var(p00_ict_high_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len hightrust: ", n1)
# print("len lowtrust: ", n2)
# print("ict high hightrust lowtrust d p00:", d)

# c0_ict_high_lowtrust = coop_oneshot_ict_trust[(d_ict_trust >= np.percentile(d_ict_trust, 75)) * (d_trust_ict <= np.percentile(d_trust_ict, 25))]
# c0_ict_high_hightrust = coop_oneshot_ict_trust[(d_ict_trust >= np.percentile(d_ict_trust, 75)) * (d_trust_ict >= np.percentile(d_trust_ict, 75))]
# n1 = len(c0_ict_high_hightrust)
# u1 = np.mean(c0_ict_high_hightrust)
# n2 = len(c0_ict_high_lowtrust)
# u2 = np.mean(c0_ict_high_lowtrust)
# s1, s2 = np.var(c0_ict_high_hightrust, ddof=1), np.var(c0_ict_high_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s 
# #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len hightrust: ", n1)
# print("len hightrust: ", n2)
# print("ict high hightrust hightrust d c0:", d)

# c_ict_high_lowtrust = coop_total_ict_trust[(d_ict_trust >= np.percentile(d_ict_trust, 75)) * (d_trust_ict <= np.percentile(d_trust_ict, 25))]
# c_ict_high_hightrust = coop_total_ict_trust[(d_ict_trust >= np.percentile(d_ict_trust, 75)) * (d_trust_ict >= np.percentile(d_trust_ict, 75))]
# n1 = len(c_ict_high_hightrust)
# u1 = np.mean(c_ict_high_hightrust)
# n2 = len(c_ict_high_lowtrust)
# u2 = np.mean(c_ict_high_lowtrust)
# s1, s2 = np.var(c_ict_high_hightrust, ddof=1), np.var(c_ict_high_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len hightrust: ", n1)
# print("len hightrust: ", n2)
# print("ict high hightrust hightrust d c:", d)

# r_ict_high_lowtrust = r_ict_trust[(d_ict_trust >= np.percentile(d_ict_trust, 75)) * (d_trust_ict <= np.percentile(d_trust_ict, 25))]
# r_ict_high_hightrust = r_ict_trust[(d_ict_trust >= np.percentile(d_ict_trust, 75)) * (d_trust_ict >= np.percentile(d_trust_ict, 75))]
# n1 = len(r_ict_high_hightrust)
# u1 = np.mean(r_ict_high_hightrust)
# n2 = len(r_ict_high_lowtrust)
# u2 = np.mean(r_ict_high_lowtrust)
# s1, s2 = np.var(r_ict_high_hightrust, ddof=1), np.var(r_ict_high_lowtrust, ddof=1)
# s = np.sqrt(((n1 - 1) * (s1) + (n2 - 1) * (s2)) / (n1 + n2 - 2))
# d = (u1 - u2) / s #We are doing the negative effect size which means that the signs are wrong
# # print("ict u1:", u1, "ict u2:", u2, "ict s:", s)
# print("len hightrust: ", n1)
# print("len hightrust: ", n2)
# print("ict high hightrust hightrust d r:", d)
# print("len total r_ict_trust:", len(r_ict_trust))
# print()
# print()
# # # Inhibitory Control total correct trust
# # coop_oneshot_trust_ict = coop_oneshot[(d_trust == d_trust) * (d_ict == d_ict)]
# # coop_total_trust_ict = coop_total[(d_trust == d_trust) * (d_ict == d_ict)]
# # r_trust_ict = r[(d_trust == d_trust) * (d_ict == d_ict)]

# # coop_oneshot_ict_trust = coop_oneshot[(d_ict == d_ict) * (d_trust == d_trust)]
# # coop_total_ict_trust = coop_total[(d_ict == d_ict) * (d_trust == d_trust)]
# # r_ict_trust = r[(d_ict == d_ict) * (d_trust == d_trust)]

# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([coop_oneshot_trust_ict[(d_trust_ict >= np.percentile(d_trust_ict, 75)) * (d_ict_trust >= np.percentile(d_ict_trust, 75))]/100, 
# #                   coop_total_trust_ict[(d_trust_ict >= np.percentile(d_trust_ict, 75)) * (d_ict_trust >= np.percentile(d_ict_trust, 75))]/500, 
# #                   r_trust_ict[(d_trust_ict >= np.percentile(d_trust_ict, 75)) * (d_ict_trust >= np.percentile(d_ict_trust, 75))]/200],
# #                   positions=[0.5,5.5,10.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))
# # bp2 = ax.boxplot([coop_oneshot_trust_ict[(d_trust_ict <= np.percentile(d_trust_ict, 25)) * (d_ict_trust >= np.percentile(d_ict_trust, 75))]/100, 
# #                   coop_total_trust_ict[(d_trust_ict <= np.percentile(d_trust_ict, 25)) * (d_ict_trust >= np.percentile(d_ict_trust, 75))]/500, 
# #                   r_trust_ict[(d_trust_ict <= np.percentile(d_trust_ict, 25)) * (d_ict_trust >= np.percentile(d_ict_trust, 75))]/200],
# #                   positions=[1.5,6.5,11.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C1"))
# # bp3 = ax.boxplot([coop_oneshot_trust_ict[(d_trust_ict >= np.percentile(d_trust_ict, 75)) * (d_ict_trust <= np.percentile(d_ict_trust, 25))]/100, 
# #                   coop_total_trust_ict[(d_trust_ict >= np.percentile(d_trust_ict, 75)) * (d_ict_trust <= np.percentile(d_ict_trust, 25))]/500, 
# #                   r_trust_ict[(d_trust_ict >= np.percentile(d_trust_ict, 75)) * (d_ict_trust <= np.percentile(d_ict_trust, 25))]/200],
# #                   positions=[2.5,7.5,12.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))
# # bp4 = ax.boxplot([coop_oneshot_trust_ict[(d_trust_ict <= np.percentile(d_trust_ict, 25)) * (d_ict_trust <= np.percentile(d_ict_trust, 25))]/100, 
# #                   coop_total_trust_ict[(d_trust_ict <= np.percentile(d_trust_ict, 25)) * (d_ict_trust <= np.percentile(d_ict_trust, 25))]/500, 
# #                   r_trust_ict[(d_trust_ict <= np.percentile(d_trust_ict, 25)) * (d_ict_trust <= np.percentile(d_ict_trust, 25))]/200],
# #                   positions=[3.5,8.5,13.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C3"))
# # plt.xticks([2, 7, 12])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
# #         ['High Trust, High Inhibitory Control Score', 'Low Trust, High Inhibitory Control Score', 'High Trust, Low Inhibitory Control Score', 'Low Trust, Low Inhibitory Control Score'],
# #         loc='upper right')

# # ax.set_xlim(0,15)
# # plt.savefig('box_new_hhll/ict_trust.png', bbox_inches='tight', dpi = 300)

# # # Inhibitory Control total correct trust
# # coop_oneshot_trust_icrt = coop_oneshot[(d_trust == d_trust) * (d_icrt == d_icrt)]
# # coop_total_trust_icrt = coop_total[(d_trust == d_trust) * (d_icrt == d_icrt)]
# # r_trust_icrt = r[(d_trust == d_trust) * (d_icrt == d_icrt)]
# # coop_oneshot_icrt_trust = coop_oneshot[(d_icrt == d_icrt) * (d_trust == d_trust)]
# # coop_total_icrt_trust = coop_total[(d_icrt == d_icrt) * (d_trust == d_trust)]
# # r_icrt_trust = r[(d_icrt == d_icrt) * (d_trust == d_trust)]

# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([coop_oneshot_trust_icrt[(d_trust_icrt >= np.percentile(d_trust_icrt, 75)) * (d_icrt_trust >= np.percentile(d_icrt_trust, 75))]/100, 
# #                   coop_total_trust_icrt[(d_trust_icrt >= np.percentile(d_trust_icrt, 75)) * (d_icrt_trust >= np.percentile(d_icrt_trust, 75))]/500, 
# #                   r_trust_icrt[(d_trust_icrt >= np.percentile(d_trust_icrt, 75)) * (d_icrt_trust >= np.percentile(d_icrt_trust, 75))]/200],
# #                   positions=[0.5,5.5,10.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))
# # bp2 = ax.boxplot([coop_oneshot_trust_icrt[(d_trust_icrt <= np.percentile(d_trust_icrt, 25)) * (d_icrt_trust >= np.percentile(d_icrt_trust, 75))]/100, 
# #                   coop_total_trust_icrt[(d_trust_icrt <= np.percentile(d_trust_icrt, 25)) * (d_icrt_trust >= np.percentile(d_icrt_trust, 75))]/500, 
# #                   r_trust_icrt[(d_trust_icrt <= np.percentile(d_trust_icrt, 25)) * (d_icrt_trust >= np.percentile(d_icrt_trust, 75))]/200],
# #                   positions=[1.5,6.5,11.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C1"))
# # bp3 = ax.boxplot([coop_oneshot_trust_icrt[(d_trust_icrt >= np.percentile(d_trust_icrt, 75)) * (d_icrt_trust <= np.percentile(d_icrt_trust, 25))]/100, 
# #                   coop_total_trust_icrt[(d_trust_icrt >= np.percentile(d_trust_icrt, 75)) * (d_icrt_trust <= np.percentile(d_icrt_trust, 25))]/500, 
# #                   r_trust_icrt[(d_trust_icrt >= np.percentile(d_trust_icrt, 75)) * (d_icrt_trust <= np.percentile(d_icrt_trust, 25))]/200],
# #                   positions=[2.5,7.5,12.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))
# # bp4 = ax.boxplot([coop_oneshot_trust_icrt[(d_trust_icrt <= np.percentile(d_trust_icrt, 25)) * (d_icrt_trust <= np.percentile(d_icrt_trust, 25))]/100, 
# #                   coop_total_trust_icrt[(d_trust_icrt <= np.percentile(d_trust_icrt, 25)) * (d_icrt_trust <= np.percentile(d_icrt_trust, 25))]/500, 
# #                   r_trust_icrt[(d_trust_icrt <= np.percentile(d_trust_icrt, 25)) * (d_icrt_trust <= np.percentile(d_icrt_trust, 25))]/200],
# #                   positions=[3.5,8.5,13.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C3"))
# # plt.xticks([2, 7, 12])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
# #         ['High Trust, High Inhibitory Control RT', 'Low Trust, High Inhibitory Control RT', 'High Trust, Low Inhibitory Control RT', 'Low Trust, Low Inhibitory Control RT'],
# #         loc='upper right')

# # ax.set_xlim(0,15)
# # plt.savefig('box_new_hhll/icrt_trust.png', bbox_inches='tight', dpi = 300)

# # # Inhibitory Control total correct icrt
# # coop_oneshot_icrt_ict = coop_oneshot[(d_icrt == d_icrt) * (d_ict == d_ict)]
# # coop_total_icrt_ict = coop_total[(d_icrt == d_icrt) * (d_ict == d_ict)]
# # r_icrt_ict = r[(d_icrt == d_icrt) * (d_ict == d_ict)]

# # d_icrt_ict = d_icrt_ict[(coop_total_icrt_ict == coop_total_icrt_ict) * (coop_oneshot_icrt_ict == coop_oneshot_icrt_ict)
# #                                 * (r_icrt_ict == r_icrt_ict)]
# # d_ict_icrt = d_ict_icrt[(coop_total_icrt_ict == coop_total_icrt_ict) * (coop_oneshot_icrt_ict == coop_oneshot_icrt_ict)
# #                                 * (r_icrt_ict == r_icrt_ict)]
# # coop_oneshot_icrt_ict_1 = coop_oneshot_icrt_ict[(coop_total_icrt_ict == coop_total_icrt_ict) * (coop_oneshot_icrt_ict == coop_oneshot_icrt_ict)
# #                                 * (r_icrt_ict == r_icrt_ict)]
# # coop_total_icrt_ict_1 = coop_total_icrt_ict[(coop_total_icrt_ict == coop_total_icrt_ict) * (coop_oneshot_icrt_ict == coop_oneshot_icrt_ict)
# #                                 * (r_icrt_ict == r_icrt_ict)]
# # r_icrt_ict_1 = r_icrt_ict[(coop_total_icrt_ict == coop_total_icrt_ict) * (coop_oneshot_icrt_ict == coop_oneshot_icrt_ict)
# #                                 * (r_icrt_ict == r_icrt_ict)]
# # coop_oneshot_icrt_ict = coop_oneshot_icrt_ict_1
# # coop_total_icrt_ict = coop_total_icrt_ict_1
# # r_icrt_ict = r_icrt_ict_1

# # fig, ax = plt.subplots()
# # bp1 = ax.boxplot([coop_oneshot_icrt_ict[(d_icrt_ict >= np.percentile(d_icrt_ict, 75)) * (d_ict_icrt >= np.percentile(d_ict_icrt, 75))]/100, 
# #                   coop_total_icrt_ict[(d_icrt_ict >= np.percentile(d_icrt_ict, 75)) * (d_ict_icrt >= np.percentile(d_ict_icrt, 75))]/500, 
# #                   r_icrt_ict[(d_icrt_ict >= np.percentile(d_icrt_ict, 75)) * (d_ict_icrt >= np.percentile(d_ict_icrt, 75))]/200],
# #                   positions=[0.5,5.5,10.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C0"))
# # bp2 = ax.boxplot([coop_oneshot_icrt_ict[(d_icrt_ict <= np.percentile(d_icrt_ict, 25)) * (d_ict_icrt >= np.percentile(d_ict_icrt, 75))]/100, 
# #                   coop_total_icrt_ict[(d_icrt_ict <= np.percentile(d_icrt_ict, 25)) * (d_ict_icrt >= np.percentile(d_ict_icrt, 75))]/500, 
# #                   r_icrt_ict[(d_icrt_ict <= np.percentile(d_icrt_ict, 25)) * (d_ict_icrt >= np.percentile(d_ict_icrt, 75))]/200],
# #                   positions=[1.5,6.5,11.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C1"))
# # bp3 = ax.boxplot([coop_oneshot_icrt_ict[(d_icrt_ict >= np.percentile(d_icrt_ict, 75)) * (d_ict_icrt <= np.percentile(d_ict_icrt, 25))]/100, 
# #                   coop_total_icrt_ict[(d_icrt_ict >= np.percentile(d_icrt_ict, 75)) * (d_ict_icrt <= np.percentile(d_ict_icrt, 25))]/500, 
# #                   r_icrt_ict[(d_icrt_ict >= np.percentile(d_icrt_ict, 75)) * (d_ict_icrt <= np.percentile(d_ict_icrt, 25))]/200],
# #                   positions=[2.5,7.5,12.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C2"))
# # bp4 = ax.boxplot([coop_oneshot_icrt_ict[(d_icrt_ict <= np.percentile(d_icrt_ict, 25)) * (d_ict_icrt <= np.percentile(d_ict_icrt, 25))]/100, 
# #                   coop_total_icrt_ict[(d_icrt_ict <= np.percentile(d_icrt_ict, 25)) * (d_ict_icrt <= np.percentile(d_ict_icrt, 25))]/500, 
# #                   r_icrt_ict[(d_icrt_ict <= np.percentile(d_icrt_ict, 25)) * (d_ict_icrt <= np.percentile(d_ict_icrt, 25))]/200],
# #                   positions=[3.5,8.5,13.5], notch=True, widths=0.35, labels=['C0', 'C', 'R'], 
# #                  patch_artist=True, boxprops=dict(facecolor="C3"))
# # plt.xticks([2, 7, 12])
# # ax.legend([bp1["boxes"][0], bp2["boxes"][0], bp3["boxes"][0], bp4["boxes"][0]],
# #         ['High Inhibitory Control Score, High Inhibitory Control rt', 'High Inhibitory Control Score, Low Inhibitory Control rt', 'Low Inhibitory Control Score, High Inhibitory Control rt', 'Low Inhibitory Control Score, Low Inhibitory Control rt'],
# #         loc='upper right')

# # ax.set_xlim(0,15)
# # plt.savefig('box_new_hhll/ict_icrt.png', bbox_inches='tight', dpi = 300)

# # coop_oneshot_highict_highcrt = coop_oneshot[(d_crt == d_crt) * (d_ict == d_ict)]
# # print(np.mean(coop_oneshot_highict_highcrt), len(coop_oneshot_highict_highcrt))
# # coop_oneshot_highict_highcrt = coop_oneshot_highict_highcrt[(d_crt_ict == 3) * (d_ict_crt >= np.percentile(d_ict_crt, 75))]
# # print(np.mean(coop_oneshot_highict_highcrt), len(coop_oneshot_highict_highcrt))

# # coop_oneshot_highict_lowcrt = coop_oneshot[(d_crt == d_crt) * (d_ict == d_ict)]
# # print(np.mean(coop_oneshot_highict_lowcrt), len(coop_oneshot_highict_lowcrt))
# # coop_oneshot_highict_lowcrt = coop_oneshot_highict_lowcrt[(d_crt_ict == 3) * (d_ict_crt <= np.percentile(d_ict_crt, 25))]
# # print(np.mean(coop_oneshot_highict_lowcrt), len(coop_oneshot_highict_lowcrt))

# # coop_oneshot_lowict_highcrt = coop_oneshot[(d_crt == d_crt) * (d_ict == d_ict)]
# # print(np.mean(coop_oneshot_lowict_highcrt), len(coop_oneshot_lowict_highcrt))
# # coop_oneshot_lowict_highcrt = coop_oneshot_lowict_highcrt[(d_crt_ict == 0) * (d_ict_crt >= np.percentile(d_ict_crt, 75))]
# # print(np.mean(coop_oneshot_lowict_highcrt), len(coop_oneshot_lowict_highcrt))

# # coop_oneshot_lowict_lowcrt = coop_oneshot[(d_crt == d_crt) * (d_ict == d_ict)]
# # print(np.mean(coop_oneshot_lowict_lowcrt), len(coop_oneshot_lowict_lowcrt))
# # coop_oneshot_lowict_lowcrt = coop_oneshot_lowict_lowcrt[(d_crt_ict == 0) * (d_ict_crt <= np.percentile(d_ict_crt, 25))]
# # print(np.mean(coop_oneshot_lowict_lowcrt), len(coop_oneshot_lowict_lowcrt))

# # coop_total_highict_highcrt = coop_total[(d_crt == d_crt) * (d_ict == d_ict)]
# # coop_total_highict_highcrt = coop_total_highict_highcrt[(d_crt_ict == 3) * (d_ict_crt >= np.percentile(d_ict_crt, 75))]
# # print(np.mean(coop_total_highict_highcrt)/5, len(coop_total_highict_highcrt))

# # coop_total_highict_lowcrt = coop_total[(d_crt == d_crt) * (d_ict == d_ict)]
# # coop_total_highict_lowcrt = coop_total_highict_lowcrt[(d_crt_ict == 3) * (d_ict_crt <= np.percentile(d_ict_crt, 25))]
# # print(np.mean(coop_total_highict_lowcrt)/5, len(coop_total_highict_lowcrt))

# # coop_total_lowict_highcrt = coop_total[(d_crt == d_crt) * (d_ict == d_ict)]
# # coop_total_lowict_highcrt = coop_total_lowict_highcrt[(d_crt_ict == 0) * (d_ict_crt >= np.percentile(d_ict_crt, 75))]
# # print(np.mean(coop_total_lowict_highcrt)/5, len(coop_total_lowict_highcrt))

# # coop_total_lowict_lowcrt = coop_total[(d_crt == d_crt) * (d_ict == d_ict)]
# # coop_total_lowict_lowcrt = coop_total_lowict_lowcrt[(d_crt_ict == 0) * (d_ict_crt <= np.percentile(d_ict_crt, 25))]
# # print(np.mean(coop_total_lowict_lowcrt)/5, len(coop_total_lowict_lowcrt))

# # r_highict_highcrt = r[(d_crt == d_crt) * (d_ict == d_ict)]
# # r_highict_highcrt = r_highict_highcrt[(d_crt_ict == 3) * (d_ict_crt >= np.percentile(d_ict_crt, 75))]
# # print(np.mean(r_highict_highcrt)/2, len(r_highict_highcrt))

# # r_highict_lowcrt = r[(d_crt == d_crt) * (d_ict == d_ict)]
# # r_highict_lowcrt = r_highict_lowcrt[(d_crt_ict == 3) * (d_ict_crt <= np.percentile(d_ict_crt, 25))]
# # print(np.mean(r_highict_lowcrt)/2, len(r_highict_lowcrt))

# # r_lowict_highcrt = r[(d_crt == d_crt) * (d_ict == d_ict)]
# # r_lowict_highcrt = r_lowict_highcrt[(d_crt_ict == 0) * (d_ict_crt >= np.percentile(d_ict_crt, 75))]
# # print(np.mean(r_lowict_highcrt)/2, len(r_lowict_highcrt))

# # r_lowict_lowcrt = r[(d_crt == d_crt) * (d_ict == d_ict)]
# # r_lowict_lowcrt = r_lowict_lowcrt[(d_crt_ict == 0) * (d_ict_crt <= np.percentile(d_ict_crt, 25))]
# # print(np.mean(r_lowict_lowcrt)/2, len(r_lowict_lowcrt))