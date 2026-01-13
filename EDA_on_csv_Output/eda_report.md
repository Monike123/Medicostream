# Exploratory Data Analysis Report

**Generated:** 2026-01-13 14:24:44

---

## 1. Dataset Overview

- **Shape:** 19,895 rows × 15 columns
- **Memory Usage:** 6.76 MB

---

## 2. Statistical Summary

```
         follow_up_    patient_id  originalimagewidth  originalimageheight  originalimagepixelspacing_y  originalimagepixelspacing_x   patient_age
count  19895.000000  19895.000000        19895.000000         19895.000000                 19895.000000                 19895.000000  19895.000000
mean       7.382810   3299.432470         2526.996079          2380.500377                     0.161306                     0.161306     46.937572
std       12.868801   1917.951482          316.135355           377.103219                     0.014010                     0.014010     16.956577
min        0.000000      1.000000         1646.000000          1552.000000                     0.115000                     0.115000      1.000000
25%        0.000000   1684.000000         2500.000000          2048.000000                     0.143000                     0.143000     36.000000
50%        3.000000   3264.000000         2500.000000          2048.000000                     0.168000                     0.168000     49.000000
75%        8.000000   4975.000000         2686.000000          2544.000000                     0.171000                     0.171000     59.000000
max      136.000000   6585.000000         3056.000000          3056.000000                     0.198800                     0.198800     94.000000
```

---

## 3. Correlation Matrix

```
                             follow_up_  patient_id  originalimagewidth  originalimageheight  originalimagepixelspacing_y  originalimagepixelspacing_x  patient_age
follow_up_                     1.000000    0.014161            0.122098            -0.074200                    -0.047272                    -0.047272    -0.052479
patient_id                     0.014161    1.000000           -0.117906            -0.191342                     0.203272                     0.203272    -0.107451
originalimagewidth             0.122098   -0.117906            1.000000             0.432887                    -0.771698                    -0.771698     0.102154
originalimageheight           -0.074200   -0.191342            0.432887             1.000000                    -0.800545                    -0.800545     0.029421
originalimagepixelspacing_y   -0.047272    0.203272           -0.771698            -0.800545                     1.000000                     1.000000    -0.039785
originalimagepixelspacing_x   -0.047272    0.203272           -0.771698            -0.800545                     1.000000                     1.000000    -0.039785
patient_age                   -0.052479   -0.107451            0.102154             0.029421                    -0.039785                    -0.039785     1.000000
```

---

## 4. Medical Insights

### Normal vs Abnormal
- **Normal:** 11,659 (58.6%)
- **Abnormal:** 8,236 (41.4%)

### Top Diagnoses
- **No Finding:** 11,659
- **Infiltration:** 2,902
- **Effusion:** 1,861
- **Atelectasis:** 1,801
- **Nodule:** 981
- **Pneumothorax:** 751
- **Consolidation:** 708
- **Mass:** 669
- **Cardiomegaly:** 647
- **Pleural_Thickening:** 576

---

## 5. Patient-Level Statistics

- **Total Unique Patients:** 5,914
- **Average Images per Patient:** 3.36
- **Max Images per Patient:** 102

*Report generated on 2026-01-13 at 14:24:44*
