# Baseline tuning on validation (288 tuning cohorts)

Grid SHA-256 `0e75dd66a1cd799628d3cfcc6297d926b82755cd445bf4ec6f5195a8df677edb`; criterion `cate_rmse` (lower is better).

## References

| Reference | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---|---:|---:|---:|---:|---:|
| reference:oracle_constant_ate | 0.0644 [0.0536, 0.0741] | -0.0000 [-0.0000, 0.0000] | 0.0644 [0.0536, 0.0741] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| reference:zero | 0.0991 [0.0820, 0.1157] | 0.0000 [0.0000, 0.0000] | 0.0644 [0.0536, 0.0741] | 0.0725 [0.0577, 0.0879] | 0.0000 [0.0000, 0.0000] |

## arm_mean

| # | Candidate | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---:|---|---:|---:|---:|---:|---:|
| 0 | default **(selected)** | 0.1172 [0.1078, 0.1269] | -0.0000 [-0.0000, 0.0000] | 0.0644 [0.0536, 0.0741] | 0.0825 [0.0711, 0.0947] | 0.0000 [0.0000, 0.0000] |

## aipw_constant_enet

| # | Candidate | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---:|---|---:|---:|---:|---:|---:|
| 0 | propensity_clip=0.02-0.98 | 0.1118 [0.1011, 0.1231] | -0.0000 [-0.0000, 0.0000] | 0.0644 [0.0536, 0.0741] | 0.0759 [0.0630, 0.0888] | 0.0000 [0.0000, 0.0000] |
| 1 | propensity_clip=0.05-0.95 **(selected)** | 0.1111 [0.1011, 0.1215] | -0.0000 [-0.0000, 0.0000] | 0.0644 [0.0536, 0.0741] | 0.0754 [0.0635, 0.0871] | 0.0000 [0.0000, 0.0000] |

Selected minus before (cate_rmse): -0.0007 [-0.0028, 0.0010]

## t_learner_enet

| # | Candidate | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---:|---|---:|---:|---:|---:|---:|
| 0 | nuisance_params=enet_classifier | 0.1581 [0.1455, 0.1698] | -2.3179 [-3.3006, -1.6118] | 0.1288 [0.1179, 0.1398] | 0.0763 [0.0645, 0.0886] | 0.1449 [0.0846, 0.2090] |
| 1 | nuisance_params=enet_classifier_l1_05 | 0.1583 [0.1469, 0.1690] | -2.3018 [-3.1680, -1.6692] | 0.1292 [0.1196, 0.1387] | 0.0770 [0.0658, 0.0885] | 0.1338 [0.0796, 0.1924] |
| 2 | nuisance_params=enet_classifier_strong **(selected)** | 0.1552 [0.1446, 0.1658] | -2.1026 [-3.0401, -1.4318] | 0.1270 [0.1182, 0.1361] | 0.0758 [0.0635, 0.0879] | 0.1374 [0.0793, 0.1981] |

Selected minus before (cate_rmse): -0.0029 [-0.0080, 0.0017]

## t_learner_hgb

| # | Candidate | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---:|---|---:|---:|---:|---:|---:|
| 0 | nuisance_params=hgb_classifier | 0.1863 [0.1789, 0.1936] | -3.0876 [-3.8059, -2.4968] | 0.1519 [0.1445, 0.1594] | 0.0892 [0.0793, 0.1005] | 0.0942 [0.0568, 0.1383] |
| 1 | nuisance_params=hgb_classifier_shallow | 0.1501 [0.1422, 0.1577] | -1.5073 [-1.8873, -1.1773] | 0.1158 [0.1084, 0.1228] | 0.0781 [0.0681, 0.0894] | 0.0977 [0.0575, 0.1458] |
| 2 | nuisance_params=hgb_classifier_depth2 **(selected)** | 0.1340 [0.1256, 0.1419] | -0.7879 [-1.0453, -0.5738] | 0.0964 [0.0888, 0.1030] | 0.0775 [0.0667, 0.0880] | 0.1019 [0.0547, 0.1547] |

Selected minus before (cate_rmse): -0.0523 [-0.0598, -0.0460]

## r_learner_enet

| # | Candidate | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---:|---|---:|---:|---:|---:|---:|
| 0 | final_params=enet_final,propensity_clip=0.02-0.98 | 0.1171 [0.1083, 0.1262] | -0.6846 [-1.4571, -0.1755] | 0.0786 [0.0682, 0.0898] | 0.0715 [0.0600, 0.0822] | 0.0827 [0.0437, 0.1392] |
| 1 | final_params=enet_final,propensity_clip=0.05-0.95 | 0.1171 [0.1082, 0.1262] | -0.6847 [-1.4571, -0.1761] | 0.0786 [0.0681, 0.0897] | 0.0715 [0.0600, 0.0822] | 0.0827 [0.0437, 0.1392] |
| 2 | final_params=enet_final_eps003,propensity_clip=0.02-0.98 | 0.1172 [0.1083, 0.1267] | -0.7014 [-1.4959, -0.1845] | 0.0786 [0.0680, 0.0896] | 0.0715 [0.0600, 0.0822] | 0.0815 [0.0423, 0.1383] |
| 3 | final_params=enet_final_eps003,propensity_clip=0.05-0.95 | 0.1172 [0.1083, 0.1267] | -0.7049 [-1.5003, -0.1858] | 0.0785 [0.0678, 0.0895] | 0.0716 [0.0601, 0.0822] | 0.0812 [0.0420, 0.1375] |
| 4 | final_params=enet_final_eps01,propensity_clip=0.02-0.98 | 0.1161 [0.1072, 0.1253] | -0.4833 [-0.9904, -0.1359] | 0.0773 [0.0669, 0.0881] | 0.0712 [0.0599, 0.0820] | 0.0753 [0.0370, 0.1305] |
| 5 | final_params=enet_final_eps01,propensity_clip=0.05-0.95 **(selected)** | 0.1160 [0.1072, 0.1252] | -0.4827 [-0.9905, -0.1354] | 0.0772 [0.0669, 0.0880] | 0.0712 [0.0599, 0.0820] | 0.0752 [0.0380, 0.1285] |

Selected minus before (cate_rmse): -0.0011 [-0.0051, 0.0014]

## dr_learner_enet

| # | Candidate | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---:|---|---:|---:|---:|---:|---:|
| 0 | final_params=enet_final,propensity_clip=0.02-0.98 | 0.1240 [0.1131, 0.1369] | -0.8718 [-1.6334, -0.3570] | 0.0816 [0.0700, 0.0931] | 0.0773 [0.0647, 0.0899] | 0.0760 [0.0421, 0.1216] |
| 1 | final_params=enet_final,propensity_clip=0.05-0.95 | 0.1214 [0.1105, 0.1327] | -0.7369 [-1.4062, -0.2907] | 0.0795 [0.0682, 0.0905] | 0.0764 [0.0645, 0.0881] | 0.0811 [0.0457, 0.1253] |
| 2 | final_params=enet_final_eps003,propensity_clip=0.02-0.98 | 0.1238 [0.1129, 0.1362] | -0.8455 [-1.5591, -0.3526] | 0.0815 [0.0707, 0.0922] | 0.0772 [0.0646, 0.0897] | 0.0747 [0.0407, 0.1186] |
| 3 | final_params=enet_final_eps003,propensity_clip=0.05-0.95 | 0.1217 [0.1109, 0.1330] | -0.7722 [-1.4367, -0.3012] | 0.0799 [0.0690, 0.0904] | 0.0764 [0.0645, 0.0881] | 0.0809 [0.0458, 0.1262] |
| 4 | final_params=enet_final_eps01,propensity_clip=0.02-0.98 | 0.1223 [0.1113, 0.1345] | -0.6933 [-1.2565, -0.2886] | 0.0796 [0.0686, 0.0899] | 0.0770 [0.0646, 0.0893] | 0.0649 [0.0341, 0.1034] |
| 5 | final_params=enet_final_eps01,propensity_clip=0.05-0.95 **(selected)** | 0.1210 [0.1104, 0.1323] | -0.6582 [-1.2170, -0.2640] | 0.0789 [0.0679, 0.0892] | 0.0763 [0.0644, 0.0881] | 0.0689 [0.0379, 0.1075] |

Selected minus before (cate_rmse): -0.0030 [-0.0064, -0.0001]

## r_learner_hgb

| # | Candidate | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---:|---|---:|---:|---:|---:|---:|
| 0 | nuisance_params=hgb_classifier,final_params=hgb_final,propensity_clip=0.02-0.98 | 0.1682 [0.1584, 0.1780] | -2.5197 [-3.2962, -1.9159] | 0.1410 [0.1333, 0.1491] | 0.0776 [0.0684, 0.0869] | 0.0805 [0.0506, 0.1141] |
| 1 | nuisance_params=hgb_classifier,final_params=hgb_final,propensity_clip=0.05-0.95 | 0.1680 [0.1585, 0.1776] | -2.5065 [-3.2617, -1.8991] | 0.1407 [0.1331, 0.1487] | 0.0775 [0.0682, 0.0869] | 0.0805 [0.0509, 0.1153] |
| 2 | nuisance_params=hgb_classifier,final_params=hgb_final_depth2,propensity_clip=0.02-0.98 | 0.1202 [0.1121, 0.1286] | -0.4647 [-0.7152, -0.2947] | 0.0849 [0.0773, 0.0920] | 0.0708 [0.0609, 0.0804] | 0.0802 [0.0472, 0.1187] |
| 3 | nuisance_params=hgb_classifier,final_params=hgb_final_depth2,propensity_clip=0.05-0.95 | 0.1202 [0.1121, 0.1285] | -0.4597 [-0.7093, -0.2917] | 0.0848 [0.0772, 0.0919] | 0.0708 [0.0609, 0.0804] | 0.0803 [0.0474, 0.1186] |
| 4 | nuisance_params=hgb_classifier,final_params=hgb_final_stumps,propensity_clip=0.02-0.98 **(selected)** | 0.1103 [0.1022, 0.1184] | -0.0744 [-0.1334, -0.0239] | 0.0709 [0.0622, 0.0793] | 0.0707 [0.0603, 0.0803] | 0.0701 [0.0383, 0.1088] |
| 5 | nuisance_params=hgb_classifier,final_params=hgb_final_stumps,propensity_clip=0.05-0.95 | 0.1104 [0.1021, 0.1185] | -0.0744 [-0.1334, -0.0239] | 0.0709 [0.0622, 0.0793] | 0.0707 [0.0603, 0.0803] | 0.0701 [0.0383, 0.1088] |
| 6 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final,propensity_clip=0.02-0.98 | 0.1709 [0.1624, 0.1807] | -2.5837 [-3.3435, -1.9768] | 0.1422 [0.1349, 0.1498] | 0.0799 [0.0698, 0.0905] | 0.0796 [0.0475, 0.1148] |
| 7 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final,propensity_clip=0.05-0.95 | 0.1709 [0.1623, 0.1806] | -2.5927 [-3.3583, -1.9762] | 0.1421 [0.1348, 0.1497] | 0.0800 [0.0699, 0.0905] | 0.0791 [0.0475, 0.1141] |
| 8 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final_depth2,propensity_clip=0.02-0.98 | 0.1223 [0.1138, 0.1312] | -0.4421 [-0.6223, -0.2956] | 0.0854 [0.0780, 0.0931] | 0.0735 [0.0629, 0.0838] | 0.0829 [0.0509, 0.1232] |
| 9 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final_depth2,propensity_clip=0.05-0.95 | 0.1224 [0.1139, 0.1313] | -0.4419 [-0.6217, -0.2954] | 0.0854 [0.0781, 0.0932] | 0.0736 [0.0629, 0.0839] | 0.0828 [0.0507, 0.1230] |
| 10 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final_stumps,propensity_clip=0.02-0.98 | 0.1126 [0.1044, 0.1211] | -0.0751 [-0.1300, -0.0276] | 0.0711 [0.0623, 0.0792] | 0.0732 [0.0622, 0.0836] | 0.0697 [0.0360, 0.1100] |
| 11 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final_stumps,propensity_clip=0.05-0.95 | 0.1126 [0.1044, 0.1211] | -0.0751 [-0.1300, -0.0276] | 0.0711 [0.0623, 0.0792] | 0.0732 [0.0622, 0.0836] | 0.0697 [0.0360, 0.1100] |
| 12 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final,propensity_clip=0.02-0.98 | 0.1720 [0.1630, 0.1821] | -2.6010 [-3.3902, -2.0190] | 0.1421 [0.1349, 0.1497] | 0.0819 [0.0710, 0.0931] | 0.0814 [0.0504, 0.1190] |
| 13 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final,propensity_clip=0.05-0.95 | 0.1720 [0.1630, 0.1821] | -2.6010 [-3.3902, -2.0190] | 0.1421 [0.1349, 0.1497] | 0.0819 [0.0710, 0.0931] | 0.0814 [0.0504, 0.1190] |
| 14 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final_depth2,propensity_clip=0.02-0.98 | 0.1228 [0.1139, 0.1324] | -0.4166 [-0.6078, -0.2819] | 0.0850 [0.0776, 0.0928] | 0.0743 [0.0634, 0.0851] | 0.0831 [0.0501, 0.1225] |
| 15 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final_depth2,propensity_clip=0.05-0.95 | 0.1228 [0.1139, 0.1324] | -0.4166 [-0.6078, -0.2819] | 0.0850 [0.0776, 0.0928] | 0.0743 [0.0634, 0.0851] | 0.0831 [0.0501, 0.1225] |
| 16 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final_stumps,propensity_clip=0.02-0.98 | 0.1132 [0.1049, 0.1221] | -0.0660 [-0.1209, -0.0199] | 0.0708 [0.0621, 0.0792] | 0.0742 [0.0630, 0.0854] | 0.0733 [0.0392, 0.1124] |
| 17 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final_stumps,propensity_clip=0.05-0.95 | 0.1132 [0.1049, 0.1221] | -0.0660 [-0.1209, -0.0199] | 0.0708 [0.0621, 0.0792] | 0.0742 [0.0630, 0.0854] | 0.0733 [0.0392, 0.1124] |

Selected minus before (cate_rmse): -0.0579 [-0.0658, -0.0502]

## dr_learner_hgb

| # | Candidate | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---:|---|---:|---:|---:|---:|---:|
| 0 | nuisance_params=hgb_classifier,final_params=hgb_final,propensity_clip=0.02-0.98 | 0.1884 [0.1776, 0.2000] | -3.6425 [-4.9149, -2.7061] | 0.1582 [0.1499, 0.1676] | 0.0877 [0.0771, 0.0985] | 0.0767 [0.0463, 0.1100] |
| 1 | nuisance_params=hgb_classifier,final_params=hgb_final,propensity_clip=0.05-0.95 | 0.1869 [0.1764, 0.1982] | -3.4507 [-4.3343, -2.6568] | 0.1569 [0.1487, 0.1656] | 0.0876 [0.0769, 0.0982] | 0.0767 [0.0467, 0.1099] |
| 2 | nuisance_params=hgb_classifier,final_params=hgb_final_depth2,propensity_clip=0.02-0.98 | 0.1325 [0.1240, 0.1414] | -0.8131 [-1.1960, -0.5306] | 0.0929 [0.0852, 0.1010] | 0.0786 [0.0678, 0.0901] | 0.0710 [0.0390, 0.1057] |
| 3 | nuisance_params=hgb_classifier,final_params=hgb_final_depth2,propensity_clip=0.05-0.95 | 0.1309 [0.1230, 0.1394] | -0.7937 [-1.1539, -0.5259] | 0.0927 [0.0850, 0.1006] | 0.0771 [0.0666, 0.0871] | 0.0704 [0.0382, 0.1050] |
| 4 | nuisance_params=hgb_classifier,final_params=hgb_final_stumps,propensity_clip=0.02-0.98 | 0.1177 [0.1086, 0.1267] | -0.1025 [-0.1563, -0.0571] | 0.0730 [0.0640, 0.0816] | 0.0777 [0.0665, 0.0893] | 0.0639 [0.0337, 0.0988] |
| 5 | nuisance_params=hgb_classifier,final_params=hgb_final_stumps,propensity_clip=0.05-0.95 | 0.1161 [0.1070, 0.1245] | -0.1026 [-0.1567, -0.0571] | 0.0730 [0.0640, 0.0816] | 0.0760 [0.0650, 0.0872] | 0.0639 [0.0333, 0.0988] |
| 6 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final,propensity_clip=0.02-0.98 | 0.1782 [0.1678, 0.1896] | -3.2729 [-5.3206, -2.2135] | 0.1482 [0.1413, 0.1559] | 0.0847 [0.0730, 0.0968] | 0.0763 [0.0469, 0.1089] |
| 7 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final,propensity_clip=0.05-0.95 | 0.1781 [0.1675, 0.1893] | -3.2675 [-5.3196, -2.2090] | 0.1481 [0.1413, 0.1557] | 0.0847 [0.0729, 0.0967] | 0.0767 [0.0472, 0.1096] |
| 8 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final_depth2,propensity_clip=0.02-0.98 | 0.1280 [0.1189, 0.1368] | -0.5925 [-0.8412, -0.4113] | 0.0894 [0.0820, 0.0967] | 0.0768 [0.0652, 0.0884] | 0.0793 [0.0472, 0.1134] |
| 9 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final_depth2,propensity_clip=0.05-0.95 | 0.1280 [0.1189, 0.1368] | -0.5930 [-0.8414, -0.4113] | 0.0894 [0.0820, 0.0967] | 0.0768 [0.0652, 0.0884] | 0.0792 [0.0472, 0.1132] |
| 10 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final_stumps,propensity_clip=0.02-0.98 | 0.1157 [0.1070, 0.1243] | -0.1114 [-0.1853, -0.0540] | 0.0722 [0.0637, 0.0803] | 0.0760 [0.0644, 0.0877] | 0.0648 [0.0351, 0.0987] |
| 11 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final_stumps,propensity_clip=0.05-0.95 | 0.1157 [0.1070, 0.1243] | -0.1112 [-0.1853, -0.0537] | 0.0722 [0.0637, 0.0803] | 0.0761 [0.0644, 0.0877] | 0.0647 [0.0349, 0.0986] |
| 12 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final,propensity_clip=0.02-0.98 | 0.1774 [0.1668, 0.1880] | -2.7888 [-3.6275, -2.1273] | 0.1466 [0.1390, 0.1547] | 0.0851 [0.0737, 0.0964] | 0.0750 [0.0451, 0.1110] |
| 13 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final,propensity_clip=0.05-0.95 | 0.1774 [0.1668, 0.1880] | -2.7888 [-3.6275, -2.1273] | 0.1466 [0.1390, 0.1547] | 0.0851 [0.0737, 0.0964] | 0.0750 [0.0451, 0.1110] |
| 14 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final_depth2,propensity_clip=0.02-0.98 | 0.1271 [0.1187, 0.1365] | -0.5575 [-0.8023, -0.3749] | 0.0882 [0.0800, 0.0963] | 0.0770 [0.0659, 0.0883] | 0.0835 [0.0497, 0.1223] |
| 15 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final_depth2,propensity_clip=0.05-0.95 | 0.1271 [0.1187, 0.1365] | -0.5575 [-0.8023, -0.3749] | 0.0882 [0.0800, 0.0963] | 0.0770 [0.0659, 0.0883] | 0.0835 [0.0497, 0.1223] |
| 16 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final_stumps,propensity_clip=0.02-0.98 **(selected)** | 0.1156 [0.1070, 0.1247] | -0.0916 [-0.1566, -0.0380] | 0.0719 [0.0633, 0.0802] | 0.0764 [0.0650, 0.0879] | 0.0673 [0.0355, 0.1031] |
| 17 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final_stumps,propensity_clip=0.05-0.95 | 0.1156 [0.1070, 0.1247] | -0.0916 [-0.1566, -0.0380] | 0.0719 [0.0633, 0.0802] | 0.0764 [0.0650, 0.0879] | 0.0673 [0.0355, 0.1031] |

Selected minus before (cate_rmse): -0.0728 [-0.0821, -0.0638]

## causal_forest

| # | Candidate | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---:|---|---:|---:|---:|---:|---:|
| 0 | forest_params=forest | 0.1073 [0.0984, 0.1165] | 0.0147 [-0.0102, 0.0426] | 0.0673 [0.0579, 0.0759] | 0.0709 [0.0602, 0.0820] | 0.1228 [0.0730, 0.1857] |
| 1 | forest_params=forest_leaf25 **(selected)** | 0.1069 [0.0978, 0.1164] | 0.0238 [0.0089, 0.0441] | 0.0651 [0.0550, 0.0745] | 0.0711 [0.0606, 0.0819] | 0.1133 [0.0708, 0.1675] |
| 2 | forest_params=forest_leaf50 | 0.1069 [0.0978, 0.1165] | 0.0209 [0.0100, 0.0368] | 0.0646 [0.0542, 0.0741] | 0.0712 [0.0607, 0.0820] | 0.0986 [0.0625, 0.1436] |
| 3 | forest_params=forest_leaf25_depth6 | 0.1069 [0.0978, 0.1164] | 0.0238 [0.0098, 0.0429] | 0.0650 [0.0548, 0.0744] | 0.0711 [0.0607, 0.0819] | 0.1165 [0.0746, 0.1690] |

Selected minus before (cate_rmse): -0.0004 [-0.0008, 0.0002]
