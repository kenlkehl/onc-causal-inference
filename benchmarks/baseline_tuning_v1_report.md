# Baseline tuning on validation (192 tuning cohorts)

Grid SHA-256 `0e75dd66a1cd799628d3cfcc6297d926b82755cd445bf4ec6f5195a8df677edb`; criterion `cate_rmse` (lower is better).

## References

| Reference | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---|---:|---:|---:|---:|---:|
| reference:oracle_constant_ate | 0.0643 [0.0529, 0.0747] | -0.0000 [-0.0000, 0.0000] | 0.0643 [0.0529, 0.0747] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| reference:zero | 0.0986 [0.0802, 0.1165] | 0.0000 [0.0000, 0.0000] | 0.0643 [0.0529, 0.0747] | 0.0717 [0.0565, 0.0893] | 0.0000 [0.0000, 0.0000] |

## arm_mean

| # | Candidate | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---:|---|---:|---:|---:|---:|---:|
| 0 | default **(selected)** | 0.1152 [0.1040, 0.1273] | -0.0000 [-0.0000, -0.0000] | 0.0643 [0.0529, 0.0747] | 0.0784 [0.0662, 0.0915] | 0.0000 [0.0000, 0.0000] |

## aipw_constant_enet

| # | Candidate | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---:|---|---:|---:|---:|---:|---:|
| 0 | propensity_clip=0.02-0.98 | 0.1144 [0.1029, 0.1255] | -0.0000 [-0.0000, 0.0000] | 0.0643 [0.0529, 0.0747] | 0.0774 [0.0651, 0.0904] | 0.0000 [0.0000, 0.0000] |
| 1 | propensity_clip=0.05-0.95 **(selected)** | 0.1098 [0.0991, 0.1202] | -0.0000 [-0.0000, 0.0000] | 0.0643 [0.0529, 0.0747] | 0.0722 [0.0602, 0.0840] | 0.0000 [0.0000, 0.0000] |

Selected minus before (cate_rmse): -0.0046 [-0.0094, -0.0012]

## t_learner_enet

| # | Candidate | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---:|---|---:|---:|---:|---:|---:|
| 0 | nuisance_params=enet_classifier | 0.1680 [0.1538, 0.1825] | -2.9863 [-4.1323, -2.0372] | 0.1357 [0.1225, 0.1500] | 0.0800 [0.0674, 0.0922] | 0.0647 [0.0130, 0.1246] |
| 1 | nuisance_params=enet_classifier_l1_05 **(selected)** | 0.1636 [0.1490, 0.1799] | -2.6412 [-3.8237, -1.7052] | 0.1317 [0.1183, 0.1459] | 0.0790 [0.0659, 0.0926] | 0.0776 [0.0224, 0.1423] |
| 2 | nuisance_params=enet_classifier_strong | 0.1652 [0.1516, 0.1798] | -2.6764 [-3.7478, -1.7872] | 0.1334 [0.1189, 0.1486] | 0.0772 [0.0632, 0.0908] | 0.0748 [0.0219, 0.1372] |

Selected minus before (cate_rmse): -0.0043 [-0.0123, 0.0033]

## t_learner_hgb

| # | Candidate | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---:|---|---:|---:|---:|---:|---:|
| 0 | nuisance_params=hgb_classifier | 0.1858 [0.1744, 0.1971] | -3.6904 [-5.3915, -2.4873] | 0.1524 [0.1430, 0.1613] | 0.0872 [0.0743, 0.0999] | 0.0508 [0.0160, 0.0930] |
| 1 | nuisance_params=hgb_classifier_shallow | 0.1544 [0.1428, 0.1655] | -1.9792 [-3.1479, -1.1959] | 0.1168 [0.1082, 0.1250] | 0.0817 [0.0689, 0.0949] | 0.0512 [0.0119, 0.0956] |
| 2 | nuisance_params=hgb_classifier_depth2 **(selected)** | 0.1349 [0.1235, 0.1469] | -0.7903 [-1.1194, -0.5272] | 0.0936 [0.0840, 0.1029] | 0.0794 [0.0671, 0.0931] | 0.0500 [0.0096, 0.0971] |

Selected minus before (cate_rmse): -0.0509 [-0.0574, -0.0438]

## r_learner_enet

| # | Candidate | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---:|---|---:|---:|---:|---:|---:|
| 0 | final_params=enet_final,propensity_clip=0.02-0.98 | 0.1208 [0.1105, 0.1322] | -0.6986 [-1.4876, -0.2841] | 0.0837 [0.0717, 0.0958] | 0.0686 [0.0560, 0.0808] | 0.0447 [0.0170, 0.0824] |
| 1 | final_params=enet_final,propensity_clip=0.05-0.95 | 0.1208 [0.1103, 0.1327] | -0.7192 [-1.5535, -0.2881] | 0.0837 [0.0718, 0.0957] | 0.0685 [0.0560, 0.0808] | 0.0446 [0.0169, 0.0824] |
| 2 | final_params=enet_final_eps003,propensity_clip=0.02-0.98 | 0.1211 [0.1110, 0.1327] | -0.7193 [-1.6303, -0.2789] | 0.0838 [0.0721, 0.0961] | 0.0686 [0.0561, 0.0808] | 0.0455 [0.0189, 0.0823] |
| 3 | final_params=enet_final_eps003,propensity_clip=0.05-0.95 | 0.1209 [0.1107, 0.1326] | -0.7203 [-1.6349, -0.2796] | 0.0836 [0.0719, 0.0958] | 0.0686 [0.0561, 0.0808] | 0.0456 [0.0189, 0.0823] |
| 4 | final_params=enet_final_eps01,propensity_clip=0.02-0.98 | 0.1202 [0.1100, 0.1318] | -0.6945 [-1.5664, -0.2677] | 0.0819 [0.0712, 0.0931] | 0.0688 [0.0565, 0.0807] | 0.0424 [0.0163, 0.0792] |
| 5 | final_params=enet_final_eps01,propensity_clip=0.05-0.95 **(selected)** | 0.1201 [0.1099, 0.1318] | -0.6944 [-1.5681, -0.2661] | 0.0819 [0.0712, 0.0930] | 0.0687 [0.0566, 0.0807] | 0.0442 [0.0181, 0.0817] |

Selected minus before (cate_rmse): -0.0007 [-0.0035, 0.0011]

## dr_learner_enet

| # | Candidate | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---:|---|---:|---:|---:|---:|---:|
| 0 | final_params=enet_final,propensity_clip=0.02-0.98 | 0.1267 [0.1134, 0.1407] | -0.6108 [-1.2388, -0.2310] | 0.0806 [0.0670, 0.0956] | 0.0779 [0.0655, 0.0907] | 0.0376 [0.0140, 0.0717] |
| 1 | final_params=enet_final,propensity_clip=0.05-0.95 | 0.1232 [0.1114, 0.1367] | -0.6320 [-1.2231, -0.2517] | 0.0816 [0.0674, 0.0962] | 0.0725 [0.0605, 0.0847] | 0.0388 [0.0143, 0.0730] |
| 2 | final_params=enet_final_eps003,propensity_clip=0.02-0.98 | 0.1266 [0.1133, 0.1408] | -0.5998 [-1.2471, -0.2237] | 0.0806 [0.0671, 0.0957] | 0.0779 [0.0655, 0.0905] | 0.0438 [0.0162, 0.0853] |
| 3 | final_params=enet_final_eps003,propensity_clip=0.05-0.95 | 0.1231 [0.1111, 0.1365] | -0.6022 [-1.1988, -0.2430] | 0.0815 [0.0676, 0.0962] | 0.0726 [0.0605, 0.0847] | 0.0444 [0.0158, 0.0852] |
| 4 | final_params=enet_final_eps01,propensity_clip=0.02-0.98 | 0.1261 [0.1139, 0.1386] | -0.6281 [-1.1757, -0.2697] | 0.0801 [0.0674, 0.0932] | 0.0779 [0.0655, 0.0905] | 0.0395 [0.0150, 0.0734] |
| 5 | final_params=enet_final_eps01,propensity_clip=0.05-0.95 **(selected)** | 0.1230 [0.1123, 0.1354] | -0.6694 [-1.3523, -0.2552] | 0.0811 [0.0676, 0.0947] | 0.0727 [0.0607, 0.0847] | 0.0402 [0.0159, 0.0739] |

Selected minus before (cate_rmse): -0.0036 [-0.0091, 0.0015]

## r_learner_hgb

| # | Candidate | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---:|---|---:|---:|---:|---:|---:|
| 0 | nuisance_params=hgb_classifier,final_params=hgb_final,propensity_clip=0.02-0.98 | 0.1876 [0.1768, 0.1991] | -4.4522 [-6.9925, -2.8281] | 0.1605 [0.1517, 0.1700] | 0.0826 [0.0716, 0.0941] | 0.0555 [0.0230, 0.0916] |
| 1 | nuisance_params=hgb_classifier,final_params=hgb_final,propensity_clip=0.05-0.95 | 0.1873 [0.1761, 0.1990] | -4.4222 [-6.9457, -2.8016] | 0.1603 [0.1512, 0.1697] | 0.0824 [0.0715, 0.0941] | 0.0561 [0.0234, 0.0921] |
| 2 | nuisance_params=hgb_classifier,final_params=hgb_final_depth2,propensity_clip=0.02-0.98 | 0.1232 [0.1136, 0.1331] | -0.6548 [-0.9669, -0.4013] | 0.0896 [0.0808, 0.0980] | 0.0671 [0.0565, 0.0780] | 0.0461 [0.0164, 0.0836] |
| 3 | nuisance_params=hgb_classifier,final_params=hgb_final_depth2,propensity_clip=0.05-0.95 | 0.1232 [0.1136, 0.1331] | -0.6535 [-0.9659, -0.3991] | 0.0896 [0.0809, 0.0981] | 0.0671 [0.0566, 0.0780] | 0.0460 [0.0167, 0.0833] |
| 4 | nuisance_params=hgb_classifier,final_params=hgb_final_stumps,propensity_clip=0.02-0.98 **(selected)** | 0.1103 [0.0999, 0.1205] | -0.1289 [-0.2315, -0.0674] | 0.0724 [0.0629, 0.0814] | 0.0666 [0.0559, 0.0776] | 0.0312 [0.0075, 0.0587] |
| 5 | nuisance_params=hgb_classifier,final_params=hgb_final_stumps,propensity_clip=0.05-0.95 | 0.1103 [0.0999, 0.1205] | -0.1288 [-0.2314, -0.0674] | 0.0724 [0.0629, 0.0814] | 0.0666 [0.0559, 0.0776] | 0.0313 [0.0075, 0.0588] |
| 6 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final,propensity_clip=0.02-0.98 | 0.1873 [0.1766, 0.1986] | -4.2923 [-6.6234, -2.7805] | 0.1591 [0.1506, 0.1682] | 0.0829 [0.0724, 0.0950] | 0.0603 [0.0257, 0.0968] |
| 7 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final,propensity_clip=0.05-0.95 | 0.1873 [0.1766, 0.1986] | -4.2900 [-6.6234, -2.7729] | 0.1591 [0.1507, 0.1681] | 0.0830 [0.0725, 0.0950] | 0.0604 [0.0258, 0.0968] |
| 8 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final_depth2,propensity_clip=0.02-0.98 | 0.1252 [0.1149, 0.1353] | -0.6134 [-0.9103, -0.3703] | 0.0907 [0.0818, 0.0995] | 0.0693 [0.0571, 0.0806] | 0.0403 [0.0112, 0.0725] |
| 9 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final_depth2,propensity_clip=0.05-0.95 | 0.1251 [0.1146, 0.1352] | -0.6134 [-0.9103, -0.3703] | 0.0906 [0.0816, 0.0994] | 0.0692 [0.0568, 0.0806] | 0.0403 [0.0112, 0.0725] |
| 10 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final_stumps,propensity_clip=0.02-0.98 | 0.1119 [0.1014, 0.1222] | -0.1217 [-0.2335, -0.0615] | 0.0723 [0.0626, 0.0812] | 0.0692 [0.0571, 0.0810] | 0.0307 [0.0056, 0.0589] |
| 11 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final_stumps,propensity_clip=0.05-0.95 | 0.1119 [0.1014, 0.1222] | -0.1217 [-0.2335, -0.0615] | 0.0723 [0.0626, 0.0812] | 0.0692 [0.0571, 0.0810] | 0.0307 [0.0056, 0.0589] |
| 12 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final,propensity_clip=0.02-0.98 | 0.1895 [0.1784, 0.2014] | -4.2322 [-6.1814, -2.8220] | 0.1601 [0.1515, 0.1705] | 0.0852 [0.0736, 0.0984] | 0.0552 [0.0199, 0.0936] |
| 13 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final,propensity_clip=0.05-0.95 | 0.1895 [0.1784, 0.2014] | -4.2322 [-6.1814, -2.8220] | 0.1601 [0.1516, 0.1706] | 0.0851 [0.0735, 0.0984] | 0.0552 [0.0199, 0.0936] |
| 14 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final_depth2,propensity_clip=0.02-0.98 | 0.1277 [0.1175, 0.1376] | -0.5871 [-0.8327, -0.3764] | 0.0903 [0.0811, 0.0994] | 0.0728 [0.0605, 0.0848] | 0.0389 [0.0095, 0.0745] |
| 15 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final_depth2,propensity_clip=0.05-0.95 | 0.1277 [0.1175, 0.1376] | -0.5871 [-0.8327, -0.3764] | 0.0903 [0.0811, 0.0994] | 0.0728 [0.0605, 0.0848] | 0.0389 [0.0095, 0.0745] |
| 16 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final_stumps,propensity_clip=0.02-0.98 | 0.1151 [0.1046, 0.1255] | -0.1245 [-0.2296, -0.0633] | 0.0727 [0.0629, 0.0815] | 0.0729 [0.0613, 0.0843] | 0.0324 [0.0085, 0.0616] |
| 17 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final_stumps,propensity_clip=0.05-0.95 | 0.1150 [0.1043, 0.1255] | -0.1245 [-0.2296, -0.0633] | 0.0726 [0.0628, 0.0815] | 0.0729 [0.0611, 0.0843] | 0.0324 [0.0085, 0.0616] |

Selected minus before (cate_rmse): -0.0772 [-0.0875, -0.0674]

## dr_learner_hgb

| # | Candidate | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---:|---|---:|---:|---:|---:|---:|
| 0 | nuisance_params=hgb_classifier,final_params=hgb_final,propensity_clip=0.02-0.98 | 0.2152 [0.1995, 0.2330] | -5.8531 [-8.4255, -3.7952] | 0.1789 [0.1676, 0.1911] | 0.0983 [0.0846, 0.1150] | 0.0581 [0.0222, 0.0993] |
| 1 | nuisance_params=hgb_classifier,final_params=hgb_final,propensity_clip=0.05-0.95 | 0.2124 [0.1983, 0.2284] | -5.5532 [-7.9915, -3.6758] | 0.1780 [0.1665, 0.1899] | 0.0958 [0.0829, 0.1107] | 0.0581 [0.0216, 0.0992] |
| 2 | nuisance_params=hgb_classifier,final_params=hgb_final_depth2,propensity_clip=0.02-0.98 | 0.1436 [0.1317, 0.1571] | -0.9359 [-1.2627, -0.6223] | 0.1007 [0.0918, 0.1104] | 0.0826 [0.0691, 0.0975] | 0.0424 [0.0160, 0.0742] |
| 3 | nuisance_params=hgb_classifier,final_params=hgb_final_depth2,propensity_clip=0.05-0.95 | 0.1404 [0.1302, 0.1515] | -0.9275 [-1.2458, -0.6193] | 0.1004 [0.0916, 0.1101] | 0.0797 [0.0678, 0.0922] | 0.0427 [0.0162, 0.0744] |
| 4 | nuisance_params=hgb_classifier,final_params=hgb_final_stumps,propensity_clip=0.02-0.98 | 0.1244 [0.1129, 0.1375] | -0.2078 [-0.3861, -0.1023] | 0.0756 [0.0665, 0.0846] | 0.0811 [0.0677, 0.0965] | 0.0361 [0.0161, 0.0597] |
| 5 | nuisance_params=hgb_classifier,final_params=hgb_final_stumps,propensity_clip=0.05-0.95 | 0.1213 [0.1116, 0.1317] | -0.2075 [-0.3858, -0.1022] | 0.0757 [0.0667, 0.0846] | 0.0778 [0.0658, 0.0905] | 0.0361 [0.0161, 0.0597] |
| 6 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final,propensity_clip=0.02-0.98 | 0.1973 [0.1853, 0.2109] | -4.3852 [-6.4534, -2.8564] | 0.1663 [0.1566, 0.1770] | 0.0874 [0.0757, 0.1002] | 0.0645 [0.0288, 0.1049] |
| 7 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final,propensity_clip=0.05-0.95 | 0.1973 [0.1854, 0.2108] | -4.3844 [-6.4527, -2.8564] | 0.1663 [0.1566, 0.1770] | 0.0874 [0.0758, 0.1002] | 0.0645 [0.0288, 0.1049] |
| 8 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final_depth2,propensity_clip=0.02-0.98 | 0.1331 [0.1232, 0.1442] | -0.7745 [-1.1973, -0.4653] | 0.0952 [0.0866, 0.1043] | 0.0753 [0.0632, 0.0877] | 0.0482 [0.0173, 0.0853] |
| 9 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final_depth2,propensity_clip=0.05-0.95 | 0.1331 [0.1232, 0.1442] | -0.7745 [-1.1973, -0.4653] | 0.0953 [0.0867, 0.1043] | 0.0753 [0.0632, 0.0876] | 0.0482 [0.0173, 0.0853] |
| 10 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final_stumps,propensity_clip=0.02-0.98 | 0.1178 [0.1074, 0.1289] | -0.1579 [-0.2899, -0.0758] | 0.0741 [0.0647, 0.0832] | 0.0746 [0.0624, 0.0869] | 0.0352 [0.0116, 0.0667] |
| 11 | nuisance_params=hgb_classifier_shallow,final_params=hgb_final_stumps,propensity_clip=0.05-0.95 | 0.1177 [0.1074, 0.1287] | -0.1579 [-0.2899, -0.0758] | 0.0741 [0.0647, 0.0832] | 0.0746 [0.0624, 0.0868] | 0.0352 [0.0116, 0.0667] |
| 12 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final,propensity_clip=0.02-0.98 | 0.1931 [0.1822, 0.2055] | -4.2700 [-5.9819, -2.9079] | 0.1627 [0.1529, 0.1734] | 0.0865 [0.0763, 0.0975] | 0.0605 [0.0247, 0.1000] |
| 13 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final,propensity_clip=0.05-0.95 | 0.1931 [0.1822, 0.2055] | -4.2700 [-5.9819, -2.9079] | 0.1627 [0.1529, 0.1734] | 0.0865 [0.0763, 0.0975] | 0.0605 [0.0247, 0.1000] |
| 14 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final_depth2,propensity_clip=0.02-0.98 | 0.1329 [0.1237, 0.1425] | -0.7641 [-1.0965, -0.4860] | 0.0951 [0.0865, 0.1036] | 0.0755 [0.0635, 0.0873] | 0.0432 [0.0119, 0.0831] |
| 15 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final_depth2,propensity_clip=0.05-0.95 | 0.1328 [0.1235, 0.1424] | -0.7641 [-1.0965, -0.4860] | 0.0951 [0.0864, 0.1036] | 0.0755 [0.0635, 0.0873] | 0.0432 [0.0119, 0.0831] |
| 16 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final_stumps,propensity_clip=0.02-0.98 **(selected)** | 0.1174 [0.1073, 0.1277] | -0.1546 [-0.2593, -0.0832] | 0.0737 [0.0639, 0.0826] | 0.0747 [0.0630, 0.0859] | 0.0333 [0.0094, 0.0633] |
| 17 | nuisance_params=hgb_classifier_depth2,final_params=hgb_final_stumps,propensity_clip=0.05-0.95 | 0.1174 [0.1073, 0.1277] | -0.1546 [-0.2593, -0.0832] | 0.0737 [0.0639, 0.0826] | 0.0747 [0.0630, 0.0859] | 0.0333 [0.0094, 0.0633] |

Selected minus before (cate_rmse): -0.0978 [-0.1145, -0.0816]

## causal_forest

| # | Candidate | cate_rmse | het_skill | centered_rmse | ate_abs | spearman |
|---:|---|---:|---:|---:|---:|---:|
| 0 | forest_params=forest | 0.1090 [0.0977, 0.1206] | -0.0066 [-0.0305, 0.0202] | 0.0676 [0.0578, 0.0769] | 0.0704 [0.0572, 0.0832] | 0.0784 [0.0364, 0.1277] |
| 1 | forest_params=forest_leaf25 | 0.1086 [0.0973, 0.1201] | 0.0086 [-0.0012, 0.0229] | 0.0651 [0.0543, 0.0751] | 0.0706 [0.0574, 0.0835] | 0.0580 [0.0272, 0.0978] |
| 2 | forest_params=forest_leaf50 **(selected)** | 0.1086 [0.0973, 0.1201] | 0.0048 [0.0006, 0.0111] | 0.0645 [0.0535, 0.0748] | 0.0705 [0.0573, 0.0832] | 0.0325 [0.0110, 0.0582] |
| 3 | forest_params=forest_leaf25_depth6 | 0.1086 [0.0973, 0.1201] | 0.0086 [-0.0012, 0.0229] | 0.0651 [0.0543, 0.0751] | 0.0706 [0.0574, 0.0835] | 0.0580 [0.0272, 0.0978] |

Selected minus before (cate_rmse): -0.0003 [-0.0009, 0.0003]
