# Evaluation on the sample data

| Real image | Scenario | Visible parts | Expected absent | Detected absent | Correct |
|---|---|---:|---|---|:---:|
| AI_sample_CAD/BG_00.png | Reference photo - complete assembly | 14 | - | - | yes |
| AI_sample_CAD/BG_00_TestImage.png | Top-right bolt and its washer removed (area painted over) | 14 | hex nut style 1 gradeab_iso-7_BRep_1.021, large_washer_1 | hex nut style 1 gradeab_iso-7_BRep_1.021, large_washer_1 | yes |
| AI_sample_CAD/BG_00_TestImage2.png | Top-right bolt + washer moved / rotated - still present (relevant to Problem Statement 2) | 14 | - | - | yes |
| AI_sample_CAD/BG_00_TestImage3.png | Top-left bolt head removed (scribbled over); its washer is still there | 14 | hex nut style 1 gradeab_iso-7_BRep_1.017 | hex nut style 1 gradeab_iso-7_BRep_1.017 | yes |
| TestCase2/BG_00.png | Two upper bolts of the centre plate missing (empty holes visible) | 8 | Bolts_M8_1, Bolts_M8_2 | Bolts_M8_1, Bolts_M8_2 | yes |

Part-level decisions: **64** (visible parts x images)

| | Predicted ABSENT | Predicted PRESENT |
|---|---:|---:|
| **Actually ABSENT** | 5 | 0 |
| **Actually PRESENT** | 0 | 59 |

Accuracy **100.0%**, absent-part precision **100.0%**, absent-part recall **100.0%**

_Note: thresholds were set while developing on these same images, so this shows the method works on the provided cases; it is not an unbiased estimate of accuracy on new parts (see README - Limitations)._
