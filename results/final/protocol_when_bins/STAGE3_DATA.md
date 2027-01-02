# Data downloaded for stage 3

Downloaded on 2 January 2027, before any stage 1 run, from public sources that need no login. The files are not in this repository.

**Looked at so far:** file integrity, row and column counts, column names and class counts. **No input has been compared with any label**, and no model has been trained on them. None is fraud data: no other large, open, real fraud dataset was found. Which of them are used, the rare class, the split and one predicted sign for each are fixed in a separate plan, published before the first stage 3 run.

| Dataset | Source | Licence | Size | Outcome | SHA-256 |
|---|---|---|---|---|---|
| Covertype | UCI 31, doi.org/10.24432/C50K5N | CC BY 4.0 | 581,012 rows, 54 inputs (10 continuous) | seven forest types; the rarest have 2,747, 9,493 and 17,367 rows | `89a975c2457cd48e824238ae43c5a3cb762e42c4b4078d9b44a4514055105f6d` |
| MiniBooNE | UCI 199, doi.org/10.24432/C5QC87 | CC BY 4.0 | 130,064 rows, 50 continuous inputs | 36,499 signal, 93,565 background; 468 rows start with the code -999 | `af4573ca81797ca1c5bfc623f0fdf26ed07e626e2717c322224f96e8795f8752` |
| Buzz in social media (Twitter part) | UCI 248, doi.org/10.24432/C56G6V | CC BY 4.0 | regression file, not yet counted | a count; a rare class needs a threshold, fixed in the stage 3 plan | `d5ba61636269b8b6bb4130990cd17067e427c44fee51e04356d0a99ff15ab3ad` |
| French motor insurance, policies | OpenML 41214 (publisher's MD5 matches) | CC0 on OpenML; the original R package is GPL | 678,013 policies, 12 columns | 24,944 policies with a paid claim | `a45363e056e2ea56408b38eeb9d4d04d7f6c6982eb7a14ed5e807c7c71807cdd` |
| French motor insurance, claims | OpenML 41215 (publisher's MD5 matches) | as above | used only to rebuild the claim label |  | `047632016b87e132247124f449a95d6d0e9f8ba05f2fe0947ef76ab8aaa10e0a` |
| Mortgage applications, North Carolina, home purchase, 2023 | US HMDA data browser, ffiec.cfpb.gov (actions 1 and 3) | public US government release; no licence text found | 169,936 applications, 99 columns | 25,903 denied, 144,033 granted | `77dd625f1bebc963cf67b408c10b87d9c19f5e8a01bdda230c23e19118c2b5f0` |

The mortgage file holds applicants' sex, race, ethnicity and age. These will not be used as inputs.
