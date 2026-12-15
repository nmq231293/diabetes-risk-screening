# Diabetes risk screening from a health survey: project report

> **Technical demo, not a medical device.** The model estimates whether a person would *report having been told* they have
> diabetes. It does not detect diabetes, and people with undiagnosed diabetes are labelled "no" in the data.

[Live demo](https://nmq231293.github.io/diabetes-risk-screening/) · [Model card](model_card.md) ·
[Decision log](decision_log.md) · [Repository](https://github.com/nmq231293/diabetes-risk-screening)

## Summary

This project builds a classifier from the 2024 US BRFSS telephone survey (457,670 respondents). From 32 survey questions
it estimates the probability of a self-reported diabetes diagnosis. The model comes with an API that runs in Docker and
a public web demo that runs entirely in the browser.

- **Ranking.** On a test set used once, PR-AUC is 0.4204 (95% CI 0.4116 to 0.4298). A model with no skill scores the
  prevalence, 0.1452.
- **Gain over a simpler model.** Logistic regression with the same inputs reaches 0.3961. The difference is +0.0244
  (0.0205 to 0.0280): consistent, but small.
- **Calibration.** The average estimate is 14.5% and the observed rate is 14.5%; the calibration slope is 1.029 (1 is
  ideal).
- **Screening cut-off.** At a probability of 13.7%, the model finds 80.1% of people with a diagnosis by flagging 39.6%
  of everyone.
- **Main weaknesses.** Risk is under-estimated for Black non-Hispanic, Hispanic and other-race non-Hispanic respondents,
  and the screening cut-off finds only 11.4% of diagnosed people aged 18-34.

Results come from the JSON files in [`reports/metrics/`](../reports/metrics), [`data/manifests/`](../data/manifests) and
[`models/`](../models). Appendix A lists the source of each section.

## Contents

1. [Introduction](#1-introduction)
2. [Exploratory data analysis](#2-exploratory-data-analysis)
3. [Experimental design](#3-experimental-design)
4. [Predictive modelling](#4-predictive-modelling)
5. [Evaluation and deployment](#5-evaluation-and-deployment)
6. [Conclusion](#6-conclusion)
7. [References](#7-references)

Appendices: [A. Sources](#appendix-a-where-the-numbers-come-from) · [B. Subgroups](#appendix-b-subgroup-results) · [C.
Model configuration](#appendix-c-model-configuration) · [D. Use of AI assistance](#appendix-d-use-of-ai-assistance)

## 1. Introduction

### 1.1 The problem and who it is for

Diabetes is diagnosed with a blood test. A questionnaire cannot replace that test, but it can help decide who to offer
it to first. The use case studied here is that first step: a person answers questions they can answer without a clinic
visit and gets an estimated probability with an explanation of how far to trust it.

The project is written for people who want to see how such a model is built and checked: reviewers, students and
practitioners. It is not meant for real screening decisions. Section 5.4 explains what evidence is missing for that.

### 1.2 Dataset

The data is the CDC Behavioral Risk Factor Surveillance System (BRFSS) 2024, a telephone survey of US adults [1]. The
raw file has 457,670 rows and 301 columns. All answers are self-reported.

### 1.3 Learning task and label

The task is binary classification with probabilities as output. The label comes from the question "(Ever told) you had
diabetes" (`DIABETE4`).

| Answer | Respondents | Used as |
|---|---|---|
| Yes | 65,809 | Positive |
| No | 376,125 | Negative |
| No, pre-diabetes or borderline | 11,307 | Negative |
| Yes, but only during pregnancy | 3,395 | Dropped: a different condition |
| Don't know, refused or blank | 1,034 | Dropped |

This keeps 453,241 people, of whom 14.5% are positive in both the training and the test split.

The wording of the label sets the limit of the whole project. It records a *diagnosis someone remembers being given*,
not a blood-test result. A person with undiagnosed diabetes, the very person screening looks for, is counted as a
negative.

## 2. Exploratory data analysis

### 2.1 Questions

1. Can the survey's coded answers be decoded reliably?
2. How much is missing, and does missingness itself reveal the label?
3. Which answers are associated with a diagnosis, and do the patterns make clinical sense?

### 2.2 Splitting first

The data was split before any exploration: 362,592 people for training and 90,649 for the test (20%), stratified by
label. Everything in this section uses training rows only.

### 2.3 Findings

**The same code means different things in different questions.** In BRFSS, 7 can mean "don't know", seven days, or
"retired". For number-of-days questions 88 means "none", so it must become 0, not missing. A blanket replacement of 7,
9, 77 and 99 would damage valid answers without raising an error. Each variable therefore has its own decoding rule,
generated from the codebook's value labels ([`configs/missing_codes.yaml`](../configs/missing_codes.yaml)).

Two checks support the decoding. BMI computed from the decoded height and weight matches the CDC's own BMI within 0.5
kg/m² for 100% of the 328,696 people who have both. Only 4 values in the model inputs had a code the rules did not
expect.

**Missing answers are common for income, but do not reveal the label.** Income is missing for 19.1% of people, and their
diabetes rate (14.3%) is close to the average. No model input has a missing rate that differs by more than 5 percentage
points between people with and without a diagnosis. Rows were kept rather than dropped: only 238,886 of 362,592 training
rows have every input.

**Age, general health and weight separate the groups most clearly.** The rate of diagnosed diabetes rises from 1.4% at
ages 18-24 to 24.2% at 75-79, then falls to 19.8% at 80 and over. From "excellent" to "poor" general health it rises
from 3.2% to 36.1%. Median BMI is 30.3 with a diagnosis and 27.1 without.

![Share with diagnosed diabetes by age band](../reports/figures/eda_prevalence_by_age.png)

*Figure 1. Diagnosed diabetes by age band, training data, 95% CI.*

![Share with diagnosed diabetes by self-rated general health](../reports/figures/eda_prevalence_by_genhlth.png)

*Figure 2. Diagnosed diabetes by self-rated general health, training data, 95% CI.*

**Some associations should not be read as causes.** People with a diagnosis drink on fewer days per month (2.6 against
5.0). A plausible reason is that people are advised to drink less after a diagnosis. Kidney disease goes with a 40.7%
diabetes rate, against 13.0% without it, but it can also be a consequence of diabetes.

### 2.4 Conclusions from the exploration

- Decoding has to be done per variable and tested.
- Missing values can stay as information; there is no need to drop rows.
- The classes are imbalanced (14.5% positive), so accuracy would be misleading: always answering "no" would be right for
  most people and useful to nobody.
- The file has no blood pressure or cholesterol questions, which limits what any model can learn from it.

## 3. Experimental design

### 3.1 Candidate algorithms

Seven candidates cover a range of complexity: a dummy model, logistic regression, a shallow decision tree, a random
forest and three gradient-boosting libraries (scikit-learn's HistGradientBoosting, LightGBM [2] and XGBoost [3]). Deep
learning was out of scope. Logistic regression matters most as a reference: a more complex model has to earn its place
against it.

### 3.2 Evaluation

- **Primary metric: PR-AUC** (average precision). With few positives it shows how clean the list of flagged people is,
  which ROC-AUC can hide [4]. Its no-skill value is the prevalence, not 0.5.
- **Secondary:** ROC-AUC, Brier score, calibration, and sensitivity and specificity at fixed cut-offs.
- **Model selection:** five-fold stratified cross-validation on the training data, with the same folds for every model.
- **Final test:** one run on the held-out test set, with 500 bootstrap resamples for 95% intervals.

### 3.3 Cleaning and features

Values outside plausible limits become missing; no row is dropped. The limits are a height of 91 to 244 cm, a weight of
23 to 363 kg, a BMI from 12 to below 100, and at most 30 drinks per drinking day. In training they affected few values,
for example 153 BMI values.

Height and weight are combined into BMI. Three extra features (drinks per month, number of comorbidities, number of
daily difficulties) were tested and dropped: removing them changed PR-AUC by -0.0003 for logistic regression and 0.0000
for LightGBM.

### 3.4 Leakage controls

Leakage means that information unavailable in real use helps the model during training or testing.

- **Hidden leakage in blank answers.** Two pre-diabetes questions are skipped exactly when someone has diabetes. Even if
  the answers were ignored, their *blanks* would give the label away. They and eight other questions that depend on the
  diabetes answer are excluded, and an automated test keeps them out.
- **All steps inside one pipeline.** Decoding, imputation, scaling and encoding are part of the scikit-learn pipeline,
  so anything that is fitted sees only the training part of each fold.
- **An alarm for suspicious results.** A first logistic regression would have been investigated above a ROC-AUC of 0.90;
  it scored 0.8024. The strongest single feature, general health, reaches 0.6977 alone.
- **One-time test.** The model, cut-offs and risk bands were frozen and hashed before the test set was opened. The
  evaluation code refuses to run again with a different model, and the results file records one run. After that, a few
  test rows were only used to check that the API returns the same probabilities as the pipeline; no performance was
  measured.

### 3.5 Design limits

- Race and ethnicity are never inputs. They are used only to check the model for unequal performance.
- Survey weights are not used, because the goal is an individual estimate, not national prevalence.
- The split is by row and ignores the survey's sampling design, so the intervals may be somewhat too narrow.

## 4. Predictive modelling

### 4.1 Comparing candidates

Round 1 compared all candidates with untuned settings on a sample of 100,000 training rows. The boosting models and the
random forest, which was close behind, went on to the full training data.

| Model | Round 1 PR-AUC, 100,000 rows | Round 2 PR-AUC, 362,592 rows |
|---|---|---|
| HistGradientBoosting | 0.4076 ± 0.0106 | 0.4158 ± 0.0031 |
| LightGBM | 0.4049 ± 0.0094 | 0.4177 ± 0.0023 |
| XGBoost | 0.4045 ± 0.0080 | 0.4167 ± 0.0024 |
| Random forest | 0.4012 ± 0.0103 | 0.4097 ± 0.0028 |
| Logistic regression | 0.3881 ± 0.0109 | not in round 2 |
| Decision tree | 0.3475 ± 0.0066 | not in round 2 |
| Dummy | 0.1452 ± 0.0000 | 0.1452 ± 0.0000 |

*Cross-validated mean ± standard deviation over five folds.* On the full training data, logistic regression reached
0.3916 in a separate run on the same cross-validation scheme.

**More rows would add little.** LightGBM's cross-validated PR-AUC grows from 0.3791 with 14,503 training rows to 0.4160
with 203,051 and 0.4177 with 290,073. The curve is flattening: further progress needs better information, such as blood
pressure or laboratory values, more than it needs more of the same data.

![Learning curve of LightGBM](../reports/figures/learning_curve_lgbm.png)

*Figure 3. Learning curve (LightGBM, training data). Training and cross-validated scores move together as rows are
added.*

**Rebalancing the classes did harm.** Class weights left the ranking almost unchanged but worsened the Brier score of
logistic regression from 0.1049 to 0.1855, and of LightGBM from 0.1024 to 0.1804 (lower is better). SMOTE [5] also
lowered the PR-AUC of logistic regression by 0.0090. The model is therefore trained on the natural class ratio, and
sensitivity is controlled with the cut-off instead.

### 4.2 Tuning and the one-standard-error rule

The three boosting models were tuned with Optuna [6], 40 trials each, scored by three-fold cross-validation on 150,000
training rows. The best settings were then re-scored on the full training data with the original five folds.

| Tuned model | CV PR-AUC | Total leaves | Train minus CV PR-AUC |
|---|---|---|---|
| HistGradientBoosting | 0.4181 ± 0.0028 | 36,894 | 0.0263 |
| LightGBM | 0.4178 ± 0.0025 | 20,097 | 0.0139 |
| **XGBoost (chosen)** | 0.4175 ± 0.0022 | 12,181 | 0.0129 |

The differences are smaller than the uncertainty, so picking the top score would mean picking noise. The
one-standard-error rule [7] avoids this: take every model within one standard error of the best and choose the simplest.
The standard error was corrected for the overlap between cross-validation folds [8]. It is 0.00188, which puts the bar
at 0.41622. All three models pass it, and **XGBoost** has the fewest leaves.

Two caveats. Tuning barely improved the full-data score (+0.0006 for XGBoost); its main effect was less overfitting,
with the gap between training and cross-validation falling from 0.0633 to 0.0129. And the choice has a price: XGBoost's
ROC-AUC is lower than HistGradientBoosting's in every fold, by 0.0005 on average. That is too small to matter in use.

### 4.3 How much depends on other illnesses

Eight inputs are other diagnoses, such as kidney or heart disease. They help, but some may be consequences of diabetes.
Without them, cross-validated PR-AUC falls by 0.0234 to 0.3941. They stay in the model because people can answer them,
with the caveat that the model may partly recognise people who have lived with diagnosed diabetes for years.

### 4.4 Probabilities and cut-offs

All choices in this section used out-of-fold predictions: each training row is scored by a model that did not see it.

- **No extra calibrator.** The raw probabilities were already well calibrated (slope 1.0218). Isotonic regression gave a
  Brier score of 0.10245 against 0.10241 without it, and lowered PR-AUC from 0.4172 to 0.4150.
- **Screening cut-off, 13.7%:** the highest cut-off that still finds at least 80% of people with a diagnosis.
- **High-specificity cut-off, 30.5%:** the lowest cut-off that leaves at least 90% of people without a diagnosis
  unflagged.

Three details changed after the out-of-fold results were seen: the planned isotonic calibrator was dropped, the second
cut-off was redefined because the original one nearly coincided with the first, and one risk-band edge was moved to
match the screening cut-off. All three used training data only, came before the test run, and are logged as deviations.

## 5. Evaluation and deployment

### 5.1 Results on the test set

The test set has 90,649 people, 13,162 of them with a diagnosis.

| Model | PR-AUC (95% CI) | ROC-AUC (95% CI) | Brier score (95% CI) |
|---|---|---|---|
| **XGBoost (this project)** | 0.4204 (0.4116 to 0.4298) | 0.8135 (0.8099 to 0.8170) | 0.1022 (0.1010 to 0.1036) |
| Logistic regression, all inputs | 0.3961 (0.3873 to 0.4048) | 0.8037 (0.7999 to 0.8074) | 0.1045 (0.1032 to 0.1059) |
| Logistic regression, age + BMI + sex | 0.2920 (0.2852 to 0.2989) | 0.7356 (0.7313 to 0.7399) | 0.1140 (0.1126 to 0.1154) |
| Always predict the average | 0.1452 (0.1430 to 0.1476) | 0.5000 (0.5000 to 0.5000) | 0.1241 (0.1226 to 0.1258) |

![Precision-recall and ROC curves on the test set](../reports/figures/pr_roc_test.png)

*Figure 4. Precision-recall (left) and ROC curves (right). In the left panel, read the no-skill level from the dashed
line; the straight "dummy" diagonal only joins that model's two end points.*

- **The estimate held up.** Cross-validation had predicted a PR-AUC of 0.4175; the test gave 0.4204. There is no sign
  that model selection inflated the result.
- **Most of the value comes from the questions.** Going from three inputs to all of them raises the PR-AUC of logistic
  regression from 0.2920 to 0.3961. Replacing logistic regression with XGBoost adds 0.0244 (0.0205 to 0.0280). Where a
  fully transparent model is needed, logistic regression would be a reasonable choice.

### 5.2 Calibration

A calibrated model is one whose stated probabilities match what happens: of people given 20%, about 20% should have a
diagnosis. Poor calibration can mislead decisions even when the ranking is good [9].

Overall, the mean observed rate minus the mean estimate is 0.0003 (-0.0017 to 0.0026) and the slope is 1.029 (1.010 to
1.048). The slope's interval lies just above 1, which means the estimates sit very slightly too close to the average.
This is visible at the lowest risks, where the model over-predicts a little: in the second-lowest of 15 equal-sized
groups it predicts 1.09% and 0.74% is observed.

![Predicted against observed diabetes rate on the test set](../reports/figures/reliability_test.png)

*Figure 5. Predicted against observed rate in equal-sized groups of the test set.*

This describes the average. Section 5.5 shows that it does not hold equally for every group.

### 5.3 Cut-offs and risk bands

| Cut-off | Sensitivity (95% CI) | Specificity (95% CI) | Flagged who have a diagnosis (PPV) | Share flagged |
|---|---|---|---|---|
| Screening, 13.7% | 80.1% (79.5% to 80.9%) | 67.3% (67.0% to 67.7%) | 29.4% | 39.6% |
| High specificity, 30.5% | 43.8% (43.0% to 44.6%) | 90.0% (89.8% to 90.2%) | 42.6% | 14.9% |

At the screening cut-off, 2,613 of 13,162 people with a diagnosis are missed, and about seven in ten flagged people have
no diagnosis. At the higher cut-off fewer people are flagged needlessly, but more than half of the diagnosed people are
missed.

| Risk band | Share of people | Observed rate (95% CI) | Share of all diagnosed people |
|---|---|---|---|
| Low (0.0% to 5.0%) | 35.4% | 1.85% (1.70% to 2.00%) | 4.5% |
| Moderate (5.0% to 13.7%) | 25.1% | 8.90% (8.54% to 9.28%) | 15.3% |
| High (13.7% to 30.0%) | 24.2% | 21.27% (20.74% to 21.82%) | 35.4% |
| Very high (30.0% to 100.0%) | 15.4% | 42.22% (41.40% to 43.04%) | 44.7% |

### 5.4 Decision curve: is the model worth using?

Ranking metrics do not say whether acting on a model helps. Decision curve analysis [10] does this by setting a price:
at a cut-off of 13.7%, finding one case is considered worth 6.3 needless tests. *Net benefit* counts the people found
and subtracts the needless tests at that price.

This analysis uses out-of-fold predictions on the training data, because the test set had already been used.

| Cut-off | Model | Logistic regression, all inputs | Logistic regression, age + BMI + sex | Test everyone |
|---|---|---|---|---|
| 5.0% | **0.1118** | 0.1107 | 0.1070 | 0.1002 |
| 10.0% | **0.0871** | 0.0856 | 0.0755 | 0.0502 |
| 13.7% (screening) | **0.0721** | 0.0697 | 0.0544 | 0.0099 |
| 20.0% | **0.0507** | 0.0473 | 0.0271 | -0.0685 |
| 30.5% (high specificity) | **0.0263** | 0.0227 | 0.0061 | -0.2292 |

*Net benefit; higher is better, and testing nobody scores 0.*

![Net benefit of each strategy by cut-off](../reports/figures/decision_curve_oof.png)

*Figure 6. Decision curve, out-of-fold predictions on the training data.*

**What it shows.** The model has the highest net benefit at all five cut-offs, and all paired 95% intervals exclude
zero. At the screening cut-off, its advantage over testing everyone is worth 39.3 fewer needless tests per 100 people.
This is an exchange rate, not a head count: it already allows for the diagnosed people the model misses.

**What it does not show.**

- *It does not prove value for finding undiagnosed diabetes.* The "cases" are people who already have a diagnosis.
- *It does not make XGBoost essential.* At the screening cut-off its advantage over logistic regression with the same
  inputs is 0.00235 (0.00196 to 0.00271). The interval is narrow because the sample is large, not because the gain is
  clinically important.
- *It is not independent evidence.* The model and cut-offs were chosen on the same training data, so the result may be
  slightly optimistic.

### 5.5 Who the model works less well for

**Under-estimated risk by race and ethnicity.**

| Group | People | Average estimate | Observed rate | Sensitivity at screening cut-off (95% CI) |
|---|---|---|---|---|
| Black non-Hispanic | 7,010 | 16.8% | 21.1% | 81.9% (80.2% to 83.9%) |
| Other race non-Hispanic | 4,829 | 11.9% | 14.6% | 73.5% (70.9% to 77.4%) |
| Hispanic | 9,671 | 12.0% | 13.8% | 77.8% (75.2% to 79.8%) |
| Multiracial non-Hispanic | 2,148 | 13.1% | 13.6% | 79.2% (74.6% to 83.6%) |
| White non-Hispanic | 65,197 | 14.8% | 13.9% | 80.7% (79.9% to 81.7%) |
| Unknown | 1,794 | 15.8% | 15.7% | 81.2% (76.8% to 85.3%) |

The gap is largest for Black non-Hispanic people: the model estimates 16.8% on average and 21.1% is observed. Ranking
*within* each group is similar (ROC-AUC from 0.801 to 0.839), so the problem is mainly the level of the estimates.
Leaving race out of the inputs did not make the model fair. It left a difference in risk that the other answers do not
explain, and this has to be measured to be seen. The gap is reported here and on the demo page; it has not been
corrected.

**Weak sensitivity in young adults.**

| Age | Observed rate | Share flagged | Sensitivity (95% CI) | Specificity |
|---|---|---|---|---|
| 18-34 | 2.1% | 1.1% | 11.4% (8.0% to 14.9%) | 99.1% |
| 35-49 | 7.4% | 16.4% | 52.6% (49.6% to 55.2%) | 86.5% |
| 50-64 | 17.5% | 48.8% | 82.2% (81.0% to 83.3%) | 58.2% |
| 65+ | 21.9% | 63.1% | 86.9% (86.2% to 87.7%) | 43.6% |

In ages 18-34 the average estimate is right (2.1% against 2.1% observed). The problem is the single cut-off: few young
people ever reach 13.7%. A low result for a young adult is therefore weak reassurance. The same cut-off has the opposite
effect at 65 and over, where it flags 63.1% of people.

Results by sex and income are in Appendix B.

### 5.6 What drives the estimates

Shuffling one input at a time shows how much the model depends on it. The largest losses in PR-AUC are for age (0.066),
general health (0.054), BMI (0.050), kidney disease (0.024) and drinking days (0.017). SHAP values [11] put the same
three inputs first.

![Loss in PR-AUC when each input is shuffled](../reports/figures/permutation_importance_test.png)

*Figure 7. Permutation importance on a test subsample, computed during the single test run. Labels are BRFSS variable
names.*

In a separate check, one answer at a time was changed on 2,000 training profiles, for example from no kidney disease to
kidney disease. In all seven checks, every profile moved in the clinically expected direction. These are associations in
survey data, not effects: the model also gives a *lower* estimate to people who drink on more days, which is not advice
to drink.

### 5.7 Deployment

There are two versions of the same frozen model (`xgb_tuned` 1.0.0).

- **Reference version.** A FastAPI service in Docker. It loads the full scikit-learn pipeline, so training, testing and
  serving share one code path. It rejects implausible answers instead of silently treating them as missing.
- **Browser demo.** A static page on GitHub Pages that runs the trees in plain JavaScript. It needs no model server, and
  the answers stay on the visitor's device.

The browser demo is a second implementation, so it had to be proven equal to the first. A parity check compared both on
40,084 accepted forms: training rows, invented answers and deliberately broken forms. The largest difference in
probability was 6e-08, a rounding effect. No risk band or cut-off decision changed, and both versions rejected the same
broken forms for the same fields. 47 sampled training rows could not be entered in the form at all, because their values
lie outside its ranges, and were not compared. Parity shows that the two versions agree, not that the model is right.

![Example result page with an estimate, 100 figures, risk bands and cut-offs](images/result.png)

*Figure 8. The demo's result page for an invented person. It shows the observed rate among people with similar estimates
next to the estimate itself.*

Automated tests run on every push to `main`, and the demo is published only after they pass.

### 5.8 Possible improvements

1. **External validation on BRFSS 2025.** Apply the frozen model to a new survey year. This is the most useful next
   step, because the 2024 test set is spent.
2. **Cut-offs by age.** Study whether age-specific cut-offs find more young adults at an acceptable number of needless
   tests.
3. **Reducing the race and ethnicity gap.** Try group-wise recalibration or social factors. Both need a careful
   discussion, not just a better metric.
4. **A better label.** Blood-test results would make it possible to study undiagnosed diabetes. No change to the model
   can replace this.

Items 2 and 3 would produce a new model version and need fresh data for their final evaluation.

## 6. Conclusion

### 6.1 Summary of results

A questionnaire-based model can rank US survey respondents by their chance of reporting a diabetes diagnosis clearly
better than age, BMI and sex alone (PR-AUC 0.4204 against 0.2920), with probabilities that are accurate on average. The
advantage over a logistic regression with the same inputs is real but small.

The limits matter as much as the results:

- The label is a self-reported diagnosis. The model has not been shown to find undiagnosed diabetes.
- Risk is under-estimated for some racial and ethnic groups, and one cut-off misses most diagnosed young adults.
- The data is one year of a US telephone survey: self-reported, cross-sectional, without blood pressure or cholesterol
  questions, and with ages above 80 recorded as 80.
- Survey weights and the sampling design are ignored, so the results do not estimate national figures.
- The associations are not causal, and other illnesses may be consequences of diabetes.

It remains a technical demo, not a medical device.

### 6.2 Lessons from the project

- **The label decides what the model can claim.** Better algorithms cannot fix a target that counts undiagnosed people
  as healthy.
- **Blank answers can leak.** Checking only the values would have missed a question whose blanks give the label away.
- **A strong simple baseline keeps conclusions honest.** Without it, the gain from XGBoost would have looked much
  larger.
- **Good average calibration can hide unequal errors.** The gaps only appeared in the subgroup tables.
- **Writing rules down before seeing results helps.** It made the model choice easy to defend and the deviations easy to
  list.

## 7. References

1. Centers for Disease Control and Prevention. *Behavioral Risk Factor Surveillance System, 2024 annual survey data.*
   <https://www.cdc.gov/brfss/annual_data/annual_2024.html>
2. Ke G, et al. LightGBM: a highly efficient gradient boosting decision tree. *Advances in Neural Information Processing
   Systems* 30, 2017.
3. Chen T, Guestrin C. XGBoost: a scalable tree boosting system. *KDD*, 2016. <https://doi.org/10.1145/2939672.2939785>
4. Saito T, Rehmsmeier M. The precision-recall plot is more informative than the ROC plot when evaluating binary
   classifiers on imbalanced datasets. *PLOS ONE* 10(3), 2015. <https://doi.org/10.1371/journal.pone.0118432>
5. Chawla NV, et al. SMOTE: synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*
   16, 2002. <https://doi.org/10.1613/jair.953>
6. Akiba T, et al. Optuna: a next-generation hyperparameter optimization framework. *KDD*, 2019.
   <https://doi.org/10.1145/3292500.3330701>
7. Breiman L, Friedman J, Olshen R, Stone C. *Classification and Regression Trees.* Wadsworth, 1984.
8. Nadeau C, Bengio Y. Inference for the generalization error. *Machine Learning* 52(3), 2003.
   <https://doi.org/10.1023/A:1024068626366>
9. Van Calster B, et al. Calibration: the Achilles heel of predictive analytics. *BMC Medicine* 17, 2019.
   <https://doi.org/10.1186/s12916-019-1466-7>
10. Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. *Medical Decision
    Making* 26(6), 2006. <https://doi.org/10.1177/0272989X06295361>
11. Lundberg SM, et al. From local explanations to global understanding with explainable AI for trees. *Nature Machine
    Intelligence* 2, 2020. <https://doi.org/10.1038/s42256-019-0138-9>

## Appendix A: where the numbers come from

| Sections | Files |
|---|---|
| 1, 2.2 | `data/manifests/ingestion_manifest.json`, `data/manifests/split_manifest.json` |
| 2.3, 2.4 | `reports/metrics/eda_train.json`, `cleaning_funnel_train.json` |
| 3.3, 3.4 | `cleaning_funnel_train.json`, `ablation_features.json`, `lr_sanity_train_cv.json` |
| 4.1 | `model_zoo_round1.json`, `model_zoo_round2.json`, `lr_sanity_train_cv.json`, `learning_curve_lgbm.json`, `ablation_imbalance.json` |
| 4.2, 4.3 | `tuning_{hgb,lgbm,xgb}.json`, `tuned_cv5_full.json`, `day4a_frozen_config.json`, `ablation_groupB_tuned.json` |
| 4.4 | `calibration_champion.json`, `day4a_frozen_config.json` |
| 5.1-5.3, 5.5, 5.6, Appendix B | `test_evaluation.json`, `clinical_checks.json` |
| 5.4 | `decision_curve_oof.json` |
| 5.7, Appendix C | `browser_parity.json`, `models/metadata.json` |

The list of excluded questions and the rules for the split, cut-offs and bands are in
[`configs/base.yaml`](../configs/base.yaml).

## Appendix B: subgroup results

Test set, screening cut-off. PR-AUC is left out because it depends on how common diabetes is in each group.

| Group | People | Average estimate | Observed rate | ROC-AUC (95% CI) | Sensitivity (95% CI) |
|---|---|---|---|---|---|
| Sex: Female | 47,291 | 14.0% | 13.9% | 0.811 (0.805 to 0.816) | 79.0% (77.9% to 80.0%) |
| Sex: Male | 43,358 | 15.0% | 15.2% | 0.816 (0.811 to 0.820) | 81.3% (80.4% to 82.3%) |
| Age: 18-34 | 15,952 | 2.1% | 2.1% | 0.779 (0.751 to 0.802) | 11.4% (8.0% to 14.9%) |
| Age: 35-49 | 17,541 | 7.6% | 7.4% | 0.807 (0.795 to 0.818) | 52.6% (49.6% to 55.2%) |
| Age: 50-64 | 22,763 | 17.5% | 17.5% | 0.781 (0.774 to 0.789) | 82.2% (81.0% to 83.3%) |
| Age: 65+ | 34,393 | 21.8% | 21.9% | 0.742 (0.736 to 0.748) | 86.9% (86.2% to 87.7%) |
| Race/ethnicity: Black non-Hispanic | 7,010 | 16.8% | 21.1% | 0.801 (0.791 to 0.813) | 81.9% (80.2% to 83.9%) |
| Race/ethnicity: Other race non-Hispanic | 4,829 | 11.9% | 14.6% | 0.832 (0.818 to 0.847) | 73.5% (70.9% to 77.4%) |
| Race/ethnicity: Hispanic | 9,671 | 12.0% | 13.8% | 0.839 (0.829 to 0.848) | 77.8% (75.2% to 79.8%) |
| Race/ethnicity: Multiracial non-Hispanic | 2,148 | 13.1% | 13.6% | 0.829 (0.803 to 0.849) | 79.2% (74.6% to 83.6%) |
| Race/ethnicity: White non-Hispanic | 65,197 | 14.8% | 13.9% | 0.810 (0.805 to 0.814) | 80.7% (79.9% to 81.7%) |
| Race/ethnicity: Unknown | 1,794 | 15.8% | 15.7% | 0.804 (0.776 to 0.832) | 81.2% (76.8% to 85.3%) |
| Income: under $15k | 4,133 | 21.6% | 21.6% | 0.776 (0.761 to 0.792) | 87.8% (85.7% to 89.7%) |
| Income: $15-25k | 6,627 | 22.2% | 22.4% | 0.780 (0.767 to 0.792) | 88.9% (87.2% to 90.4%) |
| Income: $25-35k | 8,173 | 18.9% | 18.8% | 0.803 (0.791 to 0.812) | 89.3% (87.5% to 90.6%) |
| Income: $35-50k | 9,967 | 16.9% | 17.0% | 0.801 (0.792 to 0.811) | 85.3% (83.5% to 86.8%) |
| Income: $50-100k | 22,117 | 13.7% | 13.6% | 0.811 (0.804 to 0.818) | 78.5% (77.0% to 79.8%) |
| Income: $100-200k | 16,444 | 9.8% | 10.1% | 0.813 (0.805 to 0.823) | 65.2% (63.0% to 67.3%) |
| Income: $200k or more | 5,922 | 7.0% | 6.6% | 0.830 (0.809 to 0.849) | 56.8% (52.2% to 61.7%) |
| Income: Unknown | 17,266 | 14.3% | 14.4% | 0.804 (0.795 to 0.812) | 78.8% (77.2% to 80.3%) |

Household income is missing for the "Unknown" income row. Sensitivity is lower in high-income groups, where fewer people
have a diagnosis and fewer reach the cut-off; average estimates stay close to the observed rates at every income level.

## Appendix C: model configuration

- **Model:** XGBoost, 489 trees, depth 5, learning rate 0.0233, minimum child weight 66.7, row sampling 0.586, column
  sampling 0.423, L2 1.412, L1 0.0043.
- **Inputs:** 32 questions: `SEXVAR`, `GENHLTH`, `PHYSHLTH`, `MENTHLTH`, `EXERANY2`, `RMVTETH4`, `CVDINFR4`, `CVDCRHD4`,
  `CVDSTRK3`, `ASTHMA3`, `CHCCOPD3`, `ADDEPEV3`, `CHCKDNY2`, `HAVARTH4`, `MARITAL`, `EDUCA`, `RENTHOM1`, `EMPLOY1`,
  `INCOME3`, `WEIGHT2`, `HEIGHT3`, `DECIDE`, `DIFFWALK`, `DIFFDRES`, `DIFFALON`, `USENOW3`, `ECIGNOW3`, `ALCDAY4`,
  `AVEDRNK4`, `DRNK3GE5`, `_AGE80`, `_SMOKER3`. Meanings are in the [data dictionary](data_dictionary.md).
- **Seed:** 42. **Model file:** `models/champion.joblib`, SHA-256
  `cc50be4a203a4393e5def2a68e1fadfb06345fad07b09b4d707ed933cbdfdc6a`.
- **Reference environment:** Python 3.12.15, scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.0.6, NumPy 2.5.3.

## Appendix D: use of AI assistance

Claude, an AI assistant by Anthropic, was used throughout the project: to write and review code and tests, suggest
analysis options, check for errors and draft documentation, including this report. The maintainer made or approved the
project decisions, in several cases following a recommendation from Claude. The [decision log](decision_log.md) records
them with their reasons, including the options that were rejected.

AI-written code and text can be wrong while sounding right. The safeguards were the same ones that protect against human
error: automated tests, results read from saved files instead of typed from memory, a test set that could only be used
once, and a record of mistakes found along the way.
