# Chagas and housing conditions in rural Ecuador

**If a team can’t visit every home, what can a housing survey tell us about where to start?**

In rural Loja, Ecuador, [a field study](https://doi.org/10.1371/journal.pntd.0004142) linked sanitation around the home to the likelihood of infestation by triatomine bugs. These insects can carry [*Trypanosoma cruzi*](https://www.who.int/news-room/fact-sheets/detail/chagas-disease-%28american-trypanosomiasis%29), the parasite that causes Chagas disease.

Our team used a 2005 housing survey from Loja to investigate whether construction materials, sanitation and nearby animal enclosures could help identify homes where **infected bugs had been found**. I compared three models to see how many of those homes each could identify with a limited number of visits.

The survey records each home’s entomological status in `Status entomologico`. In our coursework, `Positiva` meant finding at least one infected bug in the home. A `Negativa` label leaves open the possibility that bugs went undetected. Neither label tells us whether a resident had Chagas disease.

## Choosing which homes to flag

A lower score cutoff puts more homes on the list and can catch more positives. It also means more visits. I wanted to know how well a cutoff chosen for one group of homes would work for the next.

For this exercise, I assumed a team could visit **40% of homes**, rounding down to whole visits. For a group of 192 homes, that would leave room for 76 visits.

## Comparing the models on the same homes

In a previous evaluation of the restricted survey, **960 of 1,000** records had valid responses for all 38 predictors and the outcome. I used the same stratified split for all [three models](chagas_analysis/classification.py) so each one faced the same homes at every step.

| Stage | Homes | Decision |
| --- | ---: | --- |
| Training | 576 | Fit the three models, giving more weight to the rarer positive class. |
| Validation | 192 | Choose a cutoff for each model that captures as many positive homes as possible within 76 visits. Select the model here. |
| Test | 192 | Keep the cutoffs fixed. Check how many homes each model flags and how many positives it finds. |

### What happened on the test set

All three models stayed within the limit on validation. **All three exceeded it on the test set.** The support vector machine (SVM), selected on validation, flagged **85 of 192 homes**. That was nine over the limit, even though the two groups were the same size.

The SVM found **55%** of homes with a positive label (recall). Among the homes it flagged, **12.9%** had a positive label (precision).

| Model | Test homes flagged | Recall | Precision | ROC AUC |
| --- | ---: | ---: | ---: | ---: |
| SVM, selected on validation | 44.3% | 0.550 | 0.129 | 0.602 |
| Random forest | 42.2% | 0.600 | 0.148 | 0.561 |
| Neural network | 43.8% | 0.500 | 0.119 | 0.546 |

The random forest caught more positives on the test set. Choosing it after seeing those results would undermine the independent comparison. I ranked models on validation recall, using precision and then average precision to break ties.

**A fixed cutoff did not guarantee a fixed number of visits.** More homes in the test set scored above each cutoff. The SVM also showed weak discrimination (ROC AUC 0.602). A single split from one place and year offers too little evidence to guide field visits.

## Check the Loja results offline

Run this from the repository root with Python 3.13. It uses only the standard library.

```bash
python -m chagas_analysis.audit
```

The [audit](chagas_analysis/audit.py) checks the arithmetic behind the [reported test metrics](evidence/loja_test.csv). For each model, it looks for whole counts that reproduce the rounded percentages. It stops if the answer is ambiguous or the models imply different numbers of positive homes.

For example, **11 of 85** gives the SVM’s reported precision of 0.129. If those 11 represent 55% of all positives, the test set contained **20 positive homes**. The other two models imply the same total.

These counts come from the rounded rates. Recalculating ROC AUC requires the individual scores, and training the models again requires authorized access to the survey.

## How I prepared the survey

I excluded 40 incomplete records before making the 60/20/20 split with seed 42. This can bias the comparison if those homes differ systematically from the rest. I fitted the SVM and neural network scalers on the training rows alone.

The [field mapping](chagas_analysis/data.py) reads the original Spanish headers from a UTF-8 CSV. It groups the predictors into sanitation and construction (20), animal pens and rodents (5), and vegetation and stored products (13). A permitted zero leaves the indicator off. The quality report counts blank and invalid answers by field while excluding each affected home only once.

### Exploring housing profiles

I also asked whether similar housing conditions tended to occur together. For this [separate analysis](chagas_analysis/clustering.py), I grouped homes using housing characteristics alone and examined the labels afterward. Cluster membership never entered the classifiers.

I compared two to five groups using silhouette scores within each distance measure. Binary k-modes used Hamming distance and five seeded starts. Hierarchical clustering used Jaccard distance with single, complete and average linkage. In the earlier evaluation, two-group k-modes had a Hamming silhouette of 0.269.

To limit disclosure, the report describes features only for groups of at least 25 homes. It reports a positive rate only when each class has at least five homes in that group.

## Run with an authorized local CSV

Use this [command](chagas_analysis/__main__.py) only with permission to process the survey. The repository excludes the original records, questionnaire and local reports. In a Python 3.13 virtual environment, install the [pinned dependencies](requirements.txt) and run the analysis.

```bash
python -m pip install -r requirements.txt
python -m chagas_analysis --data data/input.csv --seed 42 --screening-budget 0.4 --output reports/aggregate.json
```

The command checks the header, row widths and availability of at least ten valid records per class. It never downloads a replacement. It also rejects budgets that would lose precision during conversion.

The aggregate JSON records the seed, budget, software versions and SHA-256 fingerprint of the CSV. The local version marker, `local_file_modified_utc`, gives the file’s last modification time in UTC. It does not identify a publisher’s edition. The report omits identifiers, coordinates and file paths.

Use local paths for both files. UNC paths and URLs are rejected. Omit `--output` to print the report or use a lowercase `.json` filename, which this repository ignores. Keep the report private.

## Source and credits

**2005 housing questionnaire** · *Proyecto Salud Comunitaria Universidad de Ohio*

**David Mateo Escobar Zambrano** · I worked with Juan Sebastián Andrade Salazar and Nathaly Melisa Villenas Córdoba on the two original course projects. I helped prepare the data, select features, fit the SVM and interpret the results.

For this edition, I combined the two projects and revised the preprocessing and evaluation. Those changes limit direct comparisons with the classroom results.
