# Synthetic Socioeconomic and Employment Survey

The SSES contains 5,000 fictional adult respondents in five fictional regions. The geography, population groups, currency, distributions, and relationships are illustrative assumptions. They provide examples for developing SurveyGuard and do not represent actual survey estimates.

## Reproduce the reference file

From the repository root, run the generator with the project environment.

```sh
.venv/bin/python scripts/generate_data.py
.venv/bin/python scripts/generate_data.py --seed 123 --output data/synthetic_survey_seed_123.csv
```

The default seed is 42 and the default destination is `data/synthetic_survey_clean.csv`. The script uses one NumPy random generator across both stages. Repeating a seed with the same code and library versions reproduces the output. This reference used NumPy 2.5.5 and pandas 3.1.2.

## Households and adults

Households are drawn until their adult rosters total 5,000 respondents. Region is drawn with probabilities of 24%, 21%, 19%, 18%, and 18%, in dictionary order. Each region contains three equally likely districts. Urban residence is more likely in a Vale district (68% versus 32%). Household size is one plus a Poisson draw with mean 2.4 in urban areas and 3.2 in rural areas, capped at 10 members. Every household has an adult head. Each remaining member contributes to the adult roster with probability 0.64. The last adult roster is capped at the remaining respondent quota.

Household location, population group, size, income, food insecurity, and assistance are copied to each adult record. Count households once by household ID when summarizing these variables at household level. Adult rosters contain exactly one head and up to one resident spouse or partner. Head and other adult ages use rounded, clipped normal draws. Partner ages cluster around head age. Adult children must be at least 18 years younger than the head. A respondent may be partnered without a partner in the household roster.

## Education and employment

Schooling uses a rounded normal draw with a higher urban mean and a lower mean at older ages. Completed schooling is limited to the years available since age six and capped at 22. The schooling bands define education level. Literacy and vocational training are yes/no draws with probabilities that rise with schooling. Urban residence also raises the probability of vocational training.

Labor force participation varies with age, schooling, and vocational training. Among participants, unemployment is more likely among younger and urban respondents and less likely with more schooling or training. People with zero potential post-school work years are outside the labor force in this simulation. Potential experience begins at age 15 or the end of schooling, whichever comes later. Completed work experience follows a binomial distribution with that many potential years. Unemployment duration uses a geometric draw shifted to allow zero completed months and capped by age. Employment type and sector distributions vary by residence, and hours follow a rounded, clipped normal distribution.

For paid workers, the generator draws proposed earnings from a lognormal distribution, which produces a long right tail. Its median increases with schooling, experience, urban residence, and hours. A smooth cap based on each adult's equal share of household income compresses the upper tail. The remaining household income represents other sources, including income outside recorded main jobs, and is not itemized. Unpaid family workers have zero cash earnings. Employees with more schooling or urban residence have higher probabilities of a formal contract.

## Financial inclusion and welfare

Monthly household income uses a lognormal distribution with a higher median in urban households and households with more adults. Income divided by the square root of household size serves as an illustrative measure of resources. Lower resources increase the chance of food insecurity, which in turn increases the chance of assistance. Having more resources makes bank accounts and savings more likely. Borrowing is more likely among account holders and adults in food-insecure households. When reported, savings and borrowing amounts use right-skewed lognormal distributions that scale with household resources.

## Skip patterns and limitations

Blank CSV cells represent structural missing values. Main job fields are blank outside employment. Formal contract is asked only of employees, duration only of unemployed respondents, savings amount only of respondents with savings, and loan amount only of respondents who borrowed. A blank in an applicable field would mean unexpected missingness. None is introduced in this clean dataset. Zero earnings for unpaid family work and zero completed months of unemployment are observed values.

The data use a fixed adult quota with partial coverage of the final household and contain no survey weights or design variables. Household-size counts include members who are outside the respondent roster. The simplified classification treats job search as an unemployment criterion and does not model job search by employed people, concurrent schooling and work, or full employment histories. Household income is simulated before earnings, and the earnings cap can dampen inequality in the upper tail. The food insecurity categories are simulated responses rather than scores from a questionnaire. The modeled associations do not support population inference or causal conclusions.

See [data dictionary](data_dictionary.csv) for field definitions, ranges, units, and skip rules.
