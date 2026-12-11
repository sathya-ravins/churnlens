# Retention planner results

Output of `PYTHONPATH=src python tools/compare_plans.py --budgets 250 500 1000 2000 5000 10000 20000 40000`
on 2026-12-11, using champion version 1 (LightGBM) on the 1,409 test customers the
model never trained on. "Net" is expected saved revenue minus offer cost, in the
dataset's dollars. The offer terms are assumptions, not measured values.

Test customers: 1409. Terms: OfferTerms(budget=0, discount=0.2, discount_months=3, contact_cost=2.0, save_rate=0.3, horizon_months=12)

| Budget $ | Knapsack contacts | Knapsack net $ | By-risk contacts | By-risk net $ | Gain | Optimal | Solve s |
|---:|---:|---:|---:|---:|---:|:---:|---:|
| 250 | 5 | 847 | 4 | 793 | +6.8% | yes | 0.02 |
| 500 | 9 | 1,702 | 9 | 1,604 | +6.1% | yes | 0.00 |
| 1,000 | 19 | 3,357 | 19 | 3,282 | +2.3% | yes | 0.01 |
| 2,000 | 39 | 6,546 | 39 | 6,434 | +1.8% | yes | 0.02 |
| 5,000 | 97 | 14,965 | 99 | 14,955 | +0.1% | yes | 0.00 |
| 10,000 | 197 | 26,298 | 201 | 26,184 | +0.4% | yes | 0.01 |
| 20,000 | 408 | 41,903 | 413 | 41,890 | +0.0% | yes | 0.01 |
| 40,000 | 761 | 49,831 | 852 | 49,527 | +0.6% | yes | 0.00 |

## Reading it

- The knapsack plan is never worse than contacting the highest-risk customers first,
  as it should be, but with these terms it is only 0 to 7% better. The gain is largest
  at small budgets, where a few slots go to customers with higher monthly charges
  instead of slightly higher risk.
- The gap is small because in this dataset risk and price move together. Of the 10%
  of test customers with the highest predicted risk, 96.4% are on fibre (44.2% of all
  test customers), and their median monthly charge is $80.43 against $70.70 overall.
  Spearman correlation between predicted risk and monthly charge is 0.40. The planner
  matters more when that link is weak, or when offer costs differ a lot per customer.
- At $40,000 the by-risk rule contacts 91 more customers than the planner for less
  net value: those customers are expected to cost more in discounts than they save.
  The planner drops anyone with a negative expected net, whatever the budget.
- Every solve was proven optimal by OR-Tools in under 0.03 s.
