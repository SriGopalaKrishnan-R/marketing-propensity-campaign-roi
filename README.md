# Marketing Propensity Modeling and Campaign ROI Optimization

## Why I Built This
Marketing outreach costs money on every call or offer sent out. If a propensity model is trained with post-call information or deployed without an expected-value cutoff, teams end up wasting budget on prospects who were unlikely to convert or relying on inflated offline metrics that fail in production.

Using real bank direct-marketing data (`bank.csv`, 41,188 prospects, 11.27% conversion rate), I built a clean pre-call propensity model, audited and removed target leakage, tested model stability across interest-rate regimes, and optimized outreach depth around campaign profit.

## How the Pipeline Works

1. **Target Leakage Audit**
   The dataset includes call duration in seconds, which is only known after a call finishes. I ran an ablation test showing that keeping call duration artificially pushes ROC-AUC up to 0.950 and top-decile lift to 5.87x. I dropped it completely from the production pipeline so all models only use features known before dialing.

2. **Macroeconomic SQL, PySpark, HiveQL, and Customer Engineering**
   I profiled conversion behavior and realized net margin across 3-month Euribor interest-rate environments using DuckDB SQL, PySpark (`src/spark_hive_etl.py`), and HiveQL (`hive_queries.hql`). I then built pre-call attributes capturing prior campaign outcomes, contact fatigue ratios, customer age segments, cellular contact channel, and macro spreads between employment variation and interest rates.

3. **Propensity Model Benchmark**
   On a stratified 20% holdout split (8,238 prospects, 928 conversions), I compared Logistic Regression, Random Forest, a Neural Network (MLP), HistGradientBoosting, and Platt-calibrated XGBoost.

4. **Expected Value Outreach Targeting**
   Using a net product margin of 180 USD per conversion and an outreach cost of 12 USD per contact, any prospect whose calibrated conversion probability exceeds 6.67% (12 divided by 180) has positive expected value. I compared this Bayesian breakeven rule against blanket calling, a simple business rule heuristic, and a strict top-20% propensity cap.

## Results on the Holdout Set (8,238 Prospects, 928 Conversions)

### Pre-Call Model Benchmark (Zero Leakage)

| Model | ROC-AUC | PR-AUC | Brier Score | Top-Decile Lift |
| --- | --- | --- | --- | --- |
| Neural Network (MLP) | 0.7909 | 0.4527 | 0.0787 | 4.33x |
| Logistic Regression | 0.7936 | 0.4531 | 0.0784 | 4.29x |
| Random Forest | 0.8056 | 0.4820 | 0.0762 | 4.50x |
| HistGradientBoosting | 0.8069 | 0.4789 | 0.0765 | 4.41x |
| XGBoost (Calibrated) | 0.8070 | 0.4855 | 0.0759 | 4.55x |

### Campaign Economics Comparison

| Strategy | Share Contacted | Conversions Captured | Conversion Rate | Net Profit (USD) | Campaign ROI |
| --- | --- | --- | --- | --- | --- |
| Blanket Campaign (100%) | 100.0% | 100.0% | 11.26% | 68,184 | 69.0% |
| Rule Heuristic | 32.8% | 70.8% | 24.28% | 85,788 | 264.2% |
| Top-20% Propensity | 20.0% | 65.2% | 36.71% | 89,124 | 450.7% |
| Bayesian EV Cutoff (6.67%+) | 41.4% | 79.5% | 21.63% | 91,896 | 224.4% |

Targeting only prospects above the 6.67% breakeven probability cuts outbound call volume by 58.6%, retains 79.5% of total conversions, increases net profit by 34.8% (from 68,184 USD to 91,896 USD), and more than triples campaign ROI from 69.0% to 224.4%.

## Visualizations

### Macro Regimes, Contact Fatigue, and Leakage Ablation
![Marketing EDA and Leakage Audit](figures/01_eda_macro_and_leakage_audit.png)

### Model Benchmark, Cumulative Gains, and Decile Lift
![Propensity Lift and Gains](figures/02_propensity_lift_and_gains.png)

### Profit Curve, Strategy Comparison, and Segment EV Heatmap
![Economic Campaign ROI](figures/03_economic_campaign_roi.png)

### TreeSHAP Drivers and Macro-Regime Stress Test
![SHAP Targeting Insights](figures/04_shap_targeting_insights.png)

The strongest TreeSHAP drivers are macroeconomic and channel signals (`nr_employed` at 0.316, `rate_x_conf_interaction` at 0.256, `emp_var_rate` at 0.207, `cons_conf_idx` at 0.129, and `has_cellular` at 0.122). Under low-rate environments (Euribor under 2%), base conversion jumps to 24.3% with 0.809 ROC-AUC and +72.2 USD expected value per contact for 60+ prospects, whereas high-rate environments (4.5% or above) drop to 4.95% conversion.

## How to Run

```bash
cd 03_marketing_propensity_economic_lift
python run_pipeline.py
python src/spark_hive_etl.py
```

The Spark SQL pipeline (`src/spark_hive_etl.py`, matching `hive_queries.hql`) runs locally on PySpark 4.3.0 with OpenJDK 17 to aggregate prospect volume, conversion rate, and net margin across Euribor rate regimes and prior campaign outcomes (`outputs/spark_hive_macro_summary.csv`). When `HADOOP_HOME` is configured on a cluster, it enables the Hive Metastore via `enableHiveSupport()`.
