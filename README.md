# CodeVerse-ITCS-3162-Project
Employee Retention &amp; Job Satisfaction Analysis

Dataset
Input: JobSatisfaction.csv (14,999 employee records; 10 original features)
Topics: Satisfaction, performance evaluation, project load, working hours, tenure, workplace accidents, attrition, promotions, department, and salary category
Data Quality: No missing values in the supplied dataset

Week 1 — Team Collaboration and Infrastructure
Established a GitHub repository for project files and version control.
Collaborated with team members and assigned team roles and tasks.

Week 2 — Data Audit, Distributions, and Metadata
Used Python (pandas and matplotlib) to examine data types, missing values, distinct values, and descriptive statistics.
Created distribution bar charts for Salary, PromotionLast5years, WorkAccident, Department, and LeftCompany.
Added HR_Metadata_Dictionary.csv, defining each of the 10 HR fields, its data type, and its unique values or range.
Added HR_Unique_Value_Frequencies.csv, detailing unique values and their frequencies for each feature.
Supporting outputs include data_audit.csv and descriptive_statistics.csv.

Week 3 — Investigation: Cleaned & Binned Dataset (Deliverable 3: Processed Boolean Feature Matrix)
Script: week3_binning.py (Python version of the KNIME Auto-Binner -> Rule Engine -> One to Many workflow). Run with `python week3_binning.py`.
Cleaning: trimmed and lowercased Department and Salary (e.g. "IT" -> "it"); checked for missing values, binary flags, and valid 0–1 ranges. The 3,008 duplicate rows were kept because the data has no employee ID, so identical rows may be different employees.
Auto-Binner (equal frequency): SatisfactionLevel, LastEvaluation, and AverageMonthlyHours were each split into Low / Medium / High bins of about 33% each.
- SatisfactionLevel: Low ≤ 0.52, Medium 0.53–0.76, High ≥ 0.77
- LastEvaluation: Low ≤ 0.61, Medium 0.62–0.82, High ≥ 0.83
- AverageMonthlyHours: Low ≤ 168, Medium 169–232, High ≥ 233
Rule Engine (rule-based labeling):
- NumberProject: ≤ 2 Underloaded, 3–5 Normal, ≥ 6 Overloaded
- TimeSpendCompany: ≤ 3 Early, 4–6 Mid, ≥ 7 Veteran
- WorkAccident, LeftCompany, PromotionLast5years: 1 Yes, 0 No
One to Many (Boolean encoding): the 10 labeled features became a 14,999 × 34 matrix of 0/1 values. Each row has exactly one 1 per original feature, so every row sums to 10.
Outputs (outputs/week3/): cleaned_binned_dataset.csv, boolean_feature_matrix.csv (input for Apriori in Week 4), auto_binner_summary.csv, rule_engine_summary.csv.

Week 4: week4_association_mining.py is the Python version of the KNIME pipeline (Association Rule Learner → Row Filter → Sorter). It reads boolean_feature_matrix.csv (14,999 × 34) from your repo.

Rule extraction: Apriori at support ≥ 5% and confidence ≥ 60% found 1,924 frequent itemsets and 4,489 rules.
Row Filter: keeps rules with lift ≥ 1, a single-item consequent, and no overlap between the same original feature on both sides. This leaves 2,210 rules.
Sorter: ranks by lift, then confidence, then support.
Attrition pass: a second pass at confidence ≥ 35% and lift ≥ 1.3 produced 129 rules, since only about 24% of employees leave.
Main finding: employees who leave tend to be either underloaded (low hours, few projects, low satisfaction) or overloaded (high hours, many projects, low satisfaction). Both patterns have about 90% confidence and lift of about 3.8.
Outputs: all CSV files are uploaded to week4.zip.

Week 5 — Association Driver Analysis
Deliverable 5: Satisfaction Driver Report
Analyzed association rules predicting low employee satisfaction to identify potential drivers of dissatisfaction and turnover. Of the 75 rules predicting low satisfaction, 37 rules containing LeftCompany_Yes as a condition were removed. The remaining 38 rules revealed two major employee profiles.

Profile 1: Underloaded Employees
Assigned only 2 projects. Work 168 or fewer hours per month. Performance evaluation scores of 0.61 or lower. Approximately 1,600 employees fit this profile. Strongest rule: 95.4% confidence and 2.76 lift. These findings suggest that limited responsibilities, disengagement, and low performance evaluations may be associated with employee dissatisfaction.

Profile 2: Overloaded Employees
Assigned 6–7 projects. Work 233 or more hours per month. Typically have 4–6 years of tenure. Approximately 900 employees fit this profile. Strongest rule: 95% confidence and 2.74 lift. These findings suggest potential burnout and insufficient recognition or career advancement among experienced employees.

Key Findings
34.6% of employees experience low satisfaction. 23.8% of employees left the company. Underloaded and overloaded employees experience the highest turnover risk, approximately 3.8 times the company average. Employees with moderate workloads of 3–5 projects did not appear in the extracted low-satisfaction rules. Workload imbalance is a major factor associated with employee dissatisfaction.

HR Recommendations
Balanced Workload Distribution: Redistribute projects to reduce excessive workloads and provide meaningful assignments to underloaded employees. Employee Recognition and Career Advancement: Establish clearer promotion opportunities and recognize employees managing demanding workloads. Regular Employee Check-Ins: Conduct quarterly satisfaction surveys and performance meetings to identify disengagement and workload concerns.

Limitations
Association rules identify relationships rather than causation. The absence of employee IDs prevents duplicate verification and longitudinal analysis. Minimum support thresholds may exclude less frequent employee characteristics.

Final Project Report
The final report consolidates the project findings from Weeks 1–5, including:
Project Overview
Data Preprocessing Pipeline
Methodology
Modeling Process
Evaluation Results
Key Drivers of Satisfaction
Challenges Encountered
Strategies to Address Challenges
Key Findings
Recommendations

Contribution Log
Krishika Sandiri: GitHub repository setup and infrastructure. Technical distribution audit. HR metadata definitions and unique value analysis. Pipeline construction. Satisfaction Driver Report: Strategy. Final Report: Key Drivers of Satisfaction, Challenges Encountered, Key Findings, and Recommendations.
Emmanuel Onamade: Team organization. Data binning and Boolean transformation. Satisfaction Driver Report: Deep Dive. Final Report: Methodology, Evaluation Results, and Modeling Process.
Sowmya Ravuri: Employee data distribution analysis. Satisfaction Driver Report: Strategy. Development of HR recommendations addressing workload distribution, employee recognition, and satisfaction. Final Report: Overview, Data Preprocessing Pipeline, and Strategies to Address Challenges.
