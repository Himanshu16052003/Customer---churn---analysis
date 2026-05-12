"""
========================================================
 PROJECT 2: Customer Churn Analysis
 Tools: Python (Pandas, NumPy, Matplotlib, Seaborn, Sklearn)
 Author: Himanshu Saxena
========================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_curve, auc)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────
# STEP 1: Generate Realistic Customer Dataset
# ──────────────────────────────────────────────

np.random.seed(42)
n = 1500

# Customer profiles
tenure         = np.random.randint(1, 72, n)           # months
monthly_charge = np.round(np.random.uniform(20, 120, n), 2)
total_charges  = np.round(monthly_charge * tenure * np.random.uniform(0.9, 1.1, n), 2)
num_products   = np.random.randint(1, 5, n)
support_calls  = np.random.randint(0, 10, n)
age_group      = np.random.choice(['18-25','26-35','36-45','46-55','55+'], n,
                                   p=[0.15, 0.30, 0.25, 0.20, 0.10])
contract_type  = np.random.choice(['Month-to-Month','One Year','Two Year'], n,
                                   p=[0.55, 0.25, 0.20])
payment_method = np.random.choice(['Credit Card','Bank Transfer',
                                    'Electronic Check','Mailed Check'], n)
internet_svc   = np.random.choice(['Fiber Optic','DSL','No'], n, p=[0.44, 0.34, 0.22])
gender         = np.random.choice(['Male','Female'], n)
senior_citizen = np.random.choice([0, 1], n, p=[0.84, 0.16])

# Churn logic — realistic rules
churn_prob = np.zeros(n)
churn_prob += np.where(contract_type == 'Month-to-Month', 0.30, 0.0)
churn_prob += np.where(internet_svc == 'Fiber Optic', 0.15, 0.0)
churn_prob += np.where(support_calls > 5, 0.20, 0.0)
churn_prob += np.where(tenure < 12, 0.15, 0.0)
churn_prob += np.where(monthly_charge > 80, 0.10, 0.0)
churn_prob += np.where(num_products == 1, 0.10, 0.0)
churn_prob  = np.clip(churn_prob + np.random.uniform(-0.05, 0.05, n), 0, 1)
churn       = (np.random.rand(n) < churn_prob).astype(int)

df = pd.DataFrame({
    'CustomerID':      [f'CUST{str(i).zfill(4)}' for i in range(1, n+1)],
    'Gender':          gender,
    'Senior_Citizen':  senior_citizen,
    'Age_Group':       age_group,
    'Tenure_Months':   tenure,
    'Contract_Type':   contract_type,
    'Internet_Service':internet_svc,
    'Payment_Method':  payment_method,
    'Num_Products':    num_products,
    'Monthly_Charges': monthly_charge,
    'Total_Charges':   total_charges,
    'Support_Calls':   support_calls,
    'Churn':           churn
})

df['Churn_Label'] = df['Churn'].map({0: 'Retained', 1: 'Churned'})

# ──────────────────────────────────────────────
# STEP 2: EDA & Summary
# ──────────────────────────────────────────────

churn_rate = df['Churn'].mean() * 100
print("=" * 55)
print("  CUSTOMER CHURN ANALYSIS — DATA SUMMARY")
print("=" * 55)
print(f"  Total Customers  : {len(df):,}")
print(f"  Churned          : {df['Churn'].sum():,} ({churn_rate:.1f}%)")
print(f"  Retained         : {(df['Churn']==0).sum():,} ({100-churn_rate:.1f}%)")
print(f"  Avg Monthly Bill : ₹{df['Monthly_Charges'].mean():.2f}")
print(f"  Avg Tenure       : {df['Tenure_Months'].mean():.1f} months")
print(f"  Missing Values   : {df.isnull().sum().sum()}")
print("=" * 55)

# ──────────────────────────────────────────────
# STEP 3: Machine Learning — Churn Prediction
# ──────────────────────────────────────────────

le = LabelEncoder()
df_ml = df.copy()
for col in ['Gender','Contract_Type','Internet_Service','Payment_Method','Age_Group']:
    df_ml[col] = le.fit_transform(df_ml[col])

features = ['Gender','Senior_Citizen','Tenure_Months','Contract_Type',
            'Internet_Service','Payment_Method','Num_Products',
            'Monthly_Charges','Total_Charges','Support_Calls']

X = df_ml[features]
y = df_ml['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)
y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\n📊 MODEL PERFORMANCE:")
print(classification_report(y_test, y_pred, target_names=['Retained','Churned']))

# Feature importance
fi = pd.DataFrame({'Feature': features,
                   'Importance': model.feature_importances_}
                 ).sort_values('Importance', ascending=False)

# ROC
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc     = auc(fpr, tpr)

# ──────────────────────────────────────────────
# STEP 4: Visualizations Dashboard
# ──────────────────────────────────────────────

plt.style.use('seaborn-v0_8-whitegrid')
fig = plt.figure(figsize=(20, 15))
fig.patch.set_facecolor('#F8F9FA')
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

fig.suptitle('🔍 Customer Churn Analysis Dashboard',
             fontsize=22, fontweight='bold', y=0.98, color='#1a1a2e')

CHURN_COLOR    = '#C73E1D'
RETAINED_COLOR = '#2E86AB'

# ── Chart 1: Churn Distribution ──
ax1 = fig.add_subplot(gs[0, 0])
counts = df['Churn_Label'].value_counts()
wedges, texts, autotexts = ax1.pie(
    counts, labels=counts.index,
    autopct='%1.1f%%', colors=[RETAINED_COLOR, CHURN_COLOR],
    startangle=90, wedgeprops=dict(edgecolor='white', linewidth=2))
ax1.set_title('Overall Churn Rate', fontweight='bold', fontsize=13)

# ── Chart 2: Churn by Contract Type ──
ax2 = fig.add_subplot(gs[0, 1])
contract_churn = df.groupby('Contract_Type')['Churn'].mean() * 100
bars = ax2.bar(contract_churn.index, contract_churn.values,
               color=[CHURN_COLOR if v == contract_churn.max() else '#ADB5BD'
                      for v in contract_churn.values],
               edgecolor='white', linewidth=1.5)
ax2.set_title('Churn Rate by Contract Type', fontweight='bold', fontsize=13)
ax2.set_ylabel('Churn Rate (%)')
ax2.tick_params(axis='x', rotation=15)
for bar, val in zip(bars, contract_churn.values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.1f}%', ha='center', fontweight='bold', fontsize=10)

# ── Chart 3: Tenure Distribution by Churn ──
ax3 = fig.add_subplot(gs[0, 2])
for label, color in [('Retained', RETAINED_COLOR), ('Churned', CHURN_COLOR)]:
    data = df[df['Churn_Label'] == label]['Tenure_Months']
    ax3.hist(data, bins=20, alpha=0.6, color=color, label=label, edgecolor='white')
ax3.set_title('Tenure Distribution by Churn', fontweight='bold', fontsize=13)
ax3.set_xlabel('Tenure (Months)')
ax3.set_ylabel('Count')
ax3.legend()

# ── Chart 4: Monthly Charges vs Churn ──
ax4 = fig.add_subplot(gs[1, :2])
sns.boxplot(data=df, x='Contract_Type', y='Monthly_Charges', hue='Churn_Label',
            palette={'Retained': RETAINED_COLOR, 'Churned': CHURN_COLOR},
            ax=ax4, width=0.5)
ax4.set_title('Monthly Charges by Contract & Churn Status', fontweight='bold', fontsize=13)
ax4.set_ylabel('Monthly Charges (₹)')
ax4.tick_params(axis='x', rotation=10)

# ── Chart 5: Feature Importance ──
ax5 = fig.add_subplot(gs[1, 2])
colors_fi = ['#C73E1D' if i == 0 else '#2E86AB' if i == 1 else '#ADB5BD'
             for i in range(len(fi))]
ax5.barh(fi['Feature'], fi['Importance'], color=colors_fi, edgecolor='white')
ax5.set_title('Top Churn Predictors', fontweight='bold', fontsize=13)
ax5.set_xlabel('Feature Importance')
ax5.invert_yaxis()

# ── Chart 6: Support Calls vs Churn ──
ax6 = fig.add_subplot(gs[2, 0])
sc_churn = df.groupby('Support_Calls')['Churn'].mean() * 100
ax6.plot(sc_churn.index, sc_churn.values, marker='o',
         color=CHURN_COLOR, linewidth=2.5, markersize=6)
ax6.fill_between(sc_churn.index, sc_churn.values, alpha=0.15, color=CHURN_COLOR)
ax6.set_title('Churn Rate vs Support Calls', fontweight='bold', fontsize=13)
ax6.set_xlabel('Number of Support Calls')
ax6.set_ylabel('Churn Rate (%)')

# ── Chart 7: ROC Curve ──
ax7 = fig.add_subplot(gs[2, 1])
ax7.plot(fpr, tpr, color=CHURN_COLOR, linewidth=2.5,
         label=f'ROC Curve (AUC = {roc_auc:.2f})')
ax7.plot([0,1], [0,1], 'k--', linewidth=1.5, alpha=0.5, label='Random')
ax7.fill_between(fpr, tpr, alpha=0.1, color=CHURN_COLOR)
ax7.set_title('ROC Curve — Churn Model', fontweight='bold', fontsize=13)
ax7.set_xlabel('False Positive Rate')
ax7.set_ylabel('True Positive Rate')
ax7.legend()

# ── Chart 8: Confusion Matrix ──
ax8 = fig.add_subplot(gs[2, 2])
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Retained','Churned'],
            yticklabels=['Retained','Churned'], ax=ax8,
            linewidths=1, linecolor='white')
ax8.set_title('Confusion Matrix', fontweight='bold', fontsize=13)
ax8.set_ylabel('Actual')
ax8.set_xlabel('Predicted')

plt.savefig('churn_analysis.png',
            dpi=150, bbox_inches='tight', facecolor='#F8F9FA')
print("✅ Dashboard saved: churn_analysis.png")

# ──────────────────────────────────────────────
# STEP 5: Actionable Business Insights
# ──────────────────────────────────────────────

print(f"\n💡 KEY BUSINESS INSIGHTS:")
print(f"  • Overall Churn Rate     : {churn_rate:.1f}%")
print(f"  • Model AUC Score        : {roc_auc:.3f}")
print(f"  • Top Churn Factor       : {fi.iloc[0]['Feature']}")
print(f"  • Month-to-Month Churn   : {df[df['Contract_Type']=='Month-to-Month']['Churn'].mean()*100:.1f}%")
print(f"  • High-Risk (>5 calls)   : {df[df['Support_Calls']>5]['Churn'].mean()*100:.1f}% churn")
print(f"  • Early Tenure (<12 mo)  : {df[df['Tenure_Months']<12]['Churn'].mean()*100:.1f}% churn")

plt.show()
