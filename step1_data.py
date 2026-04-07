import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import os

os.makedirs('output', exist_ok=True)
random.seed(42)
np.random.seed(42)

members = [f"M{str(i).zfill(3)}" for i in range(1, 201)]
records = []
hour_weights = [1,2,4,3,2,2,3,5,5,4,3,2,2,3,4,3,2]
churn_members = set(random.sample(members, 60))

for member in members:
    is_churner = member in churn_members
    visit_freq = random.choice(["high", "mid", "low"])
    freq_map = {"high": 20, "mid": 10, "low": 4}
    pt_yn = random.choice(["Y", "N"])
    re_register = random.randint(0, 2) if is_churner else random.randint(1, 5)
    contract_end = datetime(2024, 6, 30) + timedelta(days=random.randint(-30, 60))

    for month in range(6):
        base_visits = freq_map[visit_freq]
        if is_churner and month >= 3:
            base_visits = max(1, base_visits // (month - 1))
        visits = base_visits + random.randint(-2, 2)
        for _ in range(max(visits, 0)):
            day = random.randint(1, 28)
            hour = random.choices(range(6, 23), weights=hour_weights)[0]
            entry = datetime(2024, month+1, day, hour, random.randint(0, 59))
            exit_ = entry + timedelta(minutes=random.randint(40, 120))
            records.append([member, entry, exit_, pt_yn, re_register, contract_end, int(is_churner)])

df = pd.DataFrame(records, columns=["member_id","entry_time","exit_time","pt_yn","re_register","contract_end","actual_churn"])
df['entry_time'] = pd.to_datetime(df['entry_time'])
df['exit_time'] = pd.to_datetime(df['exit_time'])

today = datetime(2024, 6, 28)

def visit_gap_trend(x):
    gaps = x.sort_values().diff().dt.days.dropna()
    if len(gaps) < 2:
        return 0.0
    return float(gaps.iloc[-3:].mean() - gaps.iloc[:3].mean())

rfm = df.groupby('member_id').agg(
    recency=('entry_time', lambda x: (today - x.max()).days),
    frequency=('entry_time', 'count'),
    avg_gap=('entry_time', lambda x: x.sort_values().diff().dt.days.mean()),
    gap_trend=('entry_time', visit_gap_trend),
    actual_churn=('actual_churn', 'max')
).reset_index()

meta = df.drop_duplicates('member_id')[['member_id','pt_yn','re_register','contract_end']]
rfm = rfm.merge(meta, on='member_id')
rfm['days_to_contract_end'] = (pd.to_datetime(rfm['contract_end']) - today).dt.days
rfm['pt_yn_num'] = (rfm['pt_yn'] == 'Y').astype(int)
rfm['churn'] = ((rfm['recency'] > 14) | (rfm['actual_churn'] == 1)).astype(int)

df.to_csv('output/entry_data.csv', index=False)
rfm.to_csv('output/rfm_data.csv', index=False)

print("✅ STEP 1 완료!")
print(f"총 출입 기록: {len(df):,}건")
print(f"총 회원 수: {df['member_id'].nunique()}명")
print(f"이탈 회원 수: {rfm['churn'].sum()}명 ({rfm['churn'].mean():.1%})")
print("📁 output 폴더에 파일 저장 완료!")
