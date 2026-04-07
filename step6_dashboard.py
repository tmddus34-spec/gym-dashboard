import os
import streamlit as st
import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
import smtplib
from email.mime.text import MIMEText

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False

@st.cache_data
def generate_data():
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

    features = ['recency','frequency','avg_gap','gap_trend','pt_yn_num','re_register','days_to_contract_end']
    X = rfm[features].fillna(0)
    y = rfm['churn']
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    rfm['churn_prob'] = model.predict_proba(X)[:, 1]
    rfm['risk'] = pd.cut(rfm['churn_prob'], bins=[0, 0.3, 0.6, 1.0], labels=['Low','Mid','High'])

    strategy_map = {
        'High': {'action': '쿠폰 발송 + 트레이너 1:1 연락', 'cost': 5000, 'retention_rate': 0.35},
        'Mid':  {'action': '앱 푸시 알림 + 이벤트 안내',    'cost': 500,  'retention_rate': 0.20},
        'Low':  {'action': '월 1회 만족도 조사',             'cost': 100,  'retention_rate': 0.05},
    }
    monthly_fee = 60000
    results = []
    for grade, info in strategy_map.items():
        n = len(rfm[rfm['risk'] == grade])
        cost = n * info['cost']
        saved = int(n * info['retention_rate'])
        revenue = saved * monthly_fee
        roi = ((revenue - cost) / cost * 100) if cost > 0 else 0
        results.append({'등급': grade, '회원수': n, '대응전략': info['action'],
                        '개입비용': f"{cost:,}원", '유지예상': f"{saved}명",
                        '기대수익': f"{revenue:,}원", 'ROI': f"{roi:.0f}%"})
    strat = pd.DataFrame(results)
    return df, rfm, strat

df, rfm, strat = generate_data()

# 세션 상태 초기화 (입퇴실 기록)
if 'checkin_log' not in st.session_state:
    st.session_state.checkin_log = []
if 'current_members' not in st.session_state:
    st.session_state.current_members = set()

def send_email(receiver, subject, body, sender_email, sender_password):
    try:
        msg = MIMEText(body, 'plain', 'utf-8')
        msg['Subject'] = subject
        msg['From'] = sender_email
        msg['To'] = receiver
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
            smtp.login(sender_email, sender_password)
            smtp.sendmail(sender_email, receiver, msg.as_string())
        return True
    except Exception as e:
        return False

# 페이지 설정
st.set_page_config(page_title="헬스장 운영 대시보드", page_icon="🏋️", layout="wide")
st.title("🏋️ Gym Management Dashboard")

# 상단 요약
st.markdown("---")
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("👥 Total Members",  f"{len(rfm)}")
col2.metric("🚨 High Risk",      f"{len(rfm[rfm['risk']=='High'])}")
col3.metric("⚠️ Mid Risk",       f"{len(rfm[rfm['risk']=='Mid'])}")
col4.metric("✅ Low Risk",       f"{len(rfm[rfm['risk']=='Low'])}")
col5.metric("🏃 현재 이용중",    f"{len(st.session_state.current_members)}명")
st.markdown("---")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 혼잡도", "🚨 이탈 위험", "💰 운영 전략", "🚪 입퇴실 관리", "📧 알람 설정"])

# ── 탭1: 혼잡도 ──
with tab1:
    st.subheader("Hourly Average Visitors")
    df['hour'] = df['entry_time'].dt.hour
    hourly = df.groupby('hour')['member_id'].count().reset_index()
    hourly.columns = ['hour', 'count']
    days = df['entry_time'].dt.date.nunique()
    hourly['avg'] = (hourly['count'] / days).round(1)

    def congestion(x):
        if x >= hourly['avg'].quantile(0.7): return 'High'
        elif x >= hourly['avg'].quantile(0.3): return 'Mid'
        else: return 'Low'
    hourly['level'] = hourly['avg'].apply(congestion)

    colors = ['#FF4B4B' if c == 'High' else '#FFA500' if c == 'Mid' else '#4CAF50' for c in hourly['level']]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(hourly['hour'], hourly['avg'], color=colors)
    ax.set_title('Hourly Average Visitors', fontsize=13, fontweight='bold')
    ax.set_xlabel('Hour')
    ax.set_ylabel('Avg Visitors')
    ax.set_xticks(hourly['hour'])
    ax.set_xticklabels([f'{h}:00' for h in hourly['hour']])
    st.pyplot(fig)

    best  = hourly[hourly['level'] == 'Low']['hour'].tolist()
    worst = hourly[hourly['level'] == 'High']['hour'].tolist()
    st.success(f"✅ 추천 방문 시간: {[str(h)+':00' for h in best]}")
    st.error(f"🔴 혼잡 시간대 (피하세요): {[str(h)+':00' for h in worst]}")

# ── 탭2: 이탈 위험 ──
with tab2:
    st.subheader("이탈 위험 회원 목록")
    grade = st.selectbox("위험 등급 선택", ['All', 'High', 'Mid', 'Low'])
    filtered = rfm if grade == 'All' else rfm[rfm['risk'] == grade]
    show = filtered[['member_id','recency','frequency','avg_gap','churn_prob','risk']].copy()
    show.columns = ['회원ID','마지막방문(일전)','총방문수','평균방문간격','이탈확률','위험등급']
    show['이탈확률'] = show['Churn Prob' if '이탈확률' not in show.columns else '이탈확률'].apply(lambda x: f"{x:.1%}") if False else show['이탈확률'].apply(lambda x: f"{float(x):.1%}" if not isinstance(x, str) else x)
    st.dataframe(show.sort_values('이탈확률', ascending=False), use_container_width=True)
    st.info(f"총 {len(filtered)}명 표시 중")

# ── 탭3: 운영 전략 ──
with tab3:
    st.subheader("등급별 운영 전략 및 비용편익")
    st.dataframe(strat, use_container_width=True)

    st.markdown("---")
    st.subheader("📈 비용 vs 기대수익")
    strategy_map = {
        'High': {'cost': 5000, 'retention_rate': 0.35},
        'Mid':  {'cost': 500,  'retention_rate': 0.20},
        'Low':  {'cost': 100,  'retention_rate': 0.05},
    }
    monthly_fee = 60000
    grades = ['High', 'Mid', 'Low']
    costs    = [len(rfm[rfm['risk']==g]) * strategy_map[g]['cost'] for g in grades]
    revenues = [int(len(rfm[rfm['risk']==g]) * strategy_map[g]['retention_rate']) * monthly_fee for g in grades]

    x = range(len(grades))
    width = 0.35
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    b1 = ax2.bar([i - width/2 for i in x], costs,    width, label='Cost',    color='#FF6B6B')
    b2 = ax2.bar([i + width/2 for i in x], revenues, width, label='Revenue', color='#4CAF50')
    for bar in b1:
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+200,
                f'{int(bar.get_height()):,}', ha='center', va='bottom', fontsize=9)
    for bar in b2:
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+200,
                f'{int(bar.get_height()):,}', ha='center', va='bottom', fontsize=9)
    ax2.set_title('Cost vs Expected Revenue by Risk Level', fontsize=13, fontweight='bold')
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(['High Risk', 'Mid Risk', 'Low Risk'])
    ax2.set_ylabel('Amount (KRW)')
    ax2.legend()
    plt.tight_layout()
    st.pyplot(fig2)

# ── 탭4: 입퇴실 관리 ──
with tab4:
    st.subheader("🚪 수동 입퇴실 관리")

    col_in, col_out = st.columns(2)

    with col_in:
        st.markdown("### ✅ 입실 처리")
        checkin_id = st.selectbox("입실 회원 선택", rfm['member_id'].tolist(), key='checkin')
        if st.button("🟢 입실 처리", use_container_width=True):
            if checkin_id in st.session_state.current_members:
                st.warning(f"{checkin_id} 이미 입실 중이에요!")
            else:
                st.session_state.current_members.add(checkin_id)
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                st.session_state.checkin_log.append({
                    '회원ID': checkin_id,
                    '구분': '✅ 입실',
                    '시간': now
                })
                st.success(f"✅ {checkin_id} 입실 처리 완료! ({now})")

    with col_out:
        st.markdown("### 🚪 퇴실 처리")
        if st.session_state.current_members:
            checkout_id = st.selectbox("퇴실 회원 선택", list(st.session_state.current_members), key='checkout')
            if st.button("🔴 퇴실 처리", use_container_width=True):
                st.session_state.current_members.discard(checkout_id)
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                st.session_state.checkin_log.append({
                    '회원ID': checkout_id,
                    '구분': '🚪 퇴실',
                    '시간': now
                })
                st.success(f"🚪 {checkout_id} 퇴실 처리 완료! ({now})")
        else:
            st.info("현재 입실 중인 회원이 없어요!")

    st.markdown("---")
    st.subheader("📋 현재 입실 중인 회원")
    if st.session_state.current_members:
        current_df = rfm[rfm['member_id'].isin(st.session_state.current_members)][['member_id','risk','churn_prob']]
        current_df.columns = ['회원ID','위험등급','이탈확률']
        current_df['이탈확률'] = current_df['이탈확률'].apply(lambda x: f"{x:.1%}")
        st.dataframe(current_df, use_container_width=True)
    else:
        st.info("현재 입실 중인 회원이 없어요!")

    st.markdown("---")
    st.subheader("📝 입퇴실 로그")
    if st.session_state.checkin_log:
        log_df = pd.DataFrame(st.session_state.checkin_log)
        st.dataframe(log_df, use_container_width=True)
    else:
        st.info("입퇴실 기록이 없어요!")

# ── 탭5: 알람 설정 ──
with tab5:
    st.subheader("📧 이탈 위험 회원 이메일 알람")

    st.info("💡 Gmail 사용 시 앱 비밀번호가 필요해요! 아래 방법 참고하세요")
    with st.expander("📌 Gmail 앱 비밀번호 설정 방법"):
        st.markdown("""
        1. Google 계정 → 보안 → 2단계 인증 활성화
        2. 보안 → 앱 비밀번호 → 앱 선택: 메일 → 기기: Windows
        3. 생성된 16자리 비밀번호 복사해서 아래에 입력
        """)

    st.markdown("---")
    sender_email    = st.text_input("📤 발신 Gmail 주소")
    sender_password = st.text_input("🔑 Gmail 앱 비밀번호 (16자리)", type="password")
    receiver_email  = st.text_input("📥 수신 이메일 주소")

    high_risk = rfm[rfm['risk'] == 'High']
    st.markdown(f"**현재 High 위험 회원: {len(high_risk)}명**")

    if st.button("📨 High 위험 회원 알람 발송", use_container_width=True):
        if not sender_email or not sender_password or not receiver_email:
            st.error("이메일 정보를 모두 입력해주세요!")
        else:
            member_list = "\n".join([
                f"- {row['member_id']} | 마지막 방문: {row['recency']}일 전 | 이탈확률: {row['churn_prob']:.1%}"
                for _, row in high_risk.iterrows()
            ])
            body = f"""
[헬스장 이탈 위험 알람]

High 위험 회원 {len(high_risk)}명이 감지되었습니다.

{member_list}

즉시 대응 전략:
- 쿠폰 발송
- 트레이너 1:1 연락
- PT 체험 제안
            """
            result = send_email(receiver_email, f"🚨 이탈 위험 회원 {len(high_risk)}명 감지!", body, sender_email, sender_password)
            if result:
                st.success(f"✅ {receiver_email} 로 알람 발송 완료!")
            else:
                st.error("❌ 발송 실패! 이메일/앱 비밀번호 확인해주세요")
