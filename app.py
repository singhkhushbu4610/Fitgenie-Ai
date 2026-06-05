"""
FitGenie AI - Personalized Fitness Recommendation System
Main Streamlit Application
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from modules.preprocessing  import preprocess_user_input, compute_bmi, compute_activity_score
from modules.clustering      import FitnessClusterer
from modules.prediction      import CalorieBurnPredictor
from modules.recommendation  import WorkoutRecommendationEngine
from modules.feedback        import AdaptiveFeedbackSystem
from modules.dashboard       import ProgressDashboard
from modules.diet            import generate_diet_plan, DAYS

# ── PAGE CONFIG ──────────────────────────────────────────────────────────────────
st.set_page_config(page_title="FitGenie AI", page_icon="⚡", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
.main-header{background:linear-gradient(135deg,#1D9E75,#0F6E56);padding:1.2rem 2rem;
 border-radius:12px;color:white;margin-bottom:1.2rem}
.main-header h1{margin:0;font-size:1.9rem}
.main-header p{margin:.2rem 0 0;opacity:.85;font-size:.95rem}
.stButton>button{background:#1D9E75;color:white;border:none;border-radius:8px;font-weight:600;width:100%}
.stButton>button:hover{background:#0F6E56}
.meal-card{background:#f8fffe;border:1px solid #1D9E7530;border-radius:10px;padding:14px;margin-bottom:10px}
.meal-title{font-weight:700;color:#0F6E56;font-size:1rem;margin-bottom:4px}
.macro-row{display:flex;gap:16px;margin-top:6px;font-size:.82rem;color:#555}
.recipe-text{font-size:.82rem;color:#444;margin-top:6px;font-style:italic}
.day-header{background:#1D9E75;color:white;padding:8px 14px;border-radius:8px;
 font-weight:700;font-size:1rem;margin:14px 0 8px 0}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
  <h1>⚡ FitGenie AI</h1>
  <p>Personalized Fitness Recommendation System · Clustering + Machine Learning</p>
</div>
""", unsafe_allow_html=True)

# ── SESSION STATE ────────────────────────────────────────────────────────────────
for k in ["user_profile","cluster_result","workout_plan","diet_plan","calorie_predictions"]:
    if k not in st.session_state:
        st.session_state[k] = None

# ── SIDEBAR ──────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧭 Navigation")
    page = st.radio("", [
        "👤 User Profile",
        "🔬 Clustering Analysis",
        "🏋️ Workout Plan",
        "🥗 Diet Plan",
        "🔥 Calorie Prediction",
        "🔄 Adaptive Feedback",
        "📊 Progress Dashboard",
    ], label_visibility="collapsed")
    st.markdown("---")
    st.info("**FitGenie AI** — Enter your profile once to get a fully personalised "
            "workout plan, diet plan, and calorie predictions.")

# ════════════════════════════════════════════════════════════════════════════════
# PAGE 1 — USER PROFILE
# ════════════════════════════════════════════════════════════════════════════════
if page == "👤 User Profile":
    st.markdown("## Step 1 · Enter Your Profile")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🧍 Physical Attributes")
        age    = st.slider("Age", 16, 70, 28)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        height = st.slider("Height (cm)", 140, 210, 175)
        weight = st.slider("Weight (kg)", 40, 150, 75)
        bfat   = st.slider("Body Fat %", 5, 50, 22)
        bmi    = compute_bmi(weight, height)
        st.metric("BMI (auto-calculated)", f"{bmi:.1f}")

    with col2:
        st.subheader("🎯 Goals & Availability")
        goal    = st.selectbox("Fitness Goal", ["Fat Loss","Muscle Gain","Endurance","Strength"])
        level   = st.selectbox("Fitness Level", ["Beginner","Intermediate","Advanced"])
        avtime  = st.slider("Available Time (min/day)", 15, 120, 45)
        medical = st.selectbox("Medical Conditions",
                    ["None","Knee injury","Lower back pain","Hypertension","Diabetes"])

        st.subheader("📊 Daily Activity")
        steps   = st.slider("Steps per day", 1000, 20000, 7500, 500)
        sleep   = st.slider("Sleep hours", 4.0, 10.0, 7.0, 0.5)
        rhr     = st.slider("Resting Heart Rate (bpm)", 45, 100, 70)
        calburn = st.slider("Daily Calories Burned (est.)", 1500, 4000, 2200, 50)

    if st.button("✅ Save Profile & Generate Plans"):
        act = compute_activity_score(steps, sleep, rhr)
        st.session_state.user_profile = dict(
            age=age, gender=gender, height=height, weight=weight,
            bfat=bfat, bmi=bmi, goal=goal, level=level,
            avtime=avtime, medical=medical, steps=steps,
            sleep=sleep, rhr=rhr, calburn=calburn, activity_score=act,
        )
        # Pre-generate cluster + workout + diet so they're ready
        clusterer = FitnessClusterer()
        cr = clusterer.fit_and_assign(st.session_state.user_profile)
        st.session_state.cluster_result = cr

        engine = WorkoutRecommendationEngine()
        wp = engine.generate_plan(cr["cluster"], st.session_state.user_profile)
        st.session_state.workout_plan = wp

        dp = generate_diet_plan(st.session_state.user_profile)
        st.session_state.diet_plan = dp

        st.success("✅ Profile saved! All plans generated. Use the sidebar to navigate.")
        st.balloons()

    if st.session_state.user_profile:
        p = st.session_state.user_profile
        st.markdown("---")
        st.subheader("📋 Current Profile")
        c1,c2,c3,c4,c5 = st.columns(5)
        c1.metric("BMI",            f"{p['bmi']:.1f}")
        c2.metric("Goal",           p["goal"])
        c3.metric("Level",          p["level"])
        c4.metric("Activity Score", f"{p['activity_score']}/100")
        c5.metric("Avail. Time",    f"{p['avtime']} min/day")

# ════════════════════════════════════════════════════════════════════════════════
# PAGE 2 — CLUSTERING
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🔬 Clustering Analysis":
    st.markdown("## Module 1 · K-Means User Clustering")
    if not st.session_state.user_profile:
        st.warning("⚠️ Please complete your profile first."); st.stop()

    p  = st.session_state.user_profile
    cr = st.session_state.cluster_result

    col1, col2 = st.columns([1, 1.4])
    with col1:
        st.subheader("Your Feature Vector")
        feat_df = pd.DataFrame({
            "Feature": ["BMI","Body Fat %","Activity Score","Avail. Time","Resting HR"],
            "Value":   [round(p["bmi"],1), p["bfat"], p["activity_score"], p["avtime"], p["rhr"]],
        })
        st.dataframe(feat_df, use_container_width=True, hide_index=True)

        st.subheader("Cluster Assignment")
        cnames  = {0:"Fat Loss Focus",1:"Muscle Gain",2:"Endurance",3:"Strength"}
        cemoji  = {0:"🟠",1:"🔵",2:"🟢",3:"🟡"}
        cid     = cr["cluster"]
        st.markdown(f"### {cemoji[cid]} Cluster {cid+1}: **{cnames[cid]}**")
        st.progress(int(cr["confidence"]*100), text=f"Match confidence: {cr['confidence']*100:.0f}%")

        m1,m2 = st.columns(2)
        m1.metric("Silhouette Score", f"{cr['silhouette']:.3f}")
        m2.metric("Davies-Bouldin",   f"{cr['davies_bouldin']:.3f}")

    with col2:
        st.subheader("Cluster Map (2D PCA Projection)")
        clusterer = FitnessClusterer()
        fig = clusterer.plot_clusters(cr)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("All Cluster Profiles")
    st.dataframe(pd.DataFrame([
        {"Cluster":"A — Fat Loss",  "BMI Range":"25-35","Activity":"Low-Medium","Goal":"Fat Loss",  "Intensity":"Moderate"},
        {"Cluster":"B — Muscle Gain","BMI Range":"20-27","Activity":"Med-High", "Goal":"Muscle Gain","Intensity":"High"},
        {"Cluster":"C — Endurance", "BMI Range":"18-24","Activity":"High",      "Goal":"Endurance", "Intensity":"High"},
        {"Cluster":"D — Strength",  "BMI Range":"22-30","Activity":"Medium",    "Goal":"Strength",  "Intensity":"Very High"},
    ]), use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════════════════════════════════
# PAGE 3 — WORKOUT PLAN (DYNAMIC)
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🏋️ Workout Plan":
    st.markdown("## Module 2 · Personalised Workout Plan")
    if not st.session_state.workout_plan:
        st.warning("⚠️ Please complete your profile first."); st.stop()

    plan = st.session_state.workout_plan
    p    = st.session_state.user_profile

    st.subheader(f"📅 {plan['title']}")

    # Profile summary banner so user can see what drove the plan
    st.info(
        f"**Plan generated for:** Age {p['age']} · Weight {p['weight']}kg · BMI {p['bmi']:.1f} · "
        f"{p['level']} level · Goal: {p['goal']} · {p['avtime']} min/day · Medical: {p['medical']}"
    )

    col1, col2 = st.columns([1.6, 1])
    with col1:
        # Build display df (drop internal keys)
        rows = []
        for row in plan["schedule"]:
            rows.append({k: v for k, v in row.items() if not k.startswith("_")})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with col2:
        st.subheader("Volume Distribution")
        cats = ["Cardio","Strength","Flexibility","Intensity","Recovery"]
        fig  = go.Figure(go.Scatterpolar(
            r=plan["radar_scores"], theta=cats, fill="toself",
            line_color=plan["color"], fillcolor="rgba(24,95,164,0.3)", name=plan["title"]
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True,range=[0,100])),
            showlegend=False, height=320, margin=dict(l=40,r=40,t=20,b=20)
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("📌 Plan Notes")
    for note in plan["notes"]:
        if note: st.info(f"💡 {note}")

    # Regenerate button
    st.markdown("---")
    st.caption("Changed your profile? Regenerate the plan:")
    if st.button("🔄 Regenerate Workout Plan from Current Profile"):
        engine = WorkoutRecommendationEngine()
        wp = engine.generate_plan(
            st.session_state.cluster_result["cluster"],
            st.session_state.user_profile
        )
        st.session_state.workout_plan = wp
        st.success("✅ Workout plan regenerated!"); st.rerun()

# ════════════════════════════════════════════════════════════════════════════════
# PAGE 4 — DIET PLAN (NEW)
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🥗 Diet Plan":
    st.markdown("## Module — 7-Day Personalised Diet Plan")
    if not st.session_state.user_profile:
        st.warning("⚠️ Please complete your profile first."); st.stop()

    p  = st.session_state.user_profile
    dp = st.session_state.diet_plan
    if dp is None:
        dp = generate_diet_plan(p)
        st.session_state.diet_plan = dp

    # Header metrics
    st.info(
        f"**Diet customised for:** {p['goal']} · {p['gender']} · Age {p['age']} · "
        f"Weight {p['weight']}kg · Level {p['level']} · Medical: {p['medical']}"
    )
    m1,m2,m3,m4 = st.columns(4)
    m1.metric("Daily Calorie Target", f"{dp['target_calories']} kcal")
    m2.metric("Protein Target",       f"{dp['protein_target']}g / day")
    m3.metric("Water Intake",         f"{dp['water_target']} L / day")
    m4.metric("Meal Frequency",       "3 meals / day")

    if dp["medical_note"]:
        st.warning(dp["medical_note"])

    # Day selector
    selected_day = st.selectbox("📅 Select Day", DAYS)
    day_data = dp["days"][selected_day]

    st.markdown(f'<div class="day-header">📆 {selected_day} — Target: {day_data["target_calories"]} kcal | Planned: {day_data["actual_calories"]} kcal</div>', unsafe_allow_html=True)

    meal_icons = {"breakfast":"🌅","lunch":"☀️","dinner":"🌙"}
    meal_labels= {"breakfast":"Breakfast","lunch":"Lunch","dinner":"Dinner"}
    meal_cols  = st.columns(3)

    for idx, meal_type in enumerate(["breakfast","lunch","dinner"]):
        meal = day_data["meals"][meal_type]
        with meal_cols[idx]:
            st.markdown(f"""
            <div class="meal-card">
              <div class="meal-title">{meal_icons[meal_type]} {meal_labels[meal_type]}</div>
              <div style="font-size:.95rem;color:#222;margin-top:4px"><b>{meal["name"]}</b></div>
              <div class="macro-row">
                <span>🔥 <b>{meal["cals"]}</b> kcal</span>
                <span>💪 P: <b>{meal["protein"]}g</b></span>
                <span>🍞 C: <b>{meal["carbs"]}g</b></span>
                <span>🫒 F: <b>{meal["fat"]}g</b></span>
              </div>
              <div class="recipe-text">📋 <b>How to make:</b> {meal["recipe"]}</div>
            </div>
            """, unsafe_allow_html=True)

    # Full week overview table
    st.markdown("---")
    st.subheader("📊 Full Week Overview")
    week_rows = []
    for day in DAYS:
        dd = dp["days"][day]
        bf = dd["meals"]["breakfast"]
        ln = dd["meals"]["lunch"]
        dn = dd["meals"]["dinner"]
        week_rows.append({
            "Day":       day,
            "Breakfast": bf["name"],
            "Lunch":     ln["name"],
            "Dinner":    dn["name"],
            "Total kcal":dd["actual_calories"],
            "Protein (g)": bf["protein"]+ln["protein"]+dn["protein"],
            "Carbs (g)":   bf["carbs"]+ln["carbs"]+dn["carbs"],
            "Fat (g)":     bf["fat"]+ln["fat"]+dn["fat"],
        })
    week_df = pd.DataFrame(week_rows)
    st.dataframe(week_df, use_container_width=True, hide_index=True)

    # Calorie chart
    st.subheader("📈 Daily Calorie Distribution")
    fig_cal = go.Figure()
    for meal_type, color in [("breakfast","#1D9E75"),("lunch","#185FA5"),("dinner","#D85A30")]:
        cals = [dp["days"][d]["meals"][meal_type]["cals"] for d in DAYS]
        fig_cal.add_trace(go.Bar(name=meal_type.capitalize(), x=DAYS, y=cals,
                                 marker_color=color))
    fig_cal.update_layout(barmode="stack", height=320,
                          yaxis_title="Calories (kcal)",
                          legend=dict(orientation="h",y=-0.2),
                          margin=dict(l=20,r=20,t=10,b=60))
    st.plotly_chart(fig_cal, use_container_width=True)

    # Macro pie for selected day
    st.subheader(f"🥧 Macronutrient Split — {selected_day}")
    total_p = sum(day_data["meals"][m]["protein"] for m in ["breakfast","lunch","dinner"])
    total_c = sum(day_data["meals"][m]["carbs"]   for m in ["breakfast","lunch","dinner"])
    total_f = sum(day_data["meals"][m]["fat"]     for m in ["breakfast","lunch","dinner"])
    fig_pie = go.Figure(go.Pie(
        labels=["Protein","Carbohydrates","Fat"],
        values=[total_p*4, total_c*4, total_f*9],
        marker_colors=["#1D9E75","#185FA5","#D85A30"],
        hole=0.4,
    ))
    fig_pie.update_layout(height=300, margin=dict(l=20,r=20,t=10,b=10))
    st.plotly_chart(fig_pie, use_container_width=True)

    # Diet tips
    st.subheader("💡 Nutrition Tips")
    tips = {
        "Fat Loss":   ["Eat protein at every meal to preserve muscle mass.",
                       "Drink 500ml water before each meal to reduce appetite.",
                       "Don't skip breakfast — it regulates hunger hormones all day.",
                       "Avoid liquid calories: cold drinks, packaged juices, alcohol."],
        "Muscle Gain":["Eat every 3-4 hours to keep muscles fueled for growth.",
                       "Post-workout meal within 45 min: protein + fast carbs.",
                       "Whole milk, eggs, paneer, and dal are your best local protein sources.",
                       "Don't fear carbs — they spare protein for muscle building."],
        "Endurance":  ["Carbs are your fuel — don't restrict them on training days.",
                       "Carry a banana or energy bar for runs over 45 min.",
                       "Rehydrate with electrolytes (coconut water / ORS) after long runs.",
                       "Iron-rich foods (spinach, dal, jaggery) support oxygen transport."],
        "Strength":   ["Eat a large protein + carb meal 1-2 hrs before heavy lifting.",
                       "Creatine loading: 3-5g with post-workout carbs daily.",
                       "Zinc & magnesium (ZMA) from pumpkin seeds, nuts support testosterone.",
                       "Don't undereat — strength requires caloric support."],
    }
    goal_tips = tips.get(p["goal"], tips["Fat Loss"])
    for tip in goal_tips:
        st.success(f"✅ {tip}")

    if st.button("🔄 Regenerate Diet Plan from Current Profile"):
        dp = generate_diet_plan(st.session_state.user_profile)
        st.session_state.diet_plan = dp
        st.success("✅ Diet plan regenerated!"); st.rerun()

# ════════════════════════════════════════════════════════════════════════════════
# PAGE 5 — CALORIE PREDICTION
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🔥 Calorie Prediction":
    st.markdown("## Module 3 · ML Calorie Burn Prediction")
    if not st.session_state.user_profile:
        st.warning("⚠️ Please complete your profile first."); st.stop()

    p = st.session_state.user_profile
    predictor = CalorieBurnPredictor()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🎛️ Exercise Parameters")
        ex_type   = st.selectbox("Exercise Type",
            ["HIIT","Cardio (steady state)","Strength Training","Yoga / Mobility","Cycling","Swimming"])
        duration  = st.slider("Duration (minutes)", 10, 90, 45)
        avg_hr    = st.slider("Average Heart Rate (bpm)", 60, 185, 140)
        intensity = st.slider("Perceived Intensity (1-10)", 1, 10, 7)

        preds = predictor.predict(weight=p["weight"], ex_type=ex_type,
                                  duration=duration, avg_hr=avg_hr, intensity=intensity)
        m1,m2,m3 = st.columns(3)
        m1.metric("Linear Regression", f"{preds['lr']} kcal")
        m2.metric("Random Forest",     f"{preds['rf']} kcal")
        m3.metric("XGBoost",           f"{preds['xgb']} kcal")
        st.metric("🎯 Ensemble Average", f"{preds['avg']} kcal", delta=f"+{preds['avg']-preds['lr']} vs LR")

    with col2:
        st.subheader("📊 Model Comparison")
        fig = go.Figure(go.Bar(
            x=["Linear\nRegression","Random\nForest","XGBoost","Ensemble"],
            y=[preds["lr"],preds["rf"],preds["xgb"],preds["avg"]],
            marker_color=["#185FA5","#1D9E75","#BA7517","#D85A30"],
            text=[f"{v} kcal" for v in [preds["lr"],preds["rf"],preds["xgb"],preds["avg"]]],
            textposition="outside",
        ))
        fig.update_layout(height=300, showlegend=False, yaxis_title="Calories",
                          margin=dict(l=20,r=20,t=20,b=20))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(predictor.get_metrics_df(), use_container_width=True, hide_index=True)

    if st.session_state.workout_plan:
        st.subheader("📅 Weekly Calorie Burn Forecast (from Your Plan)")
        plan = st.session_state.workout_plan
        days_list  = [row["Day"] for row in plan["schedule"]]
        day_cals   = []
        for row in plan["schedule"]:
            dur_str = str(row.get("Duration","0")).replace(" min","").strip()
            dur = int(dur_str) if dur_str.isdigit() else 0
            pp  = predictor.predict(weight=p["weight"], ex_type=row.get("Type","Cardio (steady state)"),
                                    duration=dur, avg_hr=130+row.get("_intensity",5)*4,
                                    intensity=row.get("_intensity",5))
            day_cals.append(pp["avg"])
        fig2 = px.bar(x=days_list, y=day_cals, color=day_cals,
                      color_continuous_scale="Teal", labels={"x":"Day","y":"kcal"},
                      text=[f"{v} kcal" for v in day_cals])
        fig2.update_layout(height=280, coloraxis_showscale=False, margin=dict(l=20,r=20,t=10,b=20))
        st.plotly_chart(fig2, use_container_width=True)
        st.metric("Total Weekly Burn", f"{sum(day_cals):,} kcal")

# ════════════════════════════════════════════════════════════════════════════════
# PAGE 6 — ADAPTIVE FEEDBACK
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🔄 Adaptive Feedback":
    st.markdown("## Module 4 · Adaptive Feedback System")
    if not st.session_state.workout_plan:
        st.warning("⚠️ Please complete your profile first."); st.stop()

    feedback_sys = AdaptiveFeedbackSystem()
    col1, col2   = st.columns(2)
    with col1:
        st.subheader("📝 Log This Week")
        completed  = st.slider("Workouts completed (of 7)", 0, 7, 5)
        difficulty = st.select_slider("Difficulty", ["Too Easy","Easy","Just Right","Challenging","Too Hard"], value="Just Right")
        weight_chg = st.slider("Weight change this week (kg)", -3.0, 3.0, -0.3, 0.1)
        energy     = st.slider("Average energy level (1-10)", 1, 10, 7)
        soreness   = st.slider("Muscle soreness (1-10)", 1, 10, 4)

        if st.button("🔄 Adapt Plan for Next Week"):
            adapted = feedback_sys.adapt(st.session_state.workout_plan,
                {"completed":completed,"difficulty":difficulty,
                 "weight_change":weight_chg,"energy":energy,"soreness":soreness})
            st.session_state.workout_plan = adapted
            st.success("✅ Plan adapted for next week!"); st.rerun()

    with col2:
        st.subheader("📊 Performance Score")
        result = feedback_sys.analyze({"completed":completed,"difficulty":difficulty,
                                       "weight_change":weight_chg,"energy":energy,"soreness":soreness})
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta", value=result["performance_score"],
            delta={"reference":70},
            gauge={"axis":{"range":[0,100]},"bar":{"color":"#1D9E75"},
                   "steps":[{"range":[0,40],"color":"#FAECE7"},
                             {"range":[40,70],"color":"#FAEEDA"},
                             {"range":[70,100],"color":"#E1F5EE"}],
                   "threshold":{"line":{"color":"#0F6E56","width":3},"value":80}},
            title={"text":"Weekly Performance Score"},
        ))
        fig.update_layout(height=280, margin=dict(l=20,r=20,t=40,b=20))
        st.plotly_chart(fig, use_container_width=True)
        for tip in result["tips"]:
            st.info(f"💡 {tip}")

# ════════════════════════════════════════════════════════════════════════════════
# PAGE 7 — DASHBOARD
# ════════════════════════════════════════════════════════════════════════════════
elif page == "📊 Progress Dashboard":
    st.markdown("## Module 5 · Fitness Progress Dashboard")
    if not st.session_state.user_profile:
        st.warning("⚠️ Please complete your profile first."); st.stop()

    p = st.session_state.user_profile
    dashboard = ProgressDashboard(p)

    k1,k2,k3,k4,k5 = st.columns(5)
    k1.metric("Current BMI",    f"{p['bmi']:.1f}", delta="-0.4")
    k2.metric("Weight (kg)",    f"{p['weight']}",  delta="-1.2 kg")
    k3.metric("Weekly Score",   "84/100",           delta="+6")
    k4.metric("Calories/Week",  "2,840 kcal",       delta="+120")
    k5.metric("Active Streak",  "12 days",          delta="+3")

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📉 Weight Trend (8 Weeks)")
        st.plotly_chart(dashboard.plot_weight_trend(), use_container_width=True)
    with col2:
        st.subheader("🎯 Fitness Radar — Current vs Target")
        st.plotly_chart(dashboard.plot_radar(), use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("📊 Category Progress")
        st.plotly_chart(dashboard.plot_progress_bars(), use_container_width=True)
    with col4:
        st.subheader("🏃 Recent Activity Log")
        st.dataframe(pd.DataFrame(dashboard.get_activity_log()), use_container_width=True, hide_index=True)

    st.subheader("📅 BMI Trend Over Time")
    st.plotly_chart(dashboard.plot_bmi_trend(), use_container_width=True)
    st.info("🤖 AI Insight: Your recovery is on point. Sleep score improved 18% this month. "
            "Keep consistent to unlock the next intensity level next week!")
