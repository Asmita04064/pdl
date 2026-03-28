import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_curve, auc

from bootstrap import bootstrap_eval, compute_ci
from models import get_model, get_all_models
from utils import load_data, preprocess

st.set_page_config(page_title="Medical ML Evaluation", layout="wide", page_icon="🫀")

# Sidebar Configuration
st.sidebar.title("Diagnostics & Controls")

dataset_path = "data/heart_disease_uci.csv"

@st.cache_data
def load_and_prep_data():
    df = load_data(dataset_path)
    X, y, feature_names = preprocess(df)
    return df, X, y, feature_names

df, X, y, feature_names = load_and_prep_data()

st.sidebar.subheader("Model Settings")
model_mode = st.sidebar.radio("Evaluation Mode", ["Single Model", "Compare All Models"])
if model_mode == "Single Model":
    model_name = st.sidebar.selectbox("Choose Model", ["Logistic Regression", "Decision Tree", "Random Forest"])
else:
    model_name = "All Models"

n_iterations = st.sidebar.slider("Bootstrap Iterations", 50, 500, 100, step=50)

st.sidebar.subheader("Cross-Validation")
compare_cv = st.sidebar.checkbox("Compare with Cross Validation (5-Fold)")

# Dashboard Header
st.title("Medical Model Evaluation using Bootstrapping & CIs")
st.markdown("""
Welcome to the **ML Evaluation Dashboard**. This tool systematically evaluates medical models 
to ensure robust statistical reliability through Out-of-Bag (OOB) Bootstrapping sampling methods.
""")

with st.expander("Dataset Preview (Heart Disease UCI)"):
    st.dataframe(df.head(10))
    st.write(f"**Dataset Shape:** {df.shape[0]} rows, {df.shape[1]} columns")

if st.sidebar.button("Run Evaluation", type="primary"):
    
    # =========================================================================
    # SINGLE MODEL MODE
    # =========================================================================
    if model_mode == "Single Model":
        st.header(f"Results for {model_name}")
        model = get_model(model_name)
        
        with st.spinner(f"Computing {n_iterations} Bootstrap Iterations with {model_name}..."):
            metrics = bootstrap_eval(model, X, y, n_iterations)
            
        df_metrics = pd.DataFrame(metrics).dropna(axis=1, how='all')
        
        # 1. METRICS SUMMARY TABLE
        st.subheader("Statistical Metrics Summary")
        summary = []
        for col in df_metrics.columns:
            mean_val = np.mean(df_metrics[col])
            std_val = np.std(df_metrics[col])
            ci_l, ci_h = compute_ci(df_metrics[col])
            summary.append([col.capitalize(), mean_val, std_val, ci_l, ci_h])
            
        df_summary = pd.DataFrame(summary, columns=["Metric", "Mean", "Std Dev", "95% CI Lower", "95% CI Upper"])
        
        # Display large metric cards for key results
        cols = st.columns(len(df_metrics.columns))
        for idx, col_name in enumerate(df_metrics.columns):
            mean_v = df_summary.loc[idx, "Mean"]
            std_v = df_summary.loc[idx, "Std Dev"]
            cols[idx].metric(label=f"Avg {col_name.capitalize()}", value=f"{mean_v:.3f}", delta=f"± {std_v:.3f} std", delta_color="off")
        
        # Styled DataFrame table
        st.dataframe(
            df_summary.style.format({
                "Mean": "{:.4f}", 
                "Std Dev": "{:.4f}", 
                "95% CI Lower": "{:.4f}", 
                "95% CI Upper": "{:.4f}"
            }), 
            use_container_width=True
        )
        
        # Download Results
        csv = df_summary.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Results as CSV",
            data=csv,
            file_name=f"{model_name.replace(' ', '_')}_bootstrap_results.csv",
            mime="text/csv"
        )
        
        st.markdown("---")
        
        # 2. VISUALIZATIONS
        st.subheader("Distributions & Convergence")
        col1, col2 = st.columns(2)
        
        with col1:
            # Distribution Histogram
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.histplot(df_metrics['accuracy'], bins=max(10, n_iterations//10), kde=True, color="mediumseagreen", ax=ax)
            ax.set_title("Bootstrap Accuracy Distribution")
            ax.set_xlabel("Accuracy")
            st.pyplot(fig)
            
        with col2:
            # Convergence Plot
            fig2, ax2 = plt.subplots(figsize=(8, 5))
            running_mean = [np.mean(df_metrics['accuracy'][:i+1]) for i in range(len(df_metrics))]
            sns.lineplot(x=range(1, len(running_mean)+1), y=running_mean, color="tomato", lw=2, ax=ax2)
            ax2.set_title("Convergence of Mean Accuracy over Iterations")
            ax2.set_xlabel("Bootstrap Iterations")
            ax2.set_ylabel("Mean Accuracy")
            st.pyplot(fig2)
            
        st.markdown("---")
        
        col3, col4 = st.columns(2)
        
        # 3. BONUS: ROC CURVE
        with col3:
            st.subheader("ROC Curve (Global Model)")
            model.fit(X, y) # Simplistic global model for ROC visualization
            
            # Predict probabilities if model supports it
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X)[:, 1]
                fpr, tpr, _ = roc_curve(y, probs)
                roc_auc = auc(fpr, tpr)
                
                fig_roc, ax_roc = plt.subplots(figsize=(6, 4))
                ax_roc.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.3f}')
                ax_roc.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
                ax_roc.set_xlabel('False Positive Rate')
                ax_roc.set_ylabel('True Positive Rate')
                ax_roc.set_title('ROC Curve (Full Dataset)')
                ax_roc.legend(loc="lower right")
                st.pyplot(fig_roc)
            else:
                st.info("ROC Curve not available for this model type without probabilities.")
        
        # 4. BONUS: FEATURE IMPORTANCE
        with col4:
            if model_name in ["Decision Tree", "Random Forest"]:
                st.subheader("Feature Importances")
                importances = model.feature_importances_
                feat_df = pd.DataFrame({"Feature": feature_names, "Importance": importances}).sort_values(by="Importance", ascending=False)
                
                fig_feat, ax_feat = plt.subplots(figsize=(6, 4))
                sns.barplot(data=feat_df.head(10), x="Importance", y="Feature", palette="viridis", ax=ax_feat)
                ax_feat.set_title("Top 10 Important Features")
                st.pyplot(fig_feat)
            else:
                # Provide coefficients for Logistic Regression
                st.subheader("Feature Coefficients")
                if hasattr(model, "coef_"):
                    coefs = model.coef_[0]
                    # Take absolute to measure impact
                    feat_df = pd.DataFrame({"Feature": feature_names, "Coefficient": coefs})
                    feat_df['Abs_Val'] = feat_df['Coefficient'].abs()
                    feat_df = feat_df.sort_values(by="Abs_Val", ascending=False).drop('Abs_Val', axis=1)
                    
                    fig_feat, ax_feat = plt.subplots(figsize=(6, 4))
                    sns.barplot(data=feat_df.head(10), x="Coefficient", y="Feature", palette="coolwarm", ax=ax_feat)
                    ax_feat.set_title("Top 10 Feature Coefficients")
                    st.pyplot(fig_feat)

        # 5. CROSS VALIDATION 
        if compare_cv:
            st.markdown("---")
            st.subheader("Cross-Validation Comparison")
            with st.spinner("Running 5-Fold Cross Validation..."):
                cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
            
            st.info(f"**CV Mean Accuracy:** {np.mean(cv_scores):.4f} | **CV Std Dev:** {np.std(cv_scores):.4f}")
            
            fig_cv, ax_cv = plt.subplots(figsize=(10, 3))
            sns.boxplot(data=[df_metrics["accuracy"], cv_scores], orient='h', palette="Set2", ax=ax_cv)
            ax_cv.set_yticklabels(["Bootstrap (OOB)", "Cross-Validation (5-Fold)"])
            ax_cv.set_xlabel("Accuracy")
            ax_cv.set_title("Bootstrap vs K-Fold Comparison")
            st.pyplot(fig_cv)

    # =========================================================================
    # COMPARE ALL MODELS MODE
    # =========================================================================
    else:
        st.header("Multi-Model Comparison")
        models = get_all_models()
        
        all_metrics = {}
        with st.spinner(f"Evaluating {len(models)} models ({n_iterations} iterations each)..."):
            for name, mod in models.items():
                res = bootstrap_eval(mod, X, y, n_iterations)
                all_metrics[name] = pd.DataFrame(res)
                
        # Comparison boxplot for Accuracy
        st.subheader(" Accuracy Distributions Across Models")
        fig_comp, ax_comp = plt.subplots(figsize=(10, 4))
        
        comp_data = []
        labels = []
        for name, df_m in all_metrics.items():
            comp_data.append(df_m["accuracy"])
            labels.append(name)
            
        sns.boxplot(data=comp_data, orient='h', palette="pastel", ax=ax_comp)
        ax_comp.set_yticklabels(labels)
        ax_comp.set_xlabel("Bootstrap Accuracy (OOB)")
        st.pyplot(fig_comp)
        
        # Summary table
        st.subheader("Comparative Metrics (Mean ± Std)")
        comp_summary = []
        for name, df_m in all_metrics.items():
            row = {"Model": name}
            for col in ["accuracy", "precision", "recall", "f1"]:
                mean = df_m[col].mean()
                std = df_m[col].std()
                row[col.capitalize()] = f"{mean:.4f} ± {std:.4f}"
            comp_summary.append(row)
            
        st.dataframe(pd.DataFrame(comp_summary), use_container_width=True)

# =========================================================================
# ADVANCED INSIGHTS SECTION
# =========================================================================
st.markdown("---")

col_a, col_b = st.columns(2)
with col_a:
    st.info("""
    **What is Bootstrapping?**
    Bootstrapping is a robust resampling technique used to estimate statistics on a population by sampling a dataset **with replacement**. 
    Unlike a single train-test split, it natively leverages **Out-of-Bag (OOB) samples** (about ~36.8% of records left out 
    during each iteration) to objectively evaluate the model. This creates a distribution of performance metrics rather than a fragile single point estimate!
    """)
    st.info("""
    **Why do Confidence Intervals Matter in Medical ML?**
    In healthcare, reporting a model with "85% accuracy" is dangerous without boundary limits. A 95% Confidence Interval (e.g., [81%, 88%]) 
    gives clinical practitioners an objective bound on worst-case and best-case expected performance on unseen patients. 
    Models with high variance (wide CIs) imply statistical instability and carry severe risk in clinical deployment. High variance models are heavily discouraged.
    """)
    
with col_b:
    st.warning("""
    **Bootstrap vs. Cross-Validation (CV)**
    Both are used to estimate generalization error. Cross-validation (like 5-fold) gives a lower-variance but higher-bias estimation 
    over a limited set of discrete, deterministic splits. Bootstrapping involves random sampling with replacement, providing 
    a smoother distribution, tighter interval estimates, and is particularly mathematically efficient for bagging ensembles (Random Forests) 
    where OOB evaluation is essentially "free".
    """)
    st.success("""
    **Model Stability Diagnosis**
    When viewing the "Compare All Models" box plot, look for the model with the **tightest IQR (Interquartile Range)** 
    on the boxplot. That model proves consistently stable across varied simulated subsets of population data! 
    A Random Forest naturally restricts variance compared to its unregularized Decision Tree counterpart.
    """)