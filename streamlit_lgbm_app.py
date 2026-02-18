import streamlit as st
import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    confusion_matrix, ConfusionMatrixDisplay, roc_auc_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
# Streamlit page config
st.set_page_config(page_title="Claim Approval Predictor", layout="wide")
st.title("🚑 Claim Approval Prediction using Different Models")

@st.cache_data
def load_and_process_data(file):
    df = pd.read_excel(file)

    df['ClaimStatus'] = df['A_DenialCode'].isna().map({True:"Yes", False:"No"})
    df = df[df["A_SERVICESaimID"].notna()]
    df['A_Start'] = pd.to_datetime(df['A_Start'], errors='coerce')
    df['A_Start_Day'] = df['A_Start'].dt.day
    df['A_Start_Weekday'] = df['A_Start'].dt.weekday
    df['A_DateSettlement'] = pd.to_datetime(df['A_DateSettlement'])
    df['A_TransactionDate'] = pd.to_datetime(df['A_TransactionDate'])
    df['Lag_Days'] = (df['A_DateSettlement'] - df['A_Start']).dt.days
    df['Processed_In_January'] = (df['A_DateSettlement'].dt.month == 1).astype(int)
    df['Settlement_Month'] = df['A_DateSettlement'].dt.month
    df['Transaction_Month'] = df['A_TransactionDate'].dt.month

    # Encode DenialCode
    df['DenialCode_LabelEncoded'] = df['A_DenialCode']
    le = LabelEncoder()
    non_null_mask = df['A_DenialCode'].notnull()
    df.loc[non_null_mask, 'A_DenialCode_LabelEncoded'] = le.fit_transform(df.loc[non_null_mask, 'A_DenialCode'])

    df['A_Type'] = df['A_Type'].astype(str)
    df = pd.get_dummies(df, columns=['A_Type'], drop_first=True)

    for col in df.columns:
        if col.startswith("A_Type_"):
            df[col] = df[col].astype(int)

    code_counts = df['A_Code'].value_counts()
    df['A_Code_Grouped'] = df['A_Code'].apply(lambda x: x if code_counts[x] >= 200 else 'Other')

    df['ClaimStatus_binary'] = df['ClaimStatus'].map({'Yes': 1, 'No': 0})
    le.fit(df['A_OrderingSERVICESinician'])
    df['A_OrderingSERVICESinician_encoded'] = le.transform(df['A_OrderingSERVICESinician'])

    le.fit(df['A_SERVICESinician'])
    df['A_SERVICESinician_encoded'] = le.transform(df['A_SERVICESinician'])

    df['IsDenied'] = df['A_DenialCode'].notnull()

    features = [
        'A_Start_Day', 'A_Start_Weekday', 'Lag_Days',
        'Processed_In_January', 'Settlement_Month', 'Transaction_Month',
        'A_Quantity', 'A_Net', 'A_Gross', 'A_List', 'A_PaymentAmount', 'A_PatientShare',
        'A_OrderingSERVICESinician_encoded', 'A_SERVICESinician_encoded'
    ] + [col for col in df.columns if col.startswith("A_Type_")]

    X = df[features].copy()
    y = df['ClaimStatus_binary']

    imputer = SimpleImputer(strategy='mean')
    num_cols = X.select_dtypes(include=['float64', 'int64']).columns
    X[num_cols] = imputer.fit_transform(X[num_cols])

    return X, y, df

# Use default file 
default_path = "Dataset_clinic.xlsx"
st.info("Using default dataset from local path.")
X, y, df = load_and_process_data(default_path)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
@st.cache_resource
# Dictionary of model options
def get_nn_model(input_shape):
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(input_shape,)),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(8, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model
model_options = {
    "LightGBM": {"model": lgb.LGBMClassifier(
        objective='binary',
        n_estimators=200,
        learning_rate=0.1,
        max_depth=7,
        num_leaves=31,
        random_state=42,
        class_weight='balanced',
        subsample=1.0,
        reg_lambda=0.1,
        reg_alpha=0.1,
        min_child_samples=10,
        colsample_bytree=1.0,
        verbosity=-1
    ), "requires_scaling": False},
    
    "Logistic Regression": {"model": LogisticRegression(
        C=10,               # regularization strength
        penalty='l2',       # L2 regularization
        solver='lbfgs',     # optimization algorithm
        max_iter=1000       # ensure convergence
    ), "requires_scaling": True},
    
    "Random Forest": {"model": RandomForestClassifier(
        n_estimators=300,        # number of trees in the forest
        random_state=42,        
        min_samples_split=10,    # minimum samples to split an internal node
        min_samples_leaf=2,      # minimum samples required at a leaf node
        max_features=None,       # consider all features when looking for best split
        max_depth=20,            # limit depth to prevent overfitting
        bootstrap=True           # use bootstrap samples for building trees
    ), "requires_scaling": False},
    
    "XGBoost": {"model": xgb.XGBClassifier(
        n_estimators=100,          # number of trees (boosting rounds)
        learning_rate=0.2,         # learning rate (eta)
        max_depth=7,               # maximum depth of trees
        eval_metric='logloss',     # evaluation metric
        random_state=42,           # reproducibility
        verbosity=0,               # suppress warnings
        subsample=0.7,             # subsample ratio of training instances
        gamma=0.1,                 # minimum loss reduction required to make a further split
        colsample_bytree=1         # subsample ratio of columns when constructing each tree
    ),"requires_scaling": False},
    
    "SVM": {"model": SVC(
        kernel='rbf',        # Radial basis function kernel
        C=100,               # Regularization strength
        probability=True,    # Needed for predict_proba
        gamma='auto'         # Kernel coefficient
    ), "requires_scaling": True},
    
    "Neural Network (Keras)": {"model": "keras_custom", "requires_scaling": True}
}

#"Neural Network": {"model": MLPClassifier(
 #       hidden_layer_sizes=(50, 25), 
  #      max_iter=500, random_state=42
   # ), "requires_scaling": True}
# Model selection dropdown
st.subheader("🧠 Model Selection")
selected_model_name = st.selectbox("Select a model for prediction", options=list(model_options.keys()), index=0)
model_info = model_options[selected_model_name]
model = model_info["model"]
requires_scaling = model_info["requires_scaling"]


# Prepare scaling
scaler = StandardScaler()
X_train_scaled, X_test_scaled = X_train.copy(), X_test.copy()

if requires_scaling and selected_model_name == "Neural Network (Keras)":
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    nn_model = get_nn_model(X_train_scaled.shape[1])
    history = nn_model.fit(
        X_train_scaled, y_train,
        epochs=100,
        batch_size=64,
        validation_split=0.2,
        verbose=0
    )
    y_prob = nn_model.predict(X_test_scaled).flatten()
    y_pred = (y_prob >= 0.5).astype(int)

elif requires_scaling:
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = model_info["model"]
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

else:
    model = model_info["model"]
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]


# Display metrics
st.subheader("📊 Model Evaluation Metrics")
col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.3f}")
col2.metric("Precision", f"{precision_score(y_test, y_pred):.3f}")
col3.metric("Recall", f"{recall_score(y_test, y_pred):.3f}")
col4.metric("ROC AUC", f"{roc_auc_score(y_test, y_prob):.3f}")

# Allow user input for prediction
st.subheader("🔮 Try It Out - Claim Prediction")
with st.expander("Enter claim details manually"):
    user_input = {}
    for feature in X.columns:
        dtype = X[feature].dtype
    
        # Get example statistics for the feature
        default_val = X[feature].mean()
        min_val = X[feature].min()
        max_val = X[feature].max()
    
        if np.issubdtype(dtype, np.integer):
            val = st.number_input(
                feature,
                value=int(default_val),
                min_value=int(min_val),
                max_value=int(max_val),
                step=1,
                format="%d"
            )
        elif np.issubdtype(dtype, np.floating):
            val = st.number_input(
                feature,
                value=float(default_val),
                min_value=float(min_val),
                max_value=float(max_val),
                step=0.01,
                format="%.2f"
            )
        else:
            st.warning(f"Unsupported input type for feature: {feature}")
            val = 0  # fallback value
    
        user_input[feature] = val


    if st.button("Predict Claim Outcome"):
        input_df = pd.DataFrame([user_input])
    
        # Recreate imputer and num_cols just like in training
        imputer = SimpleImputer(strategy='mean')
        num_cols = X.select_dtypes(include=['float64', 'int64']).columns
    
        # Fit imputer on training numeric columns
        imputer.fit(X[num_cols])
    
        # Apply imputer only on numeric columns of the new input
        input_df[num_cols] = imputer.transform(input_df[num_cols])
    
        # Ensure column order matches training
        input_df = input_df[X.columns]
    
        if requires_scaling and selected_model_name == "Neural Network (Keras)":
            input_scaled = scaler.transform(input_df)
            prob = nn_model.predict(input_scaled)[0][0]
            pred = int(prob >= 0.5)

        elif requires_scaling:
            input_scaled = scaler.transform(input_df)
            prob = model.predict_proba(input_scaled)[0][1]
            pred = model.predict(input_scaled)[0]

        else:
            prob = model.predict_proba(input_df)[0][1]
            pred = model.predict(input_df)[0]
    
        st.write("Prediction:", "✅ Approved" if pred == 1 else "❌ Denied")
        st.write("Probability of Approval:", f"{prob:.2%}")



