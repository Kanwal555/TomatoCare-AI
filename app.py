import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

from ui import loaders as L
from ui.style import card, cards_row, chips, hero_html, inject_css

st.set_page_config(page_title="TomatoCare AI", page_icon="🍅", layout="wide")
inject_css()

PAGES = ["🏠 Home", "🔍 Disease Detection", "🗂️ Dataset Explorer", "🧠 Model Information",
         "📊 Model Evaluation", "🧪 Experiment Tracking", "ℹ️ About Project"]
GREENS = ["#1B4332", "#2D6A4F", "#40916C", "#52B788", "#74A892",
          "#95D5B2", "#B7E4C7", "#5C7F6B", "#8FB9A0", "#3D5A4C"]

DESCRIPTIONS = {
    "Bacterial_spot": "Small dark, water-soaked spots on leaves that can merge as they grow. Spreads in warm, wet conditions.",
    "Early_blight": "Brown spots with concentric rings (a target-like pattern), usually starting on older leaves.",
    "Late_blight": "Large, dark, greasy-looking patches that spread quickly in cool, humid weather.",
    "Leaf_Mold": "Pale yellow patches on the upper leaf surface, with olive-green mold underneath.",
    "Septoria_leaf_spot": "Many small circular spots with grey centres and dark edges, mostly on lower leaves.",
    "Spider_mites Two-spotted_spider_mite": "Tiny pests that cause speckled, yellowing leaves, sometimes with fine webbing.",
    "Target_Spot": "Brown spots with light centres and ring patterns, which can enlarge and damage leaves.",
    "Tomato_Yellow_Leaf_Curl_Virus": "Leaves curl upwards, turn yellow and stay small. Spread by whiteflies.",
    "Tomato_mosaic_virus": "Mottled light and dark green patterns, with leaves that may look curled or distorted.",
    "healthy": "No disease pattern detected. The leaf looks healthy to the model.",
}


def tidy(fig, h=380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#E8F1EB"), legend=dict(font=dict(color="#E8F1EB")))
    fig.update_xaxes(gridcolor="#2A3A32", zerolinecolor="#2A3A32")
    fig.update_yaxes(gridcolor="#2A3A32", zerolinecolor="#2A3A32")
    return fig


def goto(page):
    st.session_state.page = page


# ======================= SIDEBAR =======================
st.session_state.setdefault("page", PAGES[0])
st.sidebar.markdown("## 🍅 TomatoCare AI")
st.sidebar.caption("Intelligent Tomato Disease Detection Powered by Deep Learning.")
st.sidebar.radio("Navigation", PAGES, key="page", label_visibility="collapsed")


# ======================= HOME =======================
def page_home():
    st.markdown(hero_html(
        "TomatoCare AI", "Intelligent Tomato Disease Detection Powered by Deep Learning.",
        "Upload a tomato leaf photo and a custom PyTorch CNN, tuned with Optuna and tracked with MLflow, "
        "tells you which of 10 leaf conditions it most likely shows."), unsafe_allow_html=True)
    st.write("")
    b1, b2, _ = st.columns([1, 1, 2])
    b1.button("🔍 Detect Tomato Disease", on_click=goto, args=(PAGES[1],), use_container_width=True)
    b2.button("📊 Explore Model Performance", on_click=goto, args=(PAGES[4],), use_container_width=True)
    st.write("")

    stats = L.read_json(str(L.METRICS / "dataset_stats.json"))
    meta = L.metadata()
    total = stats["total_files"] if stats else (len(meta) if meta is not None else 0)
    names = L.class_names()
    cards_row([("Total Dataset Images", f"{total:,}"), ("Number of Classes", len(names)), ("Model", "Custom CNN")])
    cards_row([("Framework", "PyTorch"), ("Experiment Tracking", "MLflow"), ("Hyperparameter Optimization", "Optuna")])

    st.markdown("### Workflow")
    st.markdown(card(chips(["Data cleaning", "Stratified split", "CNN training", "Optuna tuning",
                            "MLflow tracking", "Evaluation", "Streamlit app"])), unsafe_allow_html=True)

    st.markdown("### Supported leaf categories")
    for row in range(2):
        cols = st.columns(5)
        for col, name in zip(cols, names[row * 5: row * 5 + 5]):
            imgs = L.sample_images(name)
            if imgs:
                col.image(str(imgs[0]), use_container_width=True)
            col.markdown(f"**{L.pretty(name)}**")


# ======================= DETECTION =======================
def page_detection():
    st.title("🔍 Disease Detection")
    st.session_state.setdefault("uploader_key", 0)
    file = st.file_uploader("Drag and drop a tomato leaf image", type=["jpg", "jpeg", "png"],
                            key=f"up_{st.session_state.uploader_key}")
    if file is None:
        st.info("Upload a clear photo of a single tomato leaf to begin.")
        return
    try:
        image = Image.open(file)
        image.load()
        image = image.convert("RGB")
    except Exception:
        st.error("This file could not be read as an image. Please upload a valid JPG or PNG.")
        return

    left, right = st.columns(2)
    left.image(image, caption="Preview", use_container_width=True)
    sig = (file.name, file.size)

    with right:
        if st.button("Predict Disease", type="primary"):
            with st.spinner("Analysing leaf..."):
                try:
                    st.session_state.result = {"sig": sig, "res": L.run_prediction(image)}
                except Exception as e:
                    st.error(f"Model could not run: {e}")
                    return
        out = st.session_state.get("result")
        if out and out["sig"] == sig:
            res = out["res"]
            name, conf = res[0]
            color = "#2D6A4F" if conf >= 0.85 else "#E9A23B" if conf >= 0.6 else "#C0392B"
            level = "High" if conf >= 0.85 else "Medium" if conf >= 0.6 else "Low"
            st.markdown(
                f'<div class="tc-result"><div class="name">{L.pretty(name)}</div>'
                f'<span class="tc-badge" style="background:{color}">{conf*100:.1f}% · {level} confidence</span>'
                f'<p style="margin-top:.8rem">{DESCRIPTIONS.get(name, "")}</p></div>', unsafe_allow_html=True)
            if conf < 0.6:
                st.warning("Low confidence. Try a clearer, closer photo of a single leaf.")
            if st.button("Test another image"):
                st.session_state.uploader_key += 1
                st.session_state.pop("result", None)
                st.rerun()

    out = st.session_state.get("result")
    if out and out["sig"] == sig:
        df = pd.DataFrame(out["res"], columns=["name", "p"])
        df["Category"] = df["name"].map(L.pretty)
        df["Probability (%)"] = (df["p"] * 100).round(2)
        fig = px.bar(df.sort_values("p"), x="Probability (%)", y="Category", orientation="h",
                     color="Probability (%)", color_continuous_scale="Greens", title="Probability for all 10 categories")
        st.plotly_chart(tidy(fig, 400).update_coloraxes(showscale=False), use_container_width=True)
        st.caption("⚠️ This is an AI estimate, not a guaranteed diagnosis. The model was trained on PlantVillage "
                   "images (controlled backgrounds) and may not generalise perfectly to real field photos. "
                   "Consult an agricultural expert for confirmation.")


# ======================= DATASET =======================
def page_dataset():
    st.title("🗂️ Dataset Explorer")
    meta = L.metadata()
    if meta is None:
        st.error("data/processed/plantvillage_metadata.csv not found. Run src/data_preprocessing.py first.")
        return
    stats = L.read_json(str(L.METRICS / "dataset_stats.json"))
    names = sorted(meta["label"].unique())
    chosen = st.multiselect("Filter categories", names, default=names, format_func=L.pretty)
    if not chosen:
        st.info("Select at least one category.")
        return

    counts = (meta[meta.label.isin(chosen)].label.value_counts()
              .rename_axis("label").reset_index(name="images"))
    counts["Category"] = counts["label"].map(L.pretty)
    cards_row([("Images (after cleaning)", f"{counts.images.sum():,}"), ("Categories", len(chosen)),
               ("Largest class", f"{counts.iloc[0].Category} ({counts.iloc[0].images:,})"),
               ("Smallest class", f"{counts.iloc[-1].Category} ({counts.iloc[-1].images:,})")])

    c1, c2 = st.columns(2)
    bar = px.bar(counts.sort_values("images"), x="images", y="Category", orientation="h",
                 color="Category", color_discrete_sequence=GREENS, title="Images per category")
    c1.plotly_chart(tidy(bar).update_layout(showlegend=False), use_container_width=True)
    pie = px.pie(counts, names="Category", values="images", color_discrete_sequence=GREENS,
                 title="Class distribution")
    c2.plotly_chart(tidy(pie), use_container_width=True)

    rows = []
    for split, df in L.split_frames().items():
        if df is None:
            continue
        for lab, n in df[df.label.isin(chosen)].label.value_counts().items():
            rows.append({"Split": split, "Category": L.pretty(lab), "Images": n})
    if rows:
        sp = pd.DataFrame(rows)
        fig = px.bar(sp, x="Category", y="Images", color="Split", barmode="group",
                     color_discrete_sequence=["#1B4332", "#52B788", "#B7E4C7"],
                     title="Train / validation / test distribution (stratified 70/15/15)")
        st.plotly_chart(tidy(fig, 420), use_container_width=True)
        totals = sp.groupby("Split")["Images"].sum()
        cards_row([(f"{k} images", f"{v:,}") for k, v in totals.items()])

    st.markdown("### Sample images")
    cls = st.selectbox("Category", chosen, format_func=L.pretty)
    imgs = L.sample_images(cls)
    if imgs:
        cols = st.columns(len(imgs))
        for col, p in zip(cols, imgs):
            col.image(str(p), use_container_width=True)
    else:
        st.info("No samples found. Run: python src/export_dataset_stats.py")

    st.markdown("### Image properties and quality")
    if stats:
        cards_row([("Raw image files", f"{stats['total_files']:,}"),
                   ("Removed in cleaning (corrupt/duplicate)", f"{stats['removed_in_cleaning']:,}"),
                   ("Dataset size", f"{stats['total_size_mb']} MB")])
        a, b, c = st.columns(3)
        a.markdown("**Formats**")
        a.dataframe(pd.Series(stats["formats"], name="images"), use_container_width=True)
        b.markdown("**Most common image sizes (px)**")
        b.dataframe(pd.Series(stats["image_sizes"], name="images"), use_container_width=True)
        c.markdown("**Colour modes**")
        c.dataframe(pd.Series(stats["color_modes"], name="images"), use_container_width=True)
    else:
        st.info("Run `python src/export_dataset_stats.py` to generate image statistics.")


# ======================= MODEL INFO =======================
def page_model():
    st.title("🧠 Model Information")
    try:
        params = f"{L.param_count():,}"
    except Exception:
        params = "n/a"
    cards_row([("Architecture", "Custom CNN (4 conv blocks)"), ("Parameters", params), ("Input size", "3 × 128 × 128")])

    st.markdown("### What is this model?")
    st.markdown(card("A <b>Convolutional Neural Network (CNN)</b> built from scratch in PyTorch. Convolution layers "
                     "learn visual patterns such as edges, spots and textures; deeper layers combine them into "
                     "disease-specific patterns. Building it from scratch (instead of transfer learning) lets us "
                     "trace the tensor shape through every layer."), unsafe_allow_html=True)

    st.markdown("### Architecture")
    st.markdown(card(chips(["Image 3×128×128", "Conv block 32", "Conv block 64", "Conv block 128", "Conv block 256",
                            "Global avg pool", "Linear 128 + Dropout", "10 class scores"])), unsafe_allow_html=True)
    layers = pd.DataFrame([
        ("Input", "-", "3 × 128 × 128"),
        ("Conv block 1", "Conv3×3 → BatchNorm → ReLU → MaxPool", "32 × 64 × 64"),
        ("Conv block 2", "same pattern", "64 × 32 × 32"),
        ("Conv block 3", "same pattern", "128 × 16 × 16"),
        ("Conv block 4", "same pattern", "256 × 8 × 8"),
        ("Global average pooling", "AdaptiveAvgPool2d(1)", "256 × 1 × 1"),
        ("Classifier", "Flatten → Linear(256,128) → ReLU → Dropout → Linear(128,10)", "10 (logits)"),
    ], columns=["Stage", "Operations", "Output shape (per image)"])
    st.dataframe(layers, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    c1.markdown(card("<b>Training</b><br>Loss: class-weighted CrossEntropyLoss (handles class imbalance)<br>"
                     "Best checkpoint: lowest validation loss<br>Device: CPU<br>"
                     "Overfitting control: dropout, weight decay, augmentation"), unsafe_allow_html=True)
    c2.markdown(card("<b>Preprocessing and augmentation</b><br>Resize to 128×128, normalise with ImageNet mean/std<br>"
                     "Training only: random horizontal flip, random rotation (±15°)<br>"
                     "Validation/test: no augmentation"), unsafe_allow_html=True)

    st.markdown("### Optuna search space")
    st.dataframe(pd.DataFrame([
        ("Learning rate", "1e-4 to 1e-2 (log scale)"), ("Batch size", "32 or 64"),
        ("Dropout", "0.2 to 0.5"), ("Weight decay", "1e-6 to 1e-3 (log scale)"),
        ("Optimizer", "Adam or SGD")], columns=["Hyperparameter", "Range"]),
        use_container_width=True, hide_index=True)


# ======================= EVALUATION =======================
def page_eval():
    st.title("📊 Model Evaluation")
    m = L.read_json(str(L.METRICS / "test_metrics.json"))
    if m is None:
        st.error("results/metrics/test_metrics.json not found. Run src/evaluate.py first.")
        return
    rep = m["report"]
    macro = rep["macro avg"]
    cards_row([("Test accuracy", f"{m['test_acc']*100:.2f}%"), ("Precision (macro)", f"{macro['precision']:.3f}"),
               ("Recall (macro)", f"{macro['recall']:.3f}"), ("F1-score (macro)", f"{macro['f1-score']:.3f}")])

    per = pd.DataFrame({k: v for k, v in rep.items() if isinstance(v, dict)
                        and k not in ("macro avg", "weighted avg")}).T
    per.index = [L.pretty(i) for i in per.index]
    per = per[["precision", "recall", "f1-score", "support"]]
    fig = px.bar(per.reset_index(), x="f1-score", y="index", orientation="h", color="f1-score",
                 color_continuous_scale="Greens", title="F1-score per class", range_x=[0.5, 1])
    st.plotly_chart(tidy(fig, 400).update_layout(yaxis_title="").update_coloraxes(showscale=False),
                    use_container_width=True)
    st.markdown("**Per-class performance**")
    st.dataframe(per.round(4), use_container_width=True)

    cm = L.PLOTS / "confusion_matrix.png"
    if cm.exists():
        st.markdown("### Confusion matrix (test set)")
        st.image(str(cm), use_container_width=True)

    hist = L.read_csv(str(L.METRICS / "history.csv"))
    if hist is not None:
        hist["Epoch"] = hist["epoch0"] + 1
        a, b = st.columns(2)
        loss = px.line(hist, x="Epoch", y=["train_loss", "val_loss"], markers=True, title="Loss",
                       color_discrete_sequence=["#1B4332", "#52B788"])
        acc = px.line(hist, x="Epoch", y=["train_acc", "val_acc"], markers=True, title="Accuracy",
                      color_discrete_sequence=["#1B4332", "#52B788"])
        a.plotly_chart(tidy(loss), use_container_width=True)
        b.plotly_chart(tidy(acc), use_container_width=True)


# ======================= MLFLOW =======================
def page_mlflow():
    st.title("🧪 Experiment Tracking (MLflow)")
    up = L.mlflow_reachable()
    runs = L.mlflow_runs()
    c1, c2 = st.columns([2, 1])
    c1.markdown(card(f"<b>Experiment:</b> {L.EXPERIMENT}<br><b>Dashboard URL:</b> {L.MLFLOW_UI_URL}<br>"
                     f"<b>Dashboard status:</b> {'🟢 reachable' if up else '🔴 not reachable from here'}"),
                unsafe_allow_html=True)
    with c2:
        st.link_button("🚀 Open MLflow Dashboard", L.MLFLOW_UI_URL, use_container_width=True)
        if not up:
            st.caption("Start it on the machine that holds the runs: "
                       "`mlflow ui --backend-store-uri sqlite:///mlflow.db`")

    if runs is not None:
        st.markdown(f"### Live runs from MLflow ({len(runs)} runs)")
        cols = {"tags.mlflow.runName": "Run", "status": "Status", "metrics.best_val_acc": "Best val acc",
                "metrics.test_acc": "Test acc", "params.lr": "lr", "params.batch_size": "Batch",
                "params.dropout": "Dropout", "params.optimizer": "Optimizer", "params.epochs": "Epochs"}
        keep = [c for c in cols if c in runs.columns]
        st.dataframe(runs[keep].rename(columns=cols), use_container_width=True, hide_index=True)
    else:
        st.info("Live MLflow database not available here (it stays on the training machine). "
                "Showing the exported results below.")

    trials = L.read_csv(str(L.METRICS / "optuna_trials.csv"))
    best = L.read_json(str(L.METRICS / "best_params.json"))
    if trials is not None:
        st.markdown("### Optuna tuning")
        top = trials.loc[trials["value"].idxmax()]
        cards_row([("Trials run", len(trials)), ("Best trial", f"#{int(top['number'])}"),
                   ("Best validation accuracy", f"{top['value']*100:.2f}%")])
        show = ["number", "value"] + [c for c in trials.columns if c.startswith("params_")]
        st.dataframe(trials[show].sort_values("value", ascending=False).round(6),
                     use_container_width=True, hide_index=True)
    if best:
        st.markdown("**Best hyperparameter configuration**")
        st.json(best)

    hist = L.read_csv(str(L.METRICS / "history.csv"))
    st.markdown("### Final model")
    if hist is not None:
        i = int(hist["val_loss"].idxmin())
        size = f"{L.MODEL_PATH.stat().st_size/1024/1024:.1f} MB" if L.MODEL_PATH.exists() else "n/a"
        cards_row([("Training epochs", len(hist)), ("Best epoch", i + 1),
                   ("Best val loss", f"{hist.loc[i, 'val_loss']:.4f}"),
                   ("Best val accuracy", f"{hist.loc[i, 'val_acc']*100:.2f}%"), ("Model file", size)])


# ======================= ABOUT =======================
def page_about():
    st.title("ℹ️ About Project")
    st.markdown(card("<b>Overview</b><br>TomatoCare AI classifies tomato leaf images into 10 categories "
                     "(9 diseases plus healthy) using a custom CNN built in PyTorch."), unsafe_allow_html=True)
    a, b = st.columns(2)
    a.markdown(card("<b>Problem statement</b><br>Spotting tomato leaf diseases early is slow and needs expertise. "
                    "An image classifier can give a fast first indication."), unsafe_allow_html=True)
    b.markdown(card("<b>Objectives</b><br>• Build and train a PyTorch CNN<br>• Tune it with Optuna<br>"
                    "• Track every experiment with MLflow<br>• Serve predictions in a web app"), unsafe_allow_html=True)
    a.markdown(card("<b>Dataset</b><br>PlantVillage tomato subset, 10 classes, 18,160 images. "
                    "Corrupt files and exact duplicates removed, then a stratified 70/15/15 split."),
               unsafe_allow_html=True)
    b.markdown(card("<b>Technologies</b><br>PyTorch, torchvision, Optuna, MLflow, scikit-learn, "
                    "pandas, Plotly, Streamlit"), unsafe_allow_html=True)
    st.markdown("### Workflow")
    st.markdown(card(chips(["EDA", "Cleaning + split", "Training", "Optuna tuning", "MLflow tracking",
                            "Test evaluation", "Streamlit app"])), unsafe_allow_html=True)
    st.markdown(card("<b>Limitations and future work</b><br>PlantVillage photos have clean backgrounds, so field "
                     "accuracy will likely be lower. Near-identical photos of one leaf may fall in different "
                     "splits. Future work: field-collected images, transfer learning, Grad-CAM explanations, "
                     "a hosted MLflow server."), unsafe_allow_html=True)


# ======================= ROUTER =======================
{PAGES[0]: page_home, PAGES[1]: page_detection, PAGES[2]: page_dataset, PAGES[3]: page_model,
 PAGES[4]: page_eval, PAGES[5]: page_mlflow, PAGES[6]: page_about}[st.session_state.page]()
